"""Train a supervised contextual sequence tagger from cached local Qwen features."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import torch
from torch.nn.utils.rnn import pad_sequence
from prepare_photo_corpus import read,key
from prepare_photo_v8_training import reviewed_rows
from yaomingbai.photo_context import ContextEncoder,ContextTagger
from yaomingbai.metrics import bio_to_entities


def photo_rows(n):
    name="cn_photo_v1" if n==1 else f"cn_photo_v{n}_holdout"
    docs={r["id"]:r["text"] for r in read(Path("data/raw",name,"ocr.jsonl"))}
    rows=read(Path("data/processed",name,"photo_train.jsonl" if n==1 else "photo_test.jsonl"))
    for r in rows:
        a=r["source_offset"];b=a+len(r["text"]);doc=docs[r["photo_id"]]
        yield dict(r,id=f"{n}-{r['id']}",before=doc[max(0,a-65):a],after=doc[b:b+65])


def train_rows():
    valid=list(photo_rows(8))
    dev9=list(photo_rows(9))
    reserved={r["group_id"] for r in valid+dev9}
    excluded={key(r["text"]) for r in valid+dev9}
    added=set()
    rows=[]
    rng=random.Random(9204)
    replay=read(Path("data/processed/cn_photo_v8/train.jsonl"));rng.shuffle(replay)
    replay=[r for r in replay if len(r["text"])<=135 and r["entities"]][:2200]
    for r in [r for i in range(1,8) for r in photo_rows(i)]+list(reviewed_rows())+replay:
        k=key(r["text"])
        if not k or k in added or k in excluded or r.get("drug_name",r.get("group_id")) in reserved:continue
        rows.append(r);added.add(k)
    return rows,valid,dev9


def score(model,pack):
    model.eval()
    total=Counter()
    for start in range(0,len(pack),32):
        batch=pack[start:start+32]
        preds=model.spans([x["feature"] for x in batch],[x["text"] for x in batch])
        for row,pred in zip(batch,preds):
            p={(e["start"],e["end"],e["label"]) for e in pred}
            g=set(bio_to_entities(row["tags"]))
            total.update(tp=len(p&g),fp=len(p-g),fn=len(g-p))
    return dict(**total,f1=2*total["tp"]/max(1,2*total["tp"]+total["fp"]+total["fn"]))


def run(args):
    rng=random.Random(92716);torch.manual_seed(92716)
    args.out.mkdir(exist_ok=True,parents=True)
    corpus=train_rows()
    cache=args.out/"context_features.pt"
    if cache.exists():
        train,valid,dev=torch.load(cache,map_location="cpu",weights_only=True)
    else:
        encoder=ContextEncoder(args.encoder)
        for rows in corpus:
            for start in range(0,len(rows),12):
                batch=rows[start:start+12]
                for row,feat in zip(batch,encoder.encode(batch)):row["feature"]=feat.clone()
            print("encoded",len(rows),flush=True)
        train,valid,dev=corpus
        torch.save(corpus,cache)
        del encoder
        torch.cuda.empty_cache()
    labels=json.loads(Path("data/processed/cn_photo_v8/labels.json").read_text(encoding="utf8"))["labels"]
    model=ContextTagger(train[0]["feature"].shape[1],labels).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0008)
    ids={l:i for i,l in enumerate(labels)}
    counts=Counter(t for r in train for t in r["tags"])
    weights=torch.tensor([min(4,max(.55,(counts["O"]/max(1,counts[t]))**.25)) for t in labels],device="cuda")
    loss_fn=torch.nn.CrossEntropyLoss(weight=weights,ignore_index=-100)
    best=-1;logs=[]
    for epoch in range(1,17):
        rng.shuffle(train);model.train()
        for start in range(0,len(train),24):
            batch=train[start:start+24]
            output=model([r["feature"] for r in batch],[r["text"] for r in batch])
            truth=pad_sequence([torch.tensor([ids[t] for t in r["tags"]]) for r in batch],batch_first=True,padding_value=-100).cuda()
            loss=loss_fn(output.transpose(1,2),truth)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        metrics=score(model,valid)
        logs.append(dict(epoch=epoch,validation=metrics))
        if metrics["f1"]>best:
            best=metrics["f1"]
            torch.save(dict(state=model.state_dict(),labels=labels,width=train[0]["feature"].shape[1],epoch=epoch),args.out/"tagger.pt")
        if epoch in (8,12):
            for group in opt.param_groups:group["lr"]*=.45
        print(epoch,metrics,flush=True)
    model.load_state_dict(torch.load(args.out/"tagger.pt",weights_only=True)["state"])
    report=dict(train=len(train),checkpoint_selection="cohort8 development",validation=score(model,valid),cohort9_development=score(model,dev),history=logs)
    (args.out/"training.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    for n,rows in ((8,valid),(9,dev)):
        evidence=[]
        for i in range(0,len(rows),32):
            batch=rows[i:i+32]
            preds=model.spans([r["feature"] for r in batch],[r["text"] for r in batch])
            evidence.extend(dict(id=r["id"],text=r["text"],predicted=p) for r,p in zip(batch,preds))
        (args.out/f"dev{n}.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in evidence),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--encoder",default="models/base/qwen3-4b-instruct-2507",type=Path)
    p.add_argument("--out",default="models/yaomingbai-cn-photo-context-v9",type=Path)
    run(p.parse_args())
