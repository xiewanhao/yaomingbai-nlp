"""Vary the wording of reviewed photo and leaflet examples while preserving real BIO boundaries."""
import json
import random
import re
import shutil
from pathlib import Path
from collections import defaultdict
from prepare_photo_corpus import key,read,write
from prepare_photo_v9_training import contextual
from prepare_photo_v8_training import reviewed_rows,perturb


def family(e):
    label,v=e["label"],e["text"].replace("\n","")
    if label=="DOSE":
        unit=re.search(r"(毫升|毫克|克|片|粒|袋|滴|丸|支|瓶|汤匙|喷|ml|mg|g)$",v,re.I)
        return label,unit.group().lower() if unit else "relative"
    if label=="FREQ":return label,"schedule" if re.search(r"次|每日|每天|一日",v) else "time"
    if label=="MODAL":return label,"guidance" if re.search(r"医|监护|指导",v) else "restriction"
    if label=="POP":return label,"age" if re.search(r"岁|儿童|小儿|婴|成人|老年",v) else "eligibility"
    return label,""


def substitute(record,lex,rng,index):
    parts=[];tags=[];entities=[];pos=0
    for e in sorted(record["entities"],key=lambda x:x["start"]):
        a,b=e["start"],e["end"]
        parts.append(record["text"][pos:a]);tags.extend(["O"]*(a-pos))
        v=e["text"]
        if rng.random()<.7:v=rng.choice(lex[family(e)])
        start=len(tags);parts.append(v);tags.extend(["B-"+e["label"]]+["I-"+e["label"]]*(len(v)-1))
        entities.append(dict(start=start,end=len(tags),text=v,label=e["label"]));pos=b
    parts.append(record["text"][pos:]);tags+=["O"]*(len(record["text"])-pos)
    return dict(id=f"slot-{index}",text="".join(parts),tags=tags,entities=entities,group_id="synthetic-slot",
                label_quality="synthetic",source_dataset="reviewed_span_substitution")


if __name__=="__main__":
    rng=random.Random(101829)
    root=Path("data/processed/cn_photo_v10");root.mkdir(exist_ok=True,parents=True)
    old=Path("data/processed/cn_photo_v9")
    valid=list(contextual(9));hold=valid+list(contextual(10))
    keys={key(r["text"]) for r in hold};groups={r["group_id"] for r in hold}
    photos=[r for n in range(1,9) for r in contextual(n)]
    def eligible(r):return key(r["text"]) not in keys and r.get("drug_name",r["group_id"]).removeprefix("wc:") not in groups
    photos=[r for r in photos if eligible(r)]
    transfer=read(Path("data/processed/cn_transfer/reviewed_train.jsonl"))
    clean=[r for r in list(reviewed_rows())+transfer if eligible(r)]
    verified=photos+clean
    lex=defaultdict(set);positives=[]
    for r in verified:
        if not r["entities"] or len(r["text"])>140:continue
        positives.append(r)
        for e in r["entities"]:
            v=e["text"].replace("\n","")
            if v:lex[family(e)].add(v)
    lex={k:sorted(v) for k,v in lex.items()}
    train=[]
    for r in photos:
        reps=2 if r["entities"] else 1
        train.extend(dict(r,id=r["id"]+f"-{i}") for i in range(reps))
    train.extend(clean)
    pool=[r for r in read(old/"train.jsonl") if eligible(r) and r.get("source_dataset")!="reviewed_original_ocr_context"]
    train.extend(rng.sample(pool,min(1200,len(pool))))
    seen={key(r["text"]) for r in train}|keys
    target=len(seen)+1800
    for i in range(5000):
        sample=substitute(rng.choice(positives),lex,rng,i)
        if i%3==0:
            sample=dict(perturb(sample,rng,20000+i),source_dataset="noisy_span_substitution",label_quality="synthetic")
        k=key(sample["text"])
        if not k or k in seen or len(sample["text"])>175:continue
        seen.add(k);train.append(sample)
        if len(seen)>=target:break
    rng.shuffle(train);write(root/"train.jsonl",train);write(root/"validation.jsonl",valid)
    shutil.copyfile(old/"labels.json",root/"labels.json")
    (root/"photo_examples.json").write_text(json.dumps([{k:r[k] for k in ("text","entities")} for r in verified],ensure_ascii=False),encoding="utf8")
    print("verified",len(verified),"real external",len(transfer),"training",len(train),"validation",len(valid))
