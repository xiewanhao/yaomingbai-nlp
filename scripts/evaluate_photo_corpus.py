"""Score image-context NER on frozen, annotated OCR regions using the reader's inference path."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import unicodedata
import re
from hashlib import file_digest
import torch

from prepare_photo_corpus import RAW, OUT, read, write
from yaomingbai.predict import NERPredictor
from yaomingbai.photo_ner import refine_photo
from yaomingbai.photo_clauses import clause_entities
from yaomingbai.photo_layout import layout_entities


def score(gold, guessed):
    tp=sum((gold & guessed).values())
    n=sum(gold.values())
    p=sum(guessed.values())
    return dict(tp=tp,fp=p-tp,fn=n-tp,support=n,predicted=p,precision=tp/p if p else 0,
                recall=tp/n if n else 0,f1=2*tp/(n+p) if n+p else 0)


def content(text):
    return re.sub(r"\s+","",unicodedata.normalize("NFKC",text)).replace("每日","一日").replace("每天","一日")


def run(model_path, split, out, holdout=False, refine=False, device="cuda",round_number=2, clauses=False,layout=False,regimen=False,scopes=False,noise=False):
    raw = Path(f"data/raw/cn_photo_v{round_number}_holdout") if holdout else RAW
    corpus = Path(f"data/processed/cn_photo_v{round_number}_holdout") if holdout else OUT
    photos={r["id"]:r for r in read(raw/"ocr.jsonl")}
    regions=defaultdict(list)
    for r in read(corpus/f"photo_{split}.jsonl"):regions[r["photo_id"]].append(r)
    if device=="cpu":
        torch.set_num_threads(4)
    predictor=NERPredictor(model_path,device=device)
    references=model_path/"photo_examples.json"
    truth,predicted=Counter(),Counter()
    value_gold,value_pred=Counter(),Counter()
    evidence=[]
    for photo_id, rows in regions.items():
        text=photos[photo_id]["text"]
        all_found=predictor.predict(text)["entities"]
        if layout:
            all_found=layout_entities(text,photos[photo_id]["lines"],predictor,all_found)
        if refine:
            all_found=refine_photo(text,all_found,references if references.exists() else None)
        if clauses:
            all_found=clause_entities(text,all_found)
        if regimen:
            from yaomingbai.photo_regimen import regimen_entities
            all_found=regimen_entities(text,all_found)
        if scopes:
            from yaomingbai.photo_scopes import scoped_entities
            all_found=scoped_entities(text,all_found)
        if noise:
            from yaomingbai.photo_noise import noise_entities
            all_found=noise_entities(text,all_found)
        for row in rows:
            base=row["source_offset"]
            end=base+len(row["text"])
            assert text[base:end]==row["text"]
            # Count each predicted entity once, in the region where it starts. Preserve any boundary overshoot.
            found=[dict(item,start=item["start"]-base,end=item["end"]-base) for item in all_found if base<=item["start"]<end]
            for batch,strict,values in ((row["entities"],truth,value_gold),(found,predicted,value_pred)):
                for e in batch:
                    strict[(row["id"],e["label"],e["start"],e["end"])]+=1
                    values[(row["id"],e["label"],content(e["text"]))]+=1
            evidence.append(dict(id=row["id"],photo_id=photo_id,drug=row["group_id"],text=row["text"],gold=row["entities"],predicted=found))
    metrics=dict(model=str(model_path),split=split,corpus=str(corpus),photo_refinement=refine,device=device,photos=len(regions),regions=len(evidence),strict=score(truth,predicted),
                 normalized_content=score(value_gold,value_pred),per_label={})
    metrics["drug_count"]=len({r["drug"] for r in evidence})
    metrics["sha256"]={}
    paths={"weights":model_path/"model.pt","gold":corpus/f"photo_{split}.jsonl","ocr":raw/"ocr.jsonl"}
    if refine:
        paths["decoder"]=Path("src/yaomingbai/photo_ner.py")
        if references.exists():
            paths["examples"]=references
            paths["example_decoder"]=Path("src/yaomingbai/photo_examples.py")
    if clauses:
        paths["clauses"]=Path("src/yaomingbai/photo_clauses.py")
    if layout:
        paths["layout"]=Path("src/yaomingbai/photo_layout.py")
    if regimen:
        paths["regimen"]=Path("src/yaomingbai/photo_regimen.py")
    if scopes:
        paths["scopes"]=Path("src/yaomingbai/photo_scopes.py")
    if noise:
        paths["noise"]=Path("src/yaomingbai/photo_noise.py")
    for key,path in paths.items():
        with path.open("rb") as stream:
            metrics["sha256"][key]=file_digest(stream,"sha256").hexdigest()
    for label in ("DOSE","FREQ","ROUTE","DURATION","POP","COND","MODAL"):
        metrics["per_label"][label]=score(Counter({k:v for k,v in truth.items() if k[1]==label}),
                                         Counter({k:v for k,v in predicted.items() if k[1]==label}))
    out.mkdir(parents=True,exist_ok=True)
    write(out/f"{split}_photo_predictions.jsonl",evidence)
    (out/f"{split}_photo_metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf8")
    print(split,metrics["strict"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",choices=["validation","test"],required=True)
    p.add_argument("--holdout",action="store_true")
    p.add_argument("--round",type=int,default=2)
    p.add_argument("--refine",action="store_true")
    p.add_argument("--clauses",action="store_true")
    p.add_argument("--layout",action="store_true")
    p.add_argument("--regimen",action="store_true")
    p.add_argument("--scopes",action="store_true")
    p.add_argument("--noise",action="store_true")
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    a=p.parse_args()
    run(a.model,a.split,a.out,a.holdout,a.refine,a.device,a.round,a.clauses,a.layout,a.regimen,a.scopes,a.noise)
