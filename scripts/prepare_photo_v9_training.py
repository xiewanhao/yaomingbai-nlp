"""True OCR neighbours for BERT, with CRF supervision restricted to inspected regions."""
from pathlib import Path
import random
import json
import shutil
from prepare_photo_corpus import key,read,write
from prepare_photo_v8_training import reviewed_rows


def contextual(n):
    name="cn_photo_v1" if n==1 else f"cn_photo_v{n}_holdout"
    docs={r["id"]:r["text"] for r in read(Path("data/raw",name,"ocr.jsonl"))}
    samples=read(Path("data/processed",name,"photo_train.jsonl" if n==1 else "photo_test.jsonl"))
    for r in samples:
        source=docs[r["photo_id"]]
        a=r["source_offset"]
        width=max([len(r["text"])]+[e["end"] for e in r["entities"]])
        text=source[a:a+width]
        tags=["O"]*width
        for e in r["entities"]:
            l,b=e["start"],e["end"]
            assert text[l:b]==e["text"]
            tags[l:b]=["B-"+e["label"]]+["I-"+e["label"]]*(b-l-1)
        # Do not give labels to an unreviewed gap between OCR boxes.
        if width>len(r["text"]) and not any(e["start"]<len(r["text"]) and e["end"]==width for e in r["entities"]):
            raise ValueError("Unreviewed continuation")
        yield dict(r,id=f"p{n}-{r['id']}",text=text,tags=tags,context_before=source[max(0,a-45):a],
                   context_after=source[a+width:a+width+45],source_dataset="reviewed_original_ocr_context")


if __name__=="__main__":
    root=Path("data/processed/cn_photo_v9");root.mkdir(exist_ok=True,parents=True)
    old=Path("data/processed/cn_photo_v8")
    valid=list(contextual(8))
    reserved=valid+list(contextual(9))
    groups={r["group_id"] for r in reserved}
    keys={key(r["text"]) for r in reserved}
    rows=[r for n in range(1,8) for r in contextual(n)]
    rows=[r for r in rows if r["group_id"] not in groups and key(r["text"]) not in keys]
    rng=random.Random(91370)
    train=[]
    for r in rows:
        types={e["label"] for e in r["entities"]}
        repeats=1+(1 if types else 0)+(2 if types&{"COND","POP","DURATION","MODAL"} else 0)
        for i in range(repeats):train.append(dict(r,id=f"{r['id']}-{i}"))
    clean=[r for r in reviewed_rows() if r["group_id"] not in groups and key(r["text"]) not in keys]
    pool=[r for r in read(old/"train.jsonl") if r.get("drug_name") not in groups and key(r["text"]) not in keys]
    train.extend(rng.sample(pool,min(1750,len(pool))));train.extend(clean*2)
    rng.shuffle(train)
    write(root/"train.jsonl",train);write(root/"validation.jsonl",valid)
    shutil.copyfile(old/"labels.json",root/"labels.json")
    examples=[{k:r[k] for k in ("text","entities")} for r in rows+clean]
    (root/"photo_examples.json").write_text(json.dumps(examples,ensure_ascii=False),encoding="utf8")
    print("context regions",len(rows),"total training",len(train),"validation",len(valid))
