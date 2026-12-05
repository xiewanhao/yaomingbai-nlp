"""Freeze photo splits and OCR line review units, then materialize a reviewed BERT-CRF corpus."""
import argparse
import json
import random
import re
import shutil
import unicodedata
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

RAW = Path("data/raw/cn_photo_v1")
OUT = Path("data/processed/cn_photo_v1")
CUR = Path("data/curation/cn_photo_v1")
OLD = Path("data/processed/v1")
TAGS = dict(D="DOSE", F="FREQ", R="ROUTE", T="DURATION", P="POP", C="COND", M="MODAL")
DOSE = re.compile(r"一次|一日|每日|每天|每次|成人|疗程|口服|饭后|小时|每晚|喷入|滴入|咀嚼|分次")
CAUTION = re.compile(r"禁用|慎用|禁服|孕妇|儿童|停用|过敏者|遵医嘱|医师指导|不超过|药师指导")


def read(path):
    return [json.loads(v) for v in path.read_text(encoding="utf-8-sig").splitlines() if v.strip()]


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")


def key(text):
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", text).casefold())


def select(holdout=False, round_number=2, training_version=None):
    OUT.mkdir(exist_ok=True, parents=True)
    CUR.mkdir(exist_ok=True, parents=True)
    images = {r["id"]: r for r in json.loads((RAW/"manifest.json").read_text(encoding="utf8"))}
    rng = random.Random(12577)
    candidates = defaultdict(lambda: defaultdict(list))
    ocr = read(RAW / "ocr.jsonl")
    assert len(ocr) == len(images)
    for record in ocr:
        photo = images[record["id"]]
        for i, line in enumerate(record["lines"]):
            text = record["text"][line["start"]:line["end"]]
            if not 4 <= len(text) <= 140 or len(re.findall(r"[\u3400-\u9fff]",text)) < 3:
                continue
            category = "directions" if DOSE.search(text) else "warning" if CAUTION.search(text) else "other"
            candidates[photo["drug"]][category].append(dict(photo_id=record["id"], line=i, text=text,
                    box=line["box"], source_offset=line["start"], group_id=photo["drug"], stratum=category))
    # Distribute drugs with visible directions across all three partitions.
    strata = defaultdict(list)
    for drug, rows in candidates.items():
        strata[bool(rows["directions"])].append(drug)
    partitions = {}
    for drugs in strata.values():
        drugs.sort()
        rng.shuffle(drugs)
        v = max(1, round(len(drugs)*.18)) if len(drugs)>=4 else 0
        for i, drug in enumerate(drugs):
            partitions[drug] = "test" if i<v else "validation" if i<2*v else "train"
    (OUT/"photo_splits.json").write_text(json.dumps({r["id"]:partitions.get(r["drug"],"unlabeled")
            for r in images.values()}, indent=2), encoding="utf8")
    if holdout:
        partitions = {drug: "test" for drug in candidates}
        (OUT/"photo_splits.json").write_text(json.dumps({r["id"]:"test" for r in images.values()},indent=2),encoding="utf8")
    rows, seen = [],set()
    if holdout:
        # Do not count memorized whole lines from the previous photo corpus or new fine-tuning mix.
        earlier = [Path("data/curation/cn_photo_v1/units.jsonl"), Path(f"data/processed/cn_photo_v{training_version or round_number}/train.jsonl")]
        earlier.extend(Path(f"data/curation/cn_photo_v{i}_holdout/units.jsonl") for i in range(2,round_number))
        for path in earlier:
            seen.update(key(r["text"]) for r in read(path))
    for drug in sorted(partitions):
        for category, limit in (("directions",6),("warning",2),("other",2)):
            pool=candidates[drug][category]
            rng.shuffle(pool)
            count=0
            for row in pool:
                signature=key(row["text"])
                if signature in seen or len(signature)<3:
                    continue
                seen.add(signature)
                rows.append(dict(id=f"L{len(rows):03}",split=partitions[drug],**row))
                count+=1
                if count==limit:
                    break
    write(CUR/"units.jsonl",rows)
    # Contact sheets retain the original pixels for reviewing labels before any inference.
    for start in range(0,len(rows),24):
        sheet=Image.new("RGB",(1120,12*88),"white")
        draw=ImageDraw.Draw(sheet)
        for j,row in enumerate(rows[start:start+24]):
            with Image.open(images[row["photo_id"]]["path"]) as raw:
                im=ImageOps.exif_transpose(raw).convert("RGB")
                l,t,r,b=row["box"]
                patch=im.crop((max(0,int(im.width*l)-2),max(0,int(im.height*t)-2),
                               min(im.width,int(im.width*r)+3),min(im.height,int(im.height*b)+3)))
                scale=min(500/patch.width,65/patch.height)
                patch=patch.resize((max(1,round(scale*patch.width)), max(1,round(scale*patch.height))))
            x=j//12*560;y=j%12*88
            draw.text((x+2,y+2),row["id"],fill="black")
            sheet.paste(patch,(x+42,y+4))
        sheet.save(CUR/f"review_{start:03}.jpg",quality=90)


def build(holdout=False):
    rows=read(CUR/"units.jsonl")
    photos={r["id"]:r["text"] for r in read(RAW/"ocr.jsonl")} if holdout else {}
    by_id={r["id"]:r for r in rows}
    notes=(CUR/"annotations.txt").read_text(encoding="utf-8-sig").splitlines()
    seen=set()
    corpus=defaultdict(list)
    for line in notes:
        if not line.strip():continue
        unit,*entries=line.split()
        assert unit not in seen
        seen.add(unit)
        r=by_id[unit]
        if entries==["SKIP"]:continue
        tags=["O"]*len(r["text"])
        entities=[]
        for entry in entries:
            label,word=TAGS[entry[0]],entry[1:].replace("␣"," ").replace("↵","\n")
            word,ordinal_mark,ordinal=word.partition("@")
            source=photos[r["photo_id"]][r["source_offset"]:] if "\n" in word else r["text"]
            hits=[h for h in re.finditer(re.escape(word),source) if h.start()<len(r["text"])]
            if ordinal_mark:
                hits=hits[int(ordinal)-1:int(ordinal)]
            if not hits:raise ValueError((unit,word,r["text"]))
            for hit in hits:
                a,b=hit.span()
                if any(tag!="O" for tag in tags[a:b]):raise ValueError((unit,entry))
                clipped=min(b,len(tags))
                tags[a:clipped]=["B-"+label]+["I-"+label]*(clipped-a-1)
                entities.append(dict(start=a,end=b,label=label,text=word))
        corpus[r["split"]].append(dict(**r,tags=tags,entities=sorted(entities,key=lambda e:e['start']),
                   label_quality="assistant_reviewed_photo_line",source_dataset=RAW.name))
    assert seen==set(by_id),set(by_id)-seen
    for split,records in corpus.items():
        write(OUT/f"photo_{split}.jsonl",records)
    if holdout:
        return
    holdout=corpus["validation"]+corpus["test"]
    held_names={r["group_id"] for r in holdout}
    keys={key(r["text"]) for r in holdout}
    replay=[r for r in read(OLD/"train.jsonl") if r["drug_name"] not in held_names and key(r["text"]) not in keys]
    rng=random.Random(61203)
    training=rng.sample(replay,256)
    for iteration in range(4):
        training.extend(dict(r,id=f"{r['id']}-r{iteration}") for r in corpus["train"])
    rng.shuffle(training)
    write(OUT/"train.jsonl",training)
    for name in ("validation","test"):
        write(OUT/f"{name}.jsonl",corpus[name])
    shutil.copyfile(OLD/"labels.json",OUT/"labels.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["select","build"])
    p.add_argument("--holdout",action="store_true")
    p.add_argument("--round",type=int,default=2)
    p.add_argument("--training-version",type=int)
    args=p.parse_args()
    if args.holdout:
        RAW, CUR, OUT = (Path(f"data/{d}/cn_photo_v{args.round}_holdout") for d in ("raw","curation","processed"))
    if args.stage=="select":
        select(args.holdout,args.round,args.training_version)
    else:
        build(args.holdout)
