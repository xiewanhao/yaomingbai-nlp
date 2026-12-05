"""Combine independently reviewed leaflet segments and noisy variants with V7 replay."""
from pathlib import Path
import json
import random
import re
import shutil
from prepare_photo_corpus import TAGS, key, read, write

root=Path("data/processed/cn_photo_v8")
base=Path("data/processed/cn_photo_v7")


def reviewed_rows():
    corpus=read(Path("data/curation/cn_photo_teacher_240.jsonl"))
    for line in Path("data/curation/cn_photo_v8_leaflet_annotations.txt").read_text(encoding="utf8").splitlines():
        index,*values=line.split()
        source=corpus[int(index)]
        text=source["text"]
        entities=[]
        tags=["O"]*len(text)
        for token in values:
            label,value=TAGS[token[0]],token[1:]
            hits=list(re.finditer(re.escape(value),text))
            if not hits:raise ValueError((index,value))
            for match in hits:
                a,b=match.span()
                if any(t!="O" for t in tags[a:b]):raise ValueError((index,value))
                tags[a:b]=["B-"+label]+["I-"+label]*(b-a-1)
                entities.append(dict(start=a,end=b,label=label,text=value))
        yield dict(id=source["id"],group_id=source["drug"],drug_name=source["drug"],text=text,tags=tags,
                   entities=sorted(entities,key=lambda e:e["start"]),source_dataset="mnbvc_reviewed_photo_v8",
                   label_quality="assistant_reviewed_leaflet")


def perturb(row,rng,index):
    # Insert layout boundaries and vary common OCR glyph confusions, without changing a digit.
    glyphs={"服":"眼","禁":"楚","用":"甩","医":"区","遵":"尊","嘱":"瞩","童":"量","量":"星",
            "成":"戊","毫":"亳","日":"曰","片":"斤","患":"息","妇":"妁","须":"项","忌":"忘","期":"明"}
    text=row["text"]
    chars=list(text)
    cand=[i for i,c in enumerate(chars) if c in glyphs]
    if cand and rng.random()<.6:
        i=rng.choice(cand)
        chars[i]=glyphs[chars[i]]
    cut=rng.randrange(2,len(chars)-1) if len(chars)>4 and rng.random()<.7 else len(chars)
    inserted="\n" if cut<len(chars) else ""
    noisy="".join(chars[:cut])+inserted+"".join(chars[cut:])
    tags=["O"]*len(noisy)
    entities=[]
    for entity in row["entities"]:
        a=entity["start"]+int(bool(inserted) and entity["start"]>=cut)
        b=entity["end"]+int(bool(inserted) and entity["end"]>cut)
        label=entity["label"]
        tags[a:b]=["B-"+label]+["I-"+label]*(b-a-1)
        entities.append(dict(start=a,end=b,label=label,text=noisy[a:b]))
    return dict(row,id=f"leaf-v8-{index}",text=noisy,tags=tags,entities=entities,
                source_dataset="perturbed_reviewed_leaflets",label_quality="augmented_reviewed")


if __name__=="__main__":
    root.mkdir(exist_ok=True,parents=True)
    rng=random.Random(82175)
    old=read(base/"train.jsonl")
    dev=sum((read(Path(f"data/processed/cn_photo_v{n}_holdout/photo_test.jsonl")) for n in (6,7,8)),[])
    reserved={r["group_id"] for r in dev}
    keys={key(r["text"]) for r in dev}
    fresh=[r for r in reviewed_rows() if r["group_id"] not in reserved and key(r["text"]) not in keys]
    # Hold out the model-selection photos used in V7.
    valid=read(base/"validation.jsonl")
    banned={r["group_id"] for r in valid}
    keys.update(key(r["text"]) for r in valid)
    fresh=[r for r in fresh if r["group_id"] not in banned and key(r["text"]) not in keys]
    eligible=[r for r in old if key(r["text"]) not in keys and r.get("drug_name") not in reserved]
    rows=rng.sample(eligible,min(2800,len(eligible)))+fresh
    rows.extend(perturb(row,rng,i*len(fresh)+j) for i in range(4) for j,row in enumerate(fresh))
    rng.shuffle(rows)
    write(root/"train.jsonl",rows)
    write(root/"validation.jsonl",valid)
    shutil.copyfile(base/"labels.json",root/"labels.json")
    examples=[r for r in json.loads((base/"photo_examples.json").read_text(encoding="utf8")) if key(r["text"]) not in keys]
    examples.extend({k:r[k] for k in ("text","entities")} for r in fresh)
    (root/"photo_examples.json").write_text(json.dumps(examples,ensure_ascii=False),encoding="utf8")
    print("reviewed",len(fresh),"training",len(rows))
