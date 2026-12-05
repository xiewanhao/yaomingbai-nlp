"""Collect agreement-labelled OCR contexts from retired photo cohorts for training."""
from collections import defaultdict
import json
from pathlib import Path
import random
import re

from prepare_photo_corpus import key,read,write
from yaomingbai.predict import NERPredictor
from yaomingbai.photo_ner import refine_photo


def collect():
    models=[NERPredictor(Path(f"models/yaomingbai-cn-photo-v{v}/best"),device="cuda") for v in (3,5)]
    rng=random.Random(71213)
    pools=defaultdict(lambda:defaultdict(list))
    seen=set()
    earlier=[Path("data/raw/cn_photo_v1")]+[Path(f"data/raw/cn_photo_v{i}_holdout") for i in range(2,6)]
    partitions=json.loads(Path("data/processed/cn_photo_v1/photo_splits.json").read_text(encoding="utf8"))
    prior_labels=[Path("data/curation/cn_photo_v1/units.jsonl")]+[Path(f"data/curation/cn_photo_v{i}_holdout/units.jsonl") for i in range(2,6)]
    for path in prior_labels:
        seen.update(key(row["text"]) for row in read(path))
    for folder in earlier:
        metadata={r["id"]:r for r in json.loads((folder/"manifest.json").read_text(encoding="utf8"))}
        for photo in read(folder/"ocr.jsonl"):
            pid=photo["id"]
            if folder==earlier[0] and partitions.get(pid)!="train":continue
            full=photo["text"]
            if not full.strip():continue
            results=[refine_photo(full,model.predict(full)["entities"]) for model in models]
            for i,line in enumerate(photo["lines"]):
                a,b=line["start"],line["end"]
                text=full[a:b]
                signature=key(text)
                if signature in seen or not 6<=len(text)<=150 or not re.search(r"[\u3400-\u9fff]",text):continue
                votes=[[e for e in res if a<=e["start"]<b] for res in results]
                if votes[0]!=votes[1] or any(e["end"]>b for e in votes[0]):continue
                if not votes[0] and not re.search(r"药业|公司|批准|规格|包装|每盒|每瓶|含量|指导下购买|滴眼液|颗粒|口服液|胶囊",text):continue
                seen.add(signature)
                entities=[dict(e,start=e["start"]-a,end=e["end"]-a) for e in votes[0]]
                tags=["O"]*len(text)
                for e in entities:
                    x,y=e["start"],e["end"]
                    tags[x:y]=["B-"+e["label"]]+["I-"+e["label"]]*(y-x-1)
                drug=metadata[pid]["drug"]
                pools[drug][bool(entities)].append(dict(id=f"consensus-{pid}-{i}",group_id=drug,
                        text=text,tags=tags,entities=entities,source_dataset="retired_photo_consensus",
                        label_quality="two_checkpoint_silver",photo_id=pid,line=i))
    rows=[]
    for buckets in pools.values():
        for flag,items in buckets.items():
            rows.extend(rng.sample(items,min(8 if flag else 3,len(items))))
    out=Path("data/curation/cn_photo_consensus_v6.jsonl")
    write(out,rows)
    print(len(rows),"lines from",len(pools),"products",flush=True)


if __name__=="__main__":
    collect()
