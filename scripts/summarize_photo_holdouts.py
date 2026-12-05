"""Pool untouched cohorts evaluated with one frozen model and decoder."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import random

from prepare_photo_corpus import read


def metrics(counts):
    tp,fp,fn=(counts[k] for k in ("tp","fp","fn"))
    def divide(a,b):return a/b if b else 0.0
    return dict(tp=tp,fp=fp,fn=fn,support=tp+fn,precision=divide(tp,tp+fp),
                recall=divide(tp,tp+fn),f1=divide(2*tp,2*tp+fp+fn))


def summarize(inputs):
    scores = Counter()
    by_drug = defaultdict(Counter)
    by_label = defaultdict(Counter)
    images = set()
    identity = None
    rows = 0
    seen_groups=set()
    verified_photos=set()
    for folder in inputs:
        meta=json.loads((folder/"test_photo_metrics.json").read_text(encoding="utf8"))
        keys={k:v for k,v in meta["sha256"].items() if k not in ("ocr","gold")}
        marker=(meta["device"],meta["photo_refinement"],keys)
        if identity is not None and marker!=identity:
            raise ValueError("Cohorts need the same model, device and photo decoder")
        identity=marker
        cohort_drugs=set()
        cohort_photos=set()
        for row in read(folder/"test_photo_predictions.jsonl"):
            drug=row["drug"]
            cohort_drugs.add(drug)
            images.add(row["photo_id"])
            cohort_photos.add(row["photo_id"])
            rows+=1
            def spans(name):return {(e["start"],e["end"],e["label"]) for e in row[name]}
            gold,pred=spans("gold"),spans("predicted")
            for key,entities in (("tp",gold&pred),("fp",pred-gold),("fn",gold-pred)):
                by_drug[drug][key]+=len(entities)
                scores[key]+=len(entities)
                for _,_,label in entities:by_label[label][key]+=1
        if len(cohort_drugs)!=meta["drug_count"]:raise ValueError("Unexpected drug count")
        if seen_groups & cohort_drugs or verified_photos & cohort_photos:raise ValueError("Overlapping cohorts")
        seen_groups.update(cohort_drugs)
        verified_photos.update(cohort_photos)
    rng=random.Random(71213)
    groups=list(by_drug.values())
    draws=sorted(metrics(sum(rng.choices(groups,k=len(groups)),Counter()))["f1"] for _ in range(2000))
    return dict(cohorts=[str(p) for p in inputs],drugs=len(groups),photos=len(images),regions=rows,
                strict=metrics(scores),drug_bootstrap_95_interval=[draws[50],draws[1949]],
                per_label={k:metrics(v) for k,v in sorted(by_label.items())})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",nargs="+",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    summary=summarize(args.inputs)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf8")
    print(summary["strict"])
