"""Continue the V12 curriculum with paired dose equivalents, limits and package strengths."""
import json
import random
import shutil

from prepare_photo_v12 import ROOT, annotated


def main():
    old = ROOT / "data/processed/cn_photo_v12"
    new = ROOT / "data/processed/cn_photo_v13"
    new.mkdir(exist_ok=True)
    for f in ("validation.jsonl", "labels.json", "photo_examples.json"):
        shutil.copyfile(old/f,new/f)
    rows = [json.loads(s) for s in (old/"train.jsonl").read_text(encoding="utf8").splitlines()]
    seen = {r["text"] for r in rows}
    seen.update(json.loads(s)["text"] for s in (old/"validation.jsonl").read_text(encoding="utf8").splitlines())
    rng = random.Random(12513)
    count = 0
    while count < 430:
        size = rng.choice(["半片","2片","1袋","2丸","1毫升","0.5克","3粒"])
        amount = str(rng.choice([12,15,25,50,100,125,200,300,500]))+"毫克"
        condition = rng.choice(["成人","儿童","老年人"])
        interval = str(rng.choice([1,2,3,4,5]))
        pieces = rng.choice([
            [("POP",condition),(None,"一次"),("DOSE",size),(None,"（以元素计："),("DOSE",amount),(None,"）。")],
            [("POP",condition),(None,"每次"),("DOSE",size),(None,"，相当于"),("DOSE",amount),(None,"。")],
            [(None,"预防剂量为治疗量的"),("DOSE","1/"+interval),(None,"。")],
            [(None,"【注意事项】连续使用一般不超过"),("DURATION",interval+"周"),(None,"。")],
            [(None,"【规格】每粒含"+amount+"。包装为每盒"+interval+"板。")],
            [(None,"如服用"+interval+"天后症状无改善，请就诊。")],
        ])
        pieces = [(None,rng.choice(["","【说明书】","药品说明\n","用药信息。"]))]+pieces
        row=annotated(pieces,count)
        if row["text"] in seen:
            continue
        row.update(id=f"equivalent-{count}",group_id="v13-generated",source_dataset="v13_dose_equivalent_contrast")
        rows.append(row)
        seen.add(row["text"])
        count+=1
    (new/"train.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
    print(len(rows))


if __name__ == "__main__":
    main()
