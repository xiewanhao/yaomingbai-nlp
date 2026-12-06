"""Expand the photo curriculum with contrastive weight-based and staged regimens."""
import json
import random
import shutil

from prepare_photo_v12 import ROOT, annotated


def main():
    source = ROOT / "data/processed/cn_photo_v13"
    target = ROOT / "data/processed/cn_photo_v15"
    target.mkdir(exist_ok=True)
    for name in ("validation.jsonl", "labels.json", "photo_examples.json"):
        shutil.copyfile(source/name,target/name)
    rows = [json.loads(line) for line in (source/"train.jsonl").read_text(encoding="utf8").splitlines()]
    seen = {row["text"] for row in rows}
    seen.update(json.loads(line)["text"] for line in (target/"validation.jsonl").read_text(encoding="utf8").splitlines())
    rng = random.Random(12515)
    extra = 0
    while extra < 520:
        amount = str(rng.choice([0.2,0.4,0.8,1.2,2.4,4,6,8,16]))
        limit = str(rng.choice([2,3,4,6,8,12,24]))
        unit = rng.choice(["毫克","mg","克","毫升"])
        prefix = rng.choice(["成人","儿童","老年人"])
        templates = [
            [("POP",prefix),(None,"一日剂量按体重"),("DOSE",amount+unit+"/kg"),(None,"。")],
            [("POP",prefix),("FREQ","每"+limit+"小时"),("DOSE",amount+unit),(None,"。")],
            [(None,"最初"),("DURATION",limit+"天"),(None,"每次"),("DOSE",amount+unit),(None,"。")],
            [(None,"【规\n格】\n"+amount+unit+"。\n【用法用量】每次"),("DOSE",limit+"袋"),(None,"。")],
            [(None,"【冲泡方法】加入温水约"+limit+"毫升，搅匀。")],
            [(None,"肾功能指标为"+amount+"ml/分钟。")],
        ]
        parts = [(None,rng.choice(["","说明书。","使用说明\n","【药品信息】"]))]+rng.choice(templates)
        row = annotated(parts,extra)
        if row["text"] in seen:
            continue
        seen.add(row["text"])
        row.update(id=f"phase-{extra}",group_id="v15-generated",source_dataset="v15_regimen_contrast")
        rows.append(row)
        extra += 1
    (target/"train.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
    print(len(rows),extra)


if __name__ == "__main__":
    main()
