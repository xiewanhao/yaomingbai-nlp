"""Build the V12 continuation set using explicit daily totals and contrasting non-dose numbers."""
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "data/processed/cn_photo_num_r3"
NEW = ROOT / "data/processed/cn_photo_v12"


def annotated(parts, index):
    text = "".join(value for label, value in parts)
    tags, entities = [], []
    for label, value in parts:
        start = len(tags)
        if label:
            tags.extend(["B-" + label] + ["I-" + label] * (len(value) - 1))
            entities.append(dict(start=start, end=len(tags), text=value, label=label))
        else:
            tags.extend(["O"] * len(value))
    return dict(id=f"total-contrast-{index}", group_id="v12-generated", text=text, tags=tags,
                entities=entities, source_dataset="v12_daily_total_contrast", label_quality="synthetic")


def main():
    NEW.mkdir(exist_ok=True)
    for name in ("labels.json", "validation.jsonl", "photo_examples.json"):
        shutil.copyfile(OLD/name, NEW/name)
    rows = [json.loads(line) for line in (OLD/"train.jsonl").read_text(encoding="utf8").splitlines()]
    seen = {r["text"] for r in rows}
    seen.update(json.loads(line)["text"] for line in (OLD/"validation.jsonl").read_text(encoding="utf8").splitlines())
    rng = random.Random(12512)
    count = 0
    while count < 420:
        unit = rng.choice(["片", "克", "袋", "毫升", "粒", "丸"])
        total = str(rng.choice([2, 3, 4, 5, 6, 8, 10, 12])) + unit
        daily = rng.choice(["一日", "每日", "每天"])
        lead = rng.choice(["总量", "总用量为", "剂量为", "用量", ""])
        n = rng.choice([2, 3, 4])
        common = [(None, "【用法用量】"), ("POP", rng.choice(["成人","儿童"])),
                  (None, daily + lead), ("DOSE", total), (None, "，"), ("FREQ", f"分{n}次"), ("ROUTE", "口服"), (None, "。")]
        variants = [common, common+[(None,f"【有效期】{rng.choice([18,24,36])}个月。")],
                    [(None,f"【规格】每袋装{n}克。")]+common,
                    common+[(None, f"服药{n}天症状未缓解，应咨询医师。")],
                    [(None, f"【规格】每盒{n}板，每板{total}。【有效期】{rng.choice([12,18,24,36])}个月。")]]
        row = annotated(rng.choice(variants), count)
        if row["text"] not in seen:
            rows.append(row)
            seen.add(row["text"])
            count += 1
    with (NEW/"train.jsonl").open("w",encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
    print(len(rows), count)


if __name__ == "__main__":
    main()
