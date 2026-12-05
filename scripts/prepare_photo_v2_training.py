"""Replay real labels and add controlled, synthetic OCR contexts for photo NER."""
import argparse
import json
import random
import re
import shutil
from pathlib import Path

from prepare_photo_corpus import OLD, OUT, key, read, write
from yaomingbai.photo_ner import refine_photo
from yaomingbai.photo_clauses import clause_entities


def make_examples(rng, count):
    # Values are linguistic fixtures. No template is paired with a product name.
    rows = []
    seen = set()
    pick = rng.choice
    while len(rows) < count:
        prefix = pick(["【用法用量】", "用法：", "剂量与用法 ", "", "说明书\n"])
        number = pick(["1", "2", "3", "1～2", "2-3", "一", "半"])
        interval = pick(["4～6", "6至8", "8", "12", "十二", "4-8"])
        limit = pick(["2", "3", "4", "三", "四"])
        route = pick(["喷鼻", "滴鼻", "鼻腔喷入", "滴眼", "开水冲服", "咀嚼", "口服"])
        unit = {"喷鼻":"喷","滴鼻":"滴","鼻腔喷入":"喷","滴眼":"滴","开水冲服":"袋",
                "咀嚼":"片","口服":"粒"}[route]
        age = pick(["儿童", "成人", "老年人", "小儿", "6岁以上儿童", "12岁以下", "8岁以上"])
        frequency = pick(["早晚各一次", "早、晚各1次", "早晨和睡前各一次", "饭前半小时",
                          "餐后30分钟", "每晚一次", "每日早晚各1次", "一日3次"])
        time = pick(["每隔", "间隔", "隔"]) + interval + "小时"
        cap = pick(["一日", "每天", "24小时内", "一昼夜内"]) + pick(["不得超过","至多","最多","不超过"]) + limit + "次"
        regimen = pick(["重复用药一次", "重复使用1次", "再服一次", "服用一次"])
        sep = pick(["，","。","；"," ", "："])
        parts = pick([
            [(age,"POP"),("，每次",None),(number+unit,"DOSE"),(sep,None),(frequency,"FREQ")],
            [(time+regimen,"FREQ"),(sep,None),(cap,"FREQ")],
            [(route,"ROUTE"),(sep,None),(age,"POP"),("一次"+pick(["","每侧","每孔"]),None),
             (number+unit,"DOSE"),(sep,None),(frequency,"FREQ")],
            [(age,"POP"),(pick(["酌减","遵医嘱","慎用"]),"MODAL"),(sep,None),(route,"ROUTE")],
            [(route,"ROUTE"),(sep,None),(frequency,"FREQ"),("服用。连续使用",None),
             (pick(["3天","5日","两周","7～10天"]),"DURATION")],
            [(pick(["每盒","包装规格","有效期","生产批号","密闭保存，不超过","用量不清晰 "]),None),
             (pick(["20℃","24个月","2×12片","30袋/盒","1.5境","2.0啧"]),None)],
        ])
        text = prefix
        tags = ["O"]*len(text)
        entities = []
        for value, label in parts:
            start = len(text)
            text += value
            if label:
                tags.extend(["B-"+label]+["I-"+label]*(len(value)-1))
                entities.append(dict(start=start,end=len(text),text=value,label=label))
            else:
                tags.extend(["O"]*len(value))
        if text in seen:
            continue
        seen.add(text)
        rows.append(dict(id=f"aug-{len(rows)}",group_id="photo-v2-synthetic",text=text,tags=tags,
                         entities=entities,source_dataset="synthetic_photo_v2",label_quality="synthetic"))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version",type=int,choices=[2,3,4,5,6,7],default=2)
    args = parser.parse_args()
    dest = Path(f"data/processed/cn_photo_v{args.version}")
    dest.mkdir(parents=True,exist_ok=True)
    rng = random.Random(71209)
    photo = read(OUT/"photo_train.jsonl")
    validation = read(OUT/"photo_validation.jsonl")
    known_test = read(OUT/"photo_test.jsonl")
    reserved = {r["group_id"] for r in validation+known_test}
    reserved_texts = {key(r["text"]) for r in validation+known_test}
    if args.version>=7:
        for number in (6,7):
            dev=read(Path(f"data/processed/cn_photo_v{number}_holdout/photo_test.jsonl"))
            reserved.update(r["group_id"] for r in dev)
            reserved_texts.update(key(r["text"]) for r in dev)
    replay = [r for r in read(OLD/"train.jsonl") if r.get("drug_name") not in reserved]
    rows = rng.sample(replay,640) + [dict(r,id=f"{r['id']}-{i}") for i in range(3) for r in photo]
    rows.extend(make_examples(rng,420))
    if args.version >= 3:
        reviewed = [dict(r,id=f"b{n}-{r['id']}") for n in range(2,min(6,args.version))
                    for r in read(Path(f"data/processed/cn_photo_v{n}_holdout/photo_test.jsonl"))]
        complete = [r for r in reviewed if all(e["end"]<=len(r["text"]) for e in r["entities"])]
        rows.extend(dict(r,id=f"review2-{r['id']}-{i}") for i in range(3) for r in complete)
        # Learn the same annotations in a cluttered photo context. Boundary line breaks stay O.
        pool = photo+complete
        for i in range(280):
            lines = rng.sample(pool,rng.randint(2,5))
            text = "\n".join(r["text"] for r in lines)
            tags = []
            entities = []
            for j,line in enumerate(lines):
                if j: tags.append("O")
                offset = len(tags)
                entities.extend(dict(e,start=e["start"]+offset,end=e["end"]+offset) for e in line["entities"])
                tags.extend(line["tags"])
            rows.append(dict(id=f"context-{i}",group_id="augmented-photo-context",text=text,tags=tags,
                             entities=entities,source_dataset="mixed_reviewed_photo_lines",
                             label_quality="augmented_reviewed"))
        if args.version >= 4:
            for i in range(220):
                line=rng.choice([r for r in pool if len(r["text"])>8 and r["entities"]])
                position=rng.randrange(2,len(line["text"])-2)
                text=line["text"][:position]+"\n"+line["text"][position:]
                tags=line["tags"].copy()
                tags.insert(position,tags[position] if tags[position].startswith("I-") else "O")
                entities=[dict(e,start=e["start"]+(e["start"]>=position),end=e["end"]+(e["end"]>position))
                          for e in line["entities"]]
                for e in entities:e["text"]=text[e["start"]:e["end"]]
                rows.append(dict(id=f"wrap-{i}",group_id="augmented-photo-context",text=text,tags=tags,
                                  entities=entities,source_dataset="rewrapped_reviewed_photo_lines",label_quality="augmented_reviewed"))
        if args.version >= 5:
            # The deployable reference index contains only real lines admitted to training.
            index = [{k:r[k] for k in ("text","entities")} for r in pool if key(r["text"]) not in reserved_texts]
            (dest/"photo_examples.json").write_text(json.dumps(index,ensure_ascii=False),encoding="utf8")
            # Learn additional constructions from real historical leaflet passages.
            # These grammar-assisted labels are silver and are used for training only.
            enriched=[]
            seen_text=set()
            rng.shuffle(replay)
            for record in replay:
                text=record["text"]
                if len(text)>320 or text in seen_text or not re.search(
                    r"岁|滴眼|滴入|结膜|慎用|涂抹|外用|指导下|必要时|睡前|药师|停用|停药|酌减|忌食|服用|小时",text
                ):
                    continue
                entities=refine_photo(text,record["entities"])
                old_spans={(e["start"],e["end"],e["label"]) for e in record["entities"]}
                if old_spans=={(e["start"],e["end"],e["label"]) for e in entities}:
                    continue
                tags=["O"]*len(text)
                for e in entities:
                    a,b=e["start"],e["end"]
                    tags[a:b]=["B-"+e["label"]]+["I-"+e["label"]]*(b-a-1)
                enriched.append(dict(record,entities=entities,tags=tags,id=f"extra-{record['id']}",
                                     source_dataset="legacy_leaflet_photo_enrichment",label_quality="grammar_silver"))
                seen_text.add(text)
                if len(enriched)==720:break
            rows.extend(enriched)
        if args.version>=6:
            rows.extend(read(Path("data/curation/cn_photo_consensus_v6.jsonl")))
        if args.version>=7:
            # Keep cohorts 6 and 7 exclusively for development evaluation.
            # Mine condition contexts in the old leaflet training split.
            extras=[]
            fingerprints=set()
            for record in replay:
                text=record["text"]
                if len(text)>240 or text in fingerprints:continue
                before=record["entities"]
                after=clause_entities(text,before)
                if not ({(e["text"],e["label"]) for e in after}-
                        {(e["text"],e["label"]) for e in before}):continue
                tags=["O"]*len(text)
                for e in after:
                    a,b=e["start"],e["end"]
                    tags[a:b]=["B-"+e["label"]]+["I-"+e["label"]]*(b-a-1)
                extras.append(dict(record,id="clause-"+record["id"],tags=tags,entities=after,
                                   label_quality="grammar_silver",source_dataset="legacy_clause_curriculum"))
                fingerprints.add(text)
                if len(extras)==900:break
            rows.extend(extras)
    rows = [r for r in rows if key(r["text"]) not in reserved_texts]
    rng.shuffle(rows)
    write(dest/"train.jsonl",rows)
    write(dest/"validation.jsonl",validation)
    shutil.copyfile(OUT/"labels.json",dest/"labels.json")
    print("training/validation",len(rows),len(validation))
