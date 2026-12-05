"""Build an auditable seven-entity SILVER corpus from real drug leaflets.

Splits are grouped by canonical drug name and duplicate leaflet content.
Original sources never acquire fictitious manual NER annotations: every
derived entity retains its rule_id and the corpus card identifies supervision.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import html
import json
from pathlib import Path
import re
import sys
import unicodedata
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from yaomingbai.weak_label import LABELS, annotate

FIELDS = {
    "用法用量": "dosage", "禁忌": "contraindications", "注意事项": "warnings",
    "孕妇及哺乳期妇女用药": "pregnancy", "孕妇及哺乳期用药": "pregnancy",
    "儿童用药": "children", "老人用药": "elderly", "老年用药": "elderly", "老年患者用药": "elderly",
    "规格": "specification", "有效期": "validity", "贮藏": "storage",
}
NEGATIVE_FIELDS = {"specification", "validity", "storage"}
TAGS = ["O"] + [f"{prefix}-{label}" for label in LABELS for prefix in ["B", "I"]]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean(text: str) -> str:
    # Clean extraction markup/encoding only; never correct numerical values.
    text = re.sub(r"<(?:br\s*/?|/p|/li|/div)\s*>", "\n", text, flags=re.I)
    text = re.sub(r"</?[A-Za-z][^>]*>", "", text)
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("\x00", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


def normalized(text: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).lower())


def family_name(name: str) -> str:
    value = re.sub(r"[（(][^）)]*[）)]", "", unicodedata.normalize("NFKC", name))
    value = re.sub(r"^(?:注射用|吸入用|口服用|外用)", "", value)
    # This is a conservative leakage-prevention key, not chemical equivalence.
    value = re.sub(r"(?:缓释片|控释片|肠溶片|分散片|咀嚼片|薄膜衣片|糖衣片|泡腾片|缓释胶囊|肠溶胶囊|胶囊|颗粒剂?|片剂?|注射液|滴眼液|滴耳液|滴鼻液|口服液|口服溶液|口服混悬液|混悬液|软膏|乳膏|凝胶|粉针剂?|散剂?|滴丸|蜜丸|水丸|丸剂?|糖浆|合剂|溶液|栓剂?|贴剂?|酊剂?|膏剂?|气雾剂|喷雾剂|干混悬剂|冻干粉针剂)$", "", value)
    return normalized(value) or normalized(name)


def stable_number(text: str, seed: int = 42) -> float:
    return int(sha(f"{seed}:{text}")[:16], 16) / 2**64


def simhash(text: str) -> int:
    value = normalized(text)
    grams = Counter(value[i:i + 3] for i in range(max(0, len(value) - 2)))
    # Reproducible sampling bounds preparation cost for multi-page leaflets.
    if len(grams) > 700:
        grams = Counter(dict(sorted(grams.items(), key=lambda item: sha(item[0])[:8])[:700]))
    counts = [0] * 64
    total = sum(grams.values())
    for gram, weight in grams.items():
        bits = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "little")
        while bits:
            lowest = bits & -bits
            counts[lowest.bit_length() - 1] += weight
            bits -= lowest
    return sum(1 << bit for bit, count in enumerate(counts) if count * 2 >= total)


class NearIndex:
    def __init__(self):
        self.buckets = defaultdict(list)
        self.values = []

    def candidates(self, value: int):
        seen = set()
        for band in range(4):
            for index in self.buckets[(band, (value >> (16 * band)) & 65535)]:
                if index not in seen:
                    seen.add(index)
                    if (value ^ self.values[index][0]).bit_count() <= 3:
                        yield self.values[index][1]

    def add(self, value: int, payload):
        index = len(self.values)
        self.values.append((value, payload))
        for band in range(4):
            self.buckets[(band, (value >> (16 * band)) & 65535)].append(index)


def read_documents(path: Path, max_documents: int, seed: int):
    best = {}
    source_rows = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for source_rows, line in enumerate(stream, 1):
            row = json.loads(line)
            values = defaultdict(list)
            for paragraph in row.get("段落", []):
                ext = paragraph.get("扩展字段", {})
                if isinstance(ext, str):
                    try:
                        ext = json.loads(ext)
                    except json.JSONDecodeError:
                        continue
                column = ext.get("列名", "")
                text = clean(str(paragraph.get("内容", "")))
                if column in FIELDS or column in {"标题", "通用名称", "标题链接", "批准文号"}:
                    if text:
                        values[column].append(text)
            name = next(iter(values.get("通用名称") or values.get("标题") or []), "")
            if not name or not values.get("用法用量"):
                continue
            name_key = family_name(name)
            fields = {}
            for column, key in FIELDS.items():
                if column in values:
                    fields[key] = "\n".join(dict.fromkeys(values[column]))
            body_chars = sum(len(t) for k, t in fields.items() if k not in NEGATIVE_FIELDS)
            if body_chars < 35:
                continue
            item = {
                "doc_id": f"mnbvc:{source_rows}", "drug_name": name, "family": name_key,
                "source_url": next(iter(values.get("标题链接", [])), ""),
                "approval_numbers": values.get("批准文号", []), "fields": fields,
            }
            # One representative per drug family; choice does not inspect labels.
            quality = (len(fields), min(body_chars, 18000), -source_rows)
            if name_key not in best or quality > best[name_key][0]:
                best[name_key] = (quality, item)
            if source_rows % 25000 == 0:
                print(f"Read {source_rows:,} source rows; {len(best):,} name families", flush=True)
    documents = [entry[1] for _, entry in sorted(best.items(), key=lambda entry: stable_number(entry[0], seed))[:max_documents]]
    return documents, {"raw_records_scanned": source_rows, "eligible_name_families": len(best), "selected_documents": len(documents)}


def assign_groups(documents: list[dict], seed: int):
    parent = list(range(len(documents)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    exact = {}
    full_names = {}
    near = NearIndex()
    duplicate_links = near_links = name_links = 0
    for i, doc in enumerate(documents):
        # Family suffix parsing alone can miss names with trailing punctuation
        # or parenthesized strength variants. Keep the parenthesis CONTENT and
        # additionally join equal normalized full names before any split.
        full_name = normalized(doc["drug_name"])
        if full_name in full_names:
            union(i, full_names[full_name]); name_links += 1
        else:
            full_names[full_name] = i
        text = "\n".join(doc["fields"].get(k, "") for k in ["dosage", "contraindications", "warnings", "pregnancy", "children", "elderly"])
        norm = normalized(text)
        if norm in exact:
            union(i, exact[norm]); duplicate_links += 1
        else:
            exact[norm] = i
        if len(norm) >= 80:
            signature = simhash(norm)
            for other in near.candidates(signature):
                union(i, other); near_links += 1
            near.add(signature, i)
        if (i + 1) % 2000 == 0:
            print(f"Grouped {i + 1:,} documents", flush=True)
    members = defaultdict(list)
    for i, doc in enumerate(documents):
        members[find(i)].append(doc["family"])
    group_map = {}
    for root, names in members.items():
        key = "drug-family:" + sha("|".join(sorted(names)))[:20]
        number = stable_number(key, seed)
        split = "train" if number < .70 else "validation" if number < .85 else "test"
        group_map[root] = (key, split)
    for i, doc in enumerate(documents):
        doc["group_id"], doc["split"] = group_map[find(i)]
    name_splits = defaultdict(set)
    for doc in documents:
        name_splits[normalized(doc["drug_name"])].add(doc["split"])
    assert all(len(values) == 1 for values in name_splits.values()), "normalized full drug name crosses splits"
    return {"drug_content_groups": len(members), "exact_document_links": duplicate_links, "simhash_document_links": near_links, "normalized_full_name_links": name_links, "largest_group_documents": max(map(len, members.values()))}


def segments(text: str, entities: list[dict], max_chars: int):
    start = 0
    while start < len(text):
        limit = min(start + max_chars, len(text))
        end = limit
        if limit < len(text):
            punctuation = [m.end() + start for m in re.finditer(r"[。！？!?；;\n]", text[start:limit]) if m.end() >= max_chars // 3]
            if not punctuation:
                punctuation = [m.end() + start for m in re.finditer(r"[，,]", text[start:limit]) if m.end() >= max_chars // 2]
            if punctuation:
                end = punctuation[-1]
            for entity in entities:
                if entity["start"] < end < entity["end"]:
                    end = entity["start"] if entity["start"] > start else entity["end"]
                    break
        while start < end and text[start].isspace():
            start += 1
        stop = end
        while stop > start and text[stop - 1].isspace():
            stop -= 1
        if stop > start:
            contained = [dict(entity, start=entity["start"] - start, end=entity["end"] - start) for entity in entities if entity["start"] >= start and entity["end"] <= stop]
            yield start, text[start:stop], contained
        start = end


def build_fragments(documents, max_chars, max_per_doc, seed):
    splits = {name: [] for name in ["train", "validation", "test"]}
    skipped = Counter()
    for doc in documents:
        candidates = []
        for field, text in doc["fields"].items():
            spans = [] if field in NEGATIVE_FIELDS else annotate(text, field)
            for offset, piece, entities in segments(text, spans, max_chars):
                if len(piece) < 5:
                    skipped["too_short"] += 1
                    continue
                if not re.search(r"[\u4e00-\u9fff]", piece):
                    skipped["non_chinese"] += 1
                    continue
                labels_present = {entity["label"] for entity in entities}
                weight = 1 + min(3, len(labels_present)) + (3 if "DURATION" in labels_present else 0) + (2 if "COND" in labels_present else 0)
                rank = stable_number(f"{doc['doc_id']}:{field}:{offset}", seed) / weight
                candidates.append({
                    "id": f"{doc['doc_id']}:{field}:{offset}", "doc_id": doc["doc_id"], "drug_name": doc["drug_name"],
                    "group_id": doc["group_id"], "source_dataset": "liwu/MNBVC medical/20250624",
                    "source_url": doc["source_url"], "field": field, "field_offset": offset,
                    "text": piece, "entities": entities, "label_quality": "silver_regex_v1",
                    "_rank": rank, "_weight": weight,
                })
        positives = sorted((row for row in candidates if row["entities"]), key=lambda row: row["_rank"])
        negatives = sorted((row for row in candidates if not row["entities"]), key=lambda row: row["_rank"])
        chosen = positives[:max_per_doc]
        if negatives and len(chosen) < max_per_doc:
            chosen += negatives[:min(2, max_per_doc - len(chosen))]
        elif negatives and len(chosen) == max_per_doc and stable_number(doc["doc_id"] + ":negative", seed) < .25:
            chosen[-1] = negatives[0]
        splits[doc["split"]].extend(chosen)
    return splits, dict(skipped)


def deduplicate_and_select(splits, max_samples, seed):
    exact = set()
    near = NearIndex()
    filtered = {}
    stats = Counter()
    fractions = {"train": .70, "validation": .15, "test": .15}
    # Train owns a shared phrase; later splits discard it, never move its drug.
    for split in ["train", "validation", "test"]:
        output = []
        for row in sorted(splits[split], key=lambda row: row["_rank"]):
            norm = normalized(row["text"])
            if not norm or norm in exact:
                stats[f"{split}_exact_duplicates_removed"] += 1
                continue
            signature = simhash(norm) if len(norm) >= 25 else None
            if split != "train" and signature is not None and any(previous_split != split for previous_split in near.candidates(signature)):
                stats[f"{split}_cross_split_simhash_matches_removed"] += 1
                continue
            exact.add(norm)
            if signature is not None:
                near.add(signature, split)
            output.append(row)
        limit = int(max_samples * fractions[split])
        positives = [row for row in output if row["entities"]]
        negatives = [row for row in output if not row["entities"]]
        # Leave explicit hard-negative examples rather than train only positives.
        selected = positives[:int(limit * .90)] + negatives[:int(limit * .10)]
        remaining = limit - len(selected)
        if remaining:
            selected += positives[int(limit * .90):int(limit * .90) + remaining]
        filtered[split] = sorted(selected, key=lambda row: stable_number(row["id"] + ":order", seed))
        stats[f"{split}_unique_before_cap"] = len(output)
    return filtered, dict(stats)


def finalize(records):
    counts = {}
    groups = {}
    texts = {}
    for split, rows in records.items():
        entities = Counter()
        fields = Counter()
        for row in rows:
            row.pop("_rank", None); row.pop("_weight", None)
            tags = ["O"] * len(row["text"])
            for entity in row["entities"]:
                start, end, label = entity["start"], entity["end"], entity["label"]
                assert 0 <= start < end <= len(tags)
                assert entity["text"] == row["text"][start:end]
                assert all(tag == "O" for tag in tags[start:end])
                tags[start] = "B-" + label
                tags[start + 1:end] = ["I-" + label] * (end - start - 1)
                entities[label] += 1
            row["tags"] = tags
            fields[row["field"]] += 1
        groups[split] = {row["group_id"] for row in rows}
        texts[split] = {normalized(row["text"]) for row in rows}
        counts[split] = {"samples": len(rows), "documents": len({row["doc_id"] for row in rows}), "groups": len(groups[split]), "entities": dict(entities), "fields": dict(fields), "negative_samples": sum(not row["entities"] for row in rows)}
        if not rows or any(entities[label] == 0 for label in LABELS):
            raise ValueError(f"Empty split or missing class in {split}: {entities}")
    for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert not groups[left] & groups[right], (left, right, "group leakage")
        assert not texts[left] & texts[right], (left, right, "normalized duplicate leakage")
    return counts


def stage_structured_curation():
    source = ROOT / "data/raw/medical_dataset/dosage.zip"
    target = ROOT / "data/curation/medical_dataset_200.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with zipfile.ZipFile(source) as z:
        names = set(z.namelist())
        for name in sorted(names):
            if not name.endswith(".json") or name.startswith("__MACOSX"):
                continue
            txt = name[:-5] + ".txt"
            if txt not in names:
                continue
            raw = z.read(txt).decode("utf-8-sig")
            text = clean(raw)
            annotations = json.loads(z.read(name).decode("utf-8-sig"))
            records.append({"id": "medical_dataset:" + Path(name).stem, "text": text, "source_dataset": "yangsha/Medical_dataset", "revision": "d552ad40699334da5f877665f369f1048b5aedb0", "original_structured_annotations": annotations, "suggested_entities": annotate(text, "dosage"), "status": "manual_table_annotations_no_7class_gold_offsets", "used_in_v1_training": False})
    with target.open("w", encoding="utf-8") as out:
        for row in records:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/mnbvc/medical_20250624.jsonl.gz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/v1")
    parser.add_argument("--max-documents", type=int, default=12000)
    parser.add_argument("--max-samples", type=int, default=24000)
    parser.add_argument("--max-chars", type=int, default=200)
    parser.add_argument("--max-per-document", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    docs, source_stats = read_documents(args.source, args.max_documents, args.seed)
    print(json.dumps(source_stats), flush=True)
    grouping = assign_groups(docs, args.seed)
    print(json.dumps(grouping), flush=True)
    records, skipped = build_fragments(docs, args.max_chars, args.max_per_document, args.seed)
    print("Candidate fragments:", {split: len(rows) for split, rows in records.items()}, flush=True)
    records, dedup = deduplicate_and_select(records, args.max_samples, args.seed)
    counts = finalize(records)
    files = {}
    for split, rows in records.items():
        path = args.output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        files[split] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (args.output_dir / "labels.json").write_text(json.dumps({"entity_types": list(LABELS), "labels": TAGS}, ensure_ascii=False, indent=2), encoding="utf-8")
    curation_count = stage_structured_curation()
    manifest = {"version": "v1", "label_quality": "silver_regex_v1", "source": "liwu/MNBVC medical/20250624", "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(), "seed": args.seed, "parameters": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, "source_statistics": source_stats, "grouping": grouping, "deduplication": dedup, "skipped": skipped, "splits": counts, "files": files, "structured_table_curation_records": curation_count, "leakage_audit": {"shared_group_ids": 0, "cross_split_exact_or_normalized_texts": 0, "near_duplicate_filter": "64-bit character-trigram SimHash; distance <=3 filtered from later splits"}, "limitations": ["All seven-category spans are weak labels, NOT original human NER annotations.", "Test scores measure recovery of these held-out derived labels, not independent clinical accuracy.", "Source leaflets may be stale or contain extraction errors; this is an NLP research corpus, not a prescribing database.", "The 200 manually structured dosage documents are provided separately for curation and future fine-tuning, not mixed into the v1 test."]}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "document_groups.json").write_text(json.dumps([{key: doc[key] for key in ["doc_id", "drug_name", "family", "group_id", "split", "source_url"]} for doc in docs], ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
