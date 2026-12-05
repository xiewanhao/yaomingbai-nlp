"""Read-only, independent audit of the frozen v1 silver corpus (stdlib only)."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/v1"
OUT = ROOT / "reports/v1"
SPLITS = ("train", "validation", "test")
TYPES = ("DOSE", "FREQ", "ROUTE", "DURATION", "POP", "COND", "MODAL")


def norm(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).lower())


def family(name):
    text = re.sub(r"[（(][^）)]*[）)]", "", unicodedata.normalize("NFKC", name))
    text = re.sub(r"^(?:注射用|吸入用|口服用|外用)", "", text)
    text = re.sub(r"(?:缓释片|控释片|肠溶片|分散片|咀嚼片|薄膜衣片|糖衣片|泡腾片|缓释胶囊|肠溶胶囊|胶囊|颗粒剂?|片剂?|注射液|滴眼液|滴耳液|滴鼻液|口服液|口服溶液|口服混悬液|混悬液|软膏|乳膏|凝胶|粉针剂?|散剂?|滴丸|蜜丸|水丸|丸剂?|糖浆|合剂|溶液|栓剂?|贴剂?|酊剂?|膏剂?|气雾剂|喷雾剂|干混悬剂|冻干粉针剂)$", "", text)
    return norm(text) or norm(name)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    docs = json.loads((DATA / "document_groups.json").read_text(encoding="utf-8"))
    allowed = {"O"} | {f"{prefix}-{kind}" for kind in TYPES for prefix in ("B", "I")}
    doc_index = {r["doc_id"]: r for r in docs}
    errors = []
    stats = {}
    rows = {}
    sets = {}
    all_ids = Counter()
    group_families = defaultdict(list)
    group_splits = defaultdict(set)
    normalized_name_splits = defaultdict(set)
    for doc in docs:
        group_families[doc["group_id"]].append(doc["family"])
        group_splits[doc["group_id"]].add(doc["split"])
        normalized_name_splits[norm(doc["drug_name"])].add(doc["split"])
        if family(doc["drug_name"]) != doc["family"]:
            errors.append([doc["doc_id"], "family_name mismatch"])
    for group_id, names in group_families.items():
        expected = "drug-family:" + sha("|".join(sorted(names)))[:20]
        if group_id != expected:
            errors.append([group_id, "hash of final member families mismatch"])
        if len(group_splits[group_id]) != 1:
            errors.append([group_id, "document_groups crosses splits"])
    for name, splits in normalized_name_splits.items():
        if len(splits) > 1:
            errors.append([name, "normalized complete drug name crosses splits in document manifest"])
    for split in SPLITS:
        file = DATA / f"{split}.jsonl"
        records = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        rows[split] = records
        counts, fields = Counter(), Counter()
        source_ok = silver = negatives = 0
        split_sets = {key: set() for key in ("groups", "docs", "families", "drug_names", "source_urls", "raw_texts", "normalized_texts")}
        for record in records:
            rid, text, entities, tags = record["id"], record["text"], record["entities"], record["tags"]
            all_ids[rid] += 1
            source = urlparse(record.get("source_url", ""))
            source_ok += bool(source.scheme in ("http", "https") and source.netloc)
            silver += record.get("label_quality") == "silver_regex_v1"
            negatives += not entities
            fields[record["field"]] += 1
            expected_tags = ["O"] * len(text)
            last_end = 0
            if len(tags) != len(text):
                errors.append([rid, "text/tag length mismatch"])
            if set(tags) - allowed:
                errors.append([rid, "unknown BIO tag"])
            for entity in entities:
                a, b, label = entity["start"], entity["end"], entity["label"]
                if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text):
                    errors.append([rid, "invalid entity offsets"])
                    continue
                if a < last_end:
                    errors.append([rid, "entity spans overlap or unsorted"])
                last_end = b
                if label not in TYPES:
                    errors.append([rid, "unknown entity type"])
                if text[a:b] != entity["text"]:
                    errors.append([rid, "entity text mismatch"])
                if not entity.get("rule_id"):
                    errors.append([rid, "missing rule provenance"])
                expected_tags[a] = "B-" + label
                expected_tags[a+1:b] = ["I-" + label] * (b-a-1)
                counts[label] += 1
            if tags != expected_tags:
                errors.append([rid, "BIO differs from independently rebuilt spans"])
            doc = doc_index.get(record["doc_id"])
            if doc is None:
                errors.append([rid, "doc missing in group manifest"])
            else:
                for key in ("drug_name", "group_id", "source_url"):
                    if doc[key] != record[key]:
                        errors.append([rid, "record/manifest " + key + " mismatch"])
                if doc["split"] != split:
                    errors.append([rid, "record split differs from group manifest"])
            split_sets["groups"].add(record["group_id"])
            split_sets["docs"].add(record["doc_id"])
            split_sets["families"].add(family(record["drug_name"]))
            split_sets["drug_names"].add(norm(record["drug_name"]))
            split_sets["source_urls"].add(record["source_url"])
            split_sets["raw_texts"].add(text)
            split_sets["normalized_texts"].add(norm(text))
        actual = {"samples": len(records), "documents": len(split_sets["docs"]), "groups": len(split_sets["groups"]),
                  "entities": dict(counts), "fields": dict(fields), "negative_samples": negatives}
        if actual != manifest["splits"][split]:
            errors.append([split, "computed counts differ from manifest"])
        actual["valid_source_urls"] = source_ok
        actual["silver_marked_samples"] = silver
        actual["file_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        actual["manifest_hash_matches"] = actual["file_sha256"] == manifest["files"][split]["sha256"]
        if not actual["manifest_hash_matches"]:
            errors.append([split, "file SHA256 mismatch"])
        stats[split] = actual
        sets[split] = split_sets
    leaks = {}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        leaks[f"{left}/{right}"] = {key: len(sets[left][key] & sets[right][key]) for key in sets[left]}
        for key, count in leaks[f"{left}/{right}"].items():
            if count:
                errors.append([f"{left}/{right}", f"{key} leakage: {count}"])
    group_size = Counter(len(names) for names in group_families.values())
    report = {"status": "PASS_STRUCTURE_WITH_SILVER_LABEL_LIMITATIONS" if not errors else "FAIL_STRUCTURE",
              "dataset_quality": manifest.get("label_quality"), "document_manifest_records": len(docs),
              "document_manifest_unique_doc_ids": len(doc_index), "document_manifest_group_count": len(group_families),
              "document_manifest_family_count": len({d['family'] for d in docs}),
              "largest_group_documents": max(map(len,group_families.values())),
              "multi_family_groups": sum(len(names)>1 for names in group_families.values()),
              "duplicate_sample_ids": sum(v-1 for v in all_ids.values()),
              "counts": stats, "cross_split_intersections": leaks, "errors": errors}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_audit_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    main()
