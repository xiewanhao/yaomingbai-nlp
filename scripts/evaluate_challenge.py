"""Evaluate ONE already-selected checkpoint on the synthetic challenge set.

Example (PowerShell, from the project root)::

    .venv/Scripts/python.exe scripts/evaluate_challenge.py `
      --model artifacts/models/medication_ner_v1/best `
      --output artifacts/evaluation/challenge_v1

This script never trains, compares checkpoints or selects a model. Its labels
are assistant-authored diagnostic annotations, NOT human gold or clinical
evaluation. It refuses truncation and refuses overwriting prior results.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from yaomingbai.metrics import bio_to_entities, entity_metrics

TYPES = ("DOSE", "FREQ", "ROUTE", "DURATION", "POP", "COND", "MODAL")
QUALITY = "assistant_authored_not_human_gold"
SOURCE = "assistant_authored_synthetic_challenge_v1"
LIMITATION = (
    "Assistant-authored synthetic diagnostic set, not human gold, not clinical "
    "evaluation. It must not be used for training, tuning or checkpoint selection. "
    "Small designed examples do not estimate real-world drug-label performance."
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _entity_dicts(text: str, tags: list[str]) -> list[dict]:
    return [
        {"start": a, "end": b, "label": label, "text": text[a:b]}
        for a, b, label in bio_to_entities(tags, strict=True)
    ]


def read_challenge(path: Path) -> list[dict]:
    rows = []
    allowed = {"O"} | {f"{prefix}-{label}" for prefix in ("B", "I") for label in TYPES}
    seen_ids = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        text, tags = row["text"], row["tags"]
        if not isinstance(text, str) or not text or len(text) != len(tags):
            raise ValueError(f"Line {line_number}: nonempty text and aligned tags are required")
        if row["id"] in seen_ids:
            raise ValueError(f"Line {line_number}: duplicate id {row['id']!r}")
        seen_ids.add(row["id"])
        if row.get("source_dataset") != SOURCE or row.get("label_quality") != QUALITY:
            raise ValueError(f"Line {line_number}: unexpected dataset provenance or label quality")
        for position, tag in enumerate(tags):
            if tag not in allowed:
                raise ValueError(f"Line {line_number}: invalid tag {tag!r}")
            if tag.startswith("I-") and (
                position == 0 or tags[position - 1] not in ("B-" + tag[2:], tag)
            ):
                raise ValueError(f"Line {line_number}: illegal BIO continuation at {position}")
        entities = _entity_dicts(text, tags)
        if entities != row["entities"]:
            raise ValueError(f"Line {line_number}: entity offsets/text and BIO tags disagree")
        rows.append(row)
    if not rows:
        raise ValueError("Challenge file is empty")
    return rows


def _comparison(row: dict, predicted_tags: list[str]) -> dict:
    if len(predicted_tags) != len(row["text"]):
        raise ValueError(f"Prediction length mismatch for {row['id']}")
    gold = row["entities"]
    predicted = _entity_dicts(row["text"], predicted_tags)
    key = lambda entity: (entity["start"], entity["end"], entity["label"])
    gold_keys = {key(e) for e in gold}
    predicted_keys = {key(e) for e in predicted}
    return {
        "id": row["id"],
        "text": row["text"],
        "source_dataset": SOURCE,
        "label_quality": QUALITY,
        "gold_tags": row["tags"],
        "predicted_tags": predicted_tags,
        "gold_entities": gold,
        "predicted_entities": predicted,
        "matched_entities": [e for e in predicted if key(e) in gold_keys],
        "false_positive_entities": [e for e in predicted if key(e) not in gold_keys],
        "false_negative_entities": [e for e in gold if key(e) not in predicted_keys],
        "entity_exact_match": gold_keys == predicted_keys,
        "tag_exact_match": row["tags"] == predicted_tags,
    }


def _pretty_entities(entities: list[dict]) -> str:
    if not entities:
        return "无"
    return "；".join(f"{e['label']}={e['text']} [{e['start']},{e['end']})" for e in entities)


def write_case_report(path: Path, records: list[dict], metrics: dict, limit: int) -> None:
    groups = (
        ("正确案例（含实体）", [r for r in records if r["tag_exact_match"] and r["gold_entities"]]),
        ("正确难负例（全 O）", [r for r in records if r["tag_exact_match"] and not r["gold_entities"]]),
        ("错误案例", [r for r in records if not r["tag_exact_match"]]),
    )
    lines = [
        "# 助手编写合成诊断集：正确与错误案例", "",
        "**标签质量：assistant_authored_not_human_gold。不是人工金标或临床评估。**", "",
        "仅评估调用者事先选定的一个模型；本集不得用于训练、调参或选择检查点。", "",
        f"样本数：{len(records)}；严格实体级 F1：{metrics['f1']:.4f}；宏平均 F1：{metrics['macro_f1']:.4f}。", "",
        "正确案例要求整句 BIO 标签完全一致；严格实体得分要求实体起点、终点和类别都一致。", "",
        "此报告中的错误只表示与助手编写标签存在差异，仍需用户逐条校对标签及判断。", "",
    ]
    for title, examples in groups:
        lines += [f"## {title}", "", f"共 {len(examples)} 条，展示前 {min(limit, len(examples))} 条。", ""]
        for record in examples[:limit]:
            lines += [
                f"### {record['id']}", "", record["text"], "",
                "- 参考实体：" + _pretty_entities(record["gold_entities"]),
                "- 预测实体：" + _pretty_entities(record["predicted_entities"]),
            ]
            if not record["tag_exact_match"]:
                lines += [
                    "- 多提取：" + _pretty_entities(record["false_positive_entities"]),
                    "- 漏提取：" + _pretty_entities(record["false_negative_entities"]),
                ]
                if record["entity_exact_match"]:
                    lines.append("- 实体集合相同，但 BIO 字符标签不同；请检查非法 I 标签等情况。")
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, help="ONE local already-selected BertCharNER checkpoint")
    parser.add_argument("--tokenizer", type=Path, help="Local tokenizer directory; defaults to --model")
    parser.add_argument("--input", type=Path, default=ROOT / "data/evaluation/challenge_v1.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/challenge_v1")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--examples-per-group", type=int, default=10)
    parser.add_argument("--validate-only", action="store_true", help="Validate schema/offsets without importing ML dependencies")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_length < 3 or args.examples_per_group < 1:
        parser.error("batch-size/examples-per-group must be positive; max-length must be at least 3")
    rows = read_challenge(args.input)
    if args.validate_only:
        print(json.dumps({"rows": len(rows), "entities": sum(len(r['entities']) for r in rows),
                          "label_quality": QUALITY, "validation": "passed"}, ensure_ascii=False))
        return
    if args.model is None:
        parser.error("--model is required unless --validate-only is used")
    if not (args.model / "model.pt").is_file() or not (args.model / "ner_config.json").is_file():
        parser.error("--model must contain model.pt and ner_config.json")
    names = ("predictions.jsonl", "metrics.json", "cases.md")
    if any((args.output / name).exists() for name in names):
        parser.error("Output already contains evaluation artifacts; preserve the prior run and use a new output directory")

    # Gold labels are never passed to the model or collate function.
    import torch
    from transformers import AutoTokenizer
    from yaomingbai.ner import BertCharNER, collate_character_batch, encode_characters

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was explicitly requested but is unavailable")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    device = "cpu" if device == "auto" else device
    tokenizer_path = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), use_fast=True, local_files_only=True)
    model = BertCharNER.from_pretrained(args.model, map_location="cpu").to(device).eval()
    expected_labels = {"O"} | {f"{prefix}-{label}" for prefix in ("B", "I") for label in TYPES}
    if set(model.labels) != expected_labels:
        raise ValueError("Checkpoint label vocabulary must match the seven-class challenge task exactly")
    encodings = [encode_characters(row["text"], tokenizer, max_length=args.max_length) for row in rows]
    truncated = [row["id"] for row, encoding in zip(rows, encodings) if encoding["truncated"]]
    if truncated:
        raise ValueError(f"Evaluation refuses truncated examples: {truncated}. Increase --max-length within encoder capacity.")
    if args.max_length > model.encoder.config.max_position_embeddings:
        raise ValueError("--max-length exceeds checkpoint encoder position capacity")

    predicted_sequences = []
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = collate_character_batch(encodings[start:start + args.batch_size], tokenizer.pad_token_id)
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            predictions = model(**batch, return_predictions=True).predictions
            if predictions is None:
                raise RuntimeError("Model returned no predictions")
            predicted_sequences.extend([[model.id2label[index] for index in sequence] for sequence in predictions])
    if len(predicted_sequences) != len(rows):
        raise RuntimeError("Model returned the wrong number of sequences")
    records = [_comparison(row, tags) for row, tags in zip(rows, predicted_sequences)]
    metrics = entity_metrics([row["tags"] for row in rows], predicted_sequences, entity_types=TYPES)
    negatives = [r for r in records if not r["gold_entities"]]
    metrics.update({
        "label_quality": QUALITY,
        "source_dataset": SOURCE,
        "evaluation_kind": "independent_assistant_authored_synthetic_diagnostic",
        "limitation": LIMITATION,
        "checkpoint_selection": "Exactly one previously selected checkpoint supplied by caller; no selection performed here",
        "model_path": str(args.model.resolve()),
        "model_sha256": _sha256(args.model / "model.pt"),
        "ner_config_sha256": _sha256(args.model / "ner_config.json"),
        "decoder": model.decoder_type,
        "tokenizer_path": str(tokenizer_path.resolve()),
        "input_path": str(args.input.resolve()),
        "input_sha256": _sha256(args.input),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "truncated_examples": 0,
        "entity_exact_match_count": sum(r["entity_exact_match"] for r in records),
        "tag_exact_match_count": sum(r["tag_exact_match"] for r in records),
        "all_negative_examples": len(negatives),
        "all_negative_examples_with_false_positive": sum(bool(r["predicted_entities"]) for r in negatives),
        "reference_entity_distribution": dict(Counter(e["label"] for row in rows for e in row["entities"])),
    })
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "predictions.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8"
    )
    (args.output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    write_case_report(args.output / "cases.md", records, metrics, args.examples_per_group)
    print(json.dumps({"output": str(args.output.resolve()), "sentence_count": len(rows),
                      "strict_entity_f1": metrics["f1"], "macro_f1": metrics["macro_f1"],
                      "label_quality": QUALITY, "limitation": LIMITATION}, ensure_ascii=False))


if __name__ == "__main__":
    main()
