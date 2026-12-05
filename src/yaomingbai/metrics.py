"""Strict entity-level metrics using original-character, half-open offsets.

An entity is correct only if its start, end AND entity type match. Invalid
``I-X`` tags never create an entity in strict mode. This matters for softmax
baselines: an illegal continuation is not silently repaired into a success.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

Entity = tuple[int, int, str]


def bio_to_entities(tags: Sequence[str], *, strict: bool = True) -> list[Entity]:
    """Convert BIO tags into ``(start, end_exclusive, type)`` entities.

    ``strict=False`` repairs unmatched I tags by starting a new entity, which is
    useful for inspection but MUST NOT be used for the reported strict scores.
    """
    entities: list[Entity] = []
    start: int | None = None
    current_type: str | None = None

    def close(end: int) -> None:
        nonlocal start, current_type
        if start is not None and current_type is not None:
            entities.append((start, end, current_type))
        start, current_type = None, None

    for position, tag in enumerate(tags):
        if tag == "O":
            close(position)
            continue
        if not isinstance(tag, str) or "-" not in tag:
            raise ValueError(f"Not a BIO tag at position {position}: {tag!r}")
        prefix, entity_type = tag.split("-", 1)
        if prefix not in {"B", "I"} or not entity_type:
            raise ValueError(f"Not a BIO tag at position {position}: {tag!r}")
        if prefix == "B":
            close(position)
            start, current_type = position, entity_type
        elif current_type != entity_type:
            close(position)
            if not strict:
                start, current_type = position, entity_type
    close(len(tags))
    return entities


def _scores(tp: int, fp: int, fn: int) -> dict[str, int | float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": tp + fn,
        "predicted": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def entity_metrics(
    gold_sequences: Sequence[Sequence[str]],
    predicted_sequences: Sequence[Sequence[str]],
    *,
    entity_types: Iterable[str] | None = None,
) -> dict:
    """Return strict micro/per-type scores; no overlap or token approximation.

    ``entity_types`` fixes the macro-F1 denominator, so absent classes are still
    represented rather than disappearing from an evaluation report.
    """
    if len(gold_sequences) != len(predicted_sequences):
        raise ValueError("Gold and predicted sentence counts differ")
    true_positives: Counter[str] = Counter()
    false_positives: Counter[str] = Counter()
    false_negatives: Counter[str] = Counter()
    token_count = correct_tokens = exact_sentences = 0
    observed_types = set(entity_types or ())
    for index, (gold_tags, predicted_tags) in enumerate(zip(gold_sequences, predicted_sequences)):
        if len(gold_tags) != len(predicted_tags):
            raise ValueError(f"Character counts differ in sentence {index}")
        gold = set(bio_to_entities(gold_tags, strict=True))
        predicted = set(bio_to_entities(predicted_tags, strict=True))
        true_positives.update(entity[2] for entity in gold & predicted)
        false_positives.update(entity[2] for entity in predicted - gold)
        false_negatives.update(entity[2] for entity in gold - predicted)
        observed_types.update(entity[2] for entity in gold | predicted)
        token_count += len(gold_tags)
        correct_tokens += sum(a == b for a, b in zip(gold_tags, predicted_tags))
        exact_sentences += list(gold_tags) == list(predicted_tags)
    per_type = {
        name: _scores(true_positives[name], false_positives[name], false_negatives[name])
        for name in sorted(observed_types)
    }
    result = _scores(sum(true_positives.values()), sum(false_positives.values()), sum(false_negatives.values()))
    result.update(
        macro_f1=sum(values["f1"] for values in per_type.values()) / len(per_type) if per_type else 0.0,
        token_accuracy=correct_tokens / token_count if token_count else 0.0,
        sentence_exact_match=exact_sentences / len(gold_sequences) if gold_sequences else 0.0,
        sentence_count=len(gold_sequences),
        character_count=token_count,
        per_type=per_type,
    )
    return result
