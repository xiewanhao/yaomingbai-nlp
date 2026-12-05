"""Local NER inference with original-character entity offsets.

    python -m yaomingbai.predict --model models/yaomingbai-ner-v1/best \
        --text "口服，一次2片，一日3次。" --device cpu

This module extracts text spans; it does not generate dosage recommendations.
Long texts use overlapping windows. Conflict resolution is heuristic and does
not guarantee recovery of an entity longer than an encoder window.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import lru_cache
import json
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer

from .metrics import bio_to_entities
from .ner import BertCharNER, collate_character_batch, encode_characters


def _windows(text, tokenizer, max_length, overlap):
    """Preserve every character; never drop tail characters after tokenization."""
    if overlap < 0 or overlap >= max_length - 2:
        raise ValueError("overlap must be nonnegative and smaller than max_length - 2")
    windows = []
    start = 0
    while start < len(text):
        provisional_end = min(len(text), start + max_length - 2)
        # Prefer a natural boundary near the end; overlapping context is retained.
        if provisional_end < len(text):
            lower_bound = start + max((max_length - 2) // 2, overlap + 1)
            for position in range(provisional_end - 1, lower_bound - 1, -1):
                if text[position] in "。；;！？!?\n":
                    provisional_end = position + 1
                    break
        encoding = encode_characters(text[start:provisional_end], tokenizer, max_length=max_length)
        end = start + encoding["char_count"]
        windows.append((start, end, encoding))
        if end == len(text):
            break
        # Multi-subtoken characters can reduce the actual window width.
        actual_overlap = min(overlap, max(0, end - start - 1))
        next_start = end - actual_overlap
        if next_start <= start:
            raise RuntimeError("Windowing made no progress")
        start = next_start
    return windows


class NERPredictor:
    def __init__(self, model_path, device="cpu", max_length=256, overlap=48, batch_size=16,
                 normalize_traditional=False):
        self.convert_character = None
        if normalize_traditional:
            from opencc import OpenCC
            self.convert_character = lru_cache(maxsize=8192)(OpenCC('t2s').convert)
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA inference requested but CUDA is unavailable; use --device cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True, local_files_only=True)
        self.model = BertCharNER.from_pretrained(model_path, map_location=self.device)
        self.model.eval()
        if max_length > self.model.encoder.config.max_position_embeddings:
            raise ValueError("max_length exceeds the BERT position embedding capacity")
        if max_length < 4:
            raise ValueError("max_length must be at least four")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.max_length, self.overlap, self.batch_size = max_length, overlap, batch_size
        self.amp_dtype = torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16

    @torch.no_grad()
    def predict(self, text: str) -> dict:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text:
            return {"text": "", "entities": [], "windows_used": 0, "offset_convention": "python_unicode_character_half_open"}
        model_text = text
        if self.convert_character:
            chars = []
            for char in text:
                simplified = self.convert_character(char)
                chars.append(simplified if len(simplified) == 1 else char)
            model_text = ''.join(chars)
        windows = _windows(model_text, self.tokenizer, self.max_length, self.overlap)
        candidates = []
        for batch_start in range(0, len(windows), self.batch_size):
            selected = windows[batch_start:batch_start + self.batch_size]
            batch = collate_character_batch([encoding for _, _, encoding in selected], self.tokenizer.pad_token_id)
            batch = {key: value.to(self.device) for key, value in batch.items()}
            context = torch.autocast(device_type="cuda", dtype=self.amp_dtype) if self.device.type == "cuda" else nullcontext()
            with context:
                output = self.model(**batch, return_predictions=True)
            if not torch.isfinite(output.emissions[batch["char_mask"]]).all():
                raise FloatingPointError("Non-finite inference emissions")
            log_probabilities = output.emissions.float().log_softmax(-1).cpu()
            for row, ((window_start, window_end, _), path) in enumerate(zip(selected, output.predictions)):
                tags = [self.model.id2label[tag] for tag in path]
                for start, end, label in bio_to_entities(tags):
                    absolute_start, absolute_end = window_start + start, window_start + end
                    # At document endpoints, missing outside context is intrinsic.
                    left_context = start if window_start > 0 else self.max_length
                    right_context = len(path) - end if window_end < len(text) else self.max_length
                    mean_log_probability = sum(log_probabilities[row, pos, path[pos]].item() for pos in range(start, end)) / (end - start)
                    candidates.append({
                        "start": absolute_start, "end": absolute_end, "label": label,
                        "text": text[absolute_start:absolute_end],
                        "_context_margin": min(left_context, right_context),
                        "_score": mean_log_probability,
                        "_touches_internal_window_edge": (start == 0 and window_start > 0) or (end == len(path) and window_end < len(text)),
                    })
        # This dataset's BIO format permits one non-overlapping entity per span.
        # Prefer candidates supported by more context, then emission likelihood.
        ranked = sorted(candidates, key=lambda item: (item["_context_margin"], item["_score"], item["end"] - item["start"]), reverse=True)
        accepted = []
        for candidate in ranked:
            if any(candidate["start"] < other["end"] and other["start"] < candidate["end"] for other in accepted):
                continue
            accepted.append(candidate)
        boundary_entities = sum(candidate["_touches_internal_window_edge"] for candidate in accepted)
        entities = [
            {key: candidate[key] for key in ("start", "end", "label", "text")}
            for candidate in sorted(accepted, key=lambda item: (item["start"], item["end"]))
        ]
        return {
            "text": text,
            "entities": entities,
            "windows_used": len(windows),
            "window_overlap_characters": self.overlap,
            "offset_convention": "python_unicode_character_half_open",
            "decoder": self.model.decoder_type,
            "window_merge_note": "Overlapping windows; conflicting spans resolved by available context then uncalibrated emission score" if len(windows) > 1 else None,
            "entities_touching_internal_window_edge": boundary_entities,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="A local saved best/last NER checkpoint directory")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text")
    inputs.add_argument("--input-jsonl", type=Path, help="Each line is an object with text and optional id")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--normalize-traditional", action="store_true",
                        help="Encode a one-character-per-character simplified copy, while returning original spans")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.cpu_threads)
    predictor = NERPredictor(args.model, device=args.device, max_length=args.max_length, overlap=args.overlap,
                             batch_size=args.batch_size, normalize_traditional=args.normalize_traditional)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        handle = args.output.open("w", encoding="utf-8")
    else:
        handle = sys.stdout
    try:
        if args.text is not None:
            result = predictor.predict(args.text)
            handle.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        else:
            with args.input_jsonl.open(encoding="utf-8-sig") as source:
                for line_number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict) or "text" not in record:
                        raise ValueError(f"Line {line_number} must be an object containing text")
                    result = predictor.predict(record["text"])
                    if "id" in record:
                        result = {"id": record["id"], **result}
                    handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    finally:
        if args.output:
            handle.close()


if __name__ == "__main__":
    main()
