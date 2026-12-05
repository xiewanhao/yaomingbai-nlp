"""Independent LOCAL, CPU-only final checkpoint acceptance.

Run AFTER training has completed::

    python scripts/verify_checkpoint.py \
        --model models/yaomingbai-ner-v1/best \
        --base-model models/base/bert-base-chinese \
        --report-dir reports/v1

Compares every saved encoder parameter with its original safetensors value,
then exercises the public predictor on fictional short and long texts. There
are no network requests, training steps, hyperparameter changes or CUDA use.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import torch
from safetensors import safe_open

# Also works when invoked from a source checkout without pip install -e .
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from yaomingbai.metrics import bio_to_entities
from yaomingbai.predict import NERPredictor


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def normalized_base_name(name: str) -> str:
    """Match BertModel.from_pretrained's bert-prefix/legacy-LayerNorm mapping."""
    if name.startswith("bert."):
        name = name[len("bert."):]
    if name.endswith(".gamma"):
        name = name[:-len(".gamma")] + ".weight"
    elif name.endswith(".beta"):
        name = name[:-len(".beta")] + ".bias"
    return name


def compare_encoder_weights(checkpoint_file: Path, base_file: Path) -> dict:
    """CPU chunked float64 norms; compare ALL saved encoder parameter tensors."""
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    encoder_state = {name[len("encoder."):]: tensor for name, tensor in checkpoint.items() if name.startswith("encoder.")}
    if not encoder_state:
        raise AssertionError("No encoder parameters found in saved checkpoint")
    tensor_reports = []
    all_diff_squared = all_base_squared = 0.0
    total_elements = changed_elements = changed_tensors = 0
    with safe_open(str(base_file), framework="pt", device="cpu") as original:
        base_names = {}
        for original_name in original.keys():
            normalized = normalized_base_name(original_name)
            if normalized in base_names:
                raise AssertionError(f"Ambiguous original parameter after normalization: {normalized}")
            base_names[normalized] = original_name
        unmatched = sorted(set(encoder_state) - set(base_names))
        if unmatched:
            raise AssertionError(f"Saved encoder parameters have no original match: {unmatched}")
        for name, trained in sorted(encoder_state.items()):
            base_name = base_names[name]
            initial = original.get_tensor(base_name)
            if trained.shape != initial.shape:
                raise AssertionError(f"Shape mismatch for {name}: trained={tuple(trained.shape)}, base={tuple(initial.shape)}")
            if not trained.is_floating_point() or not initial.is_floating_point():
                raise AssertionError(f"Unexpected non-floating encoder parameter: {name}")
            trained_flat, initial_flat = trained.reshape(-1), initial.reshape(-1)
            difference_squared = base_squared = 0.0
            changed = 0
            for start in range(0, trained.numel(), 1_000_000):
                trained_chunk = trained_flat[start:start + 1_000_000].to(torch.float64)
                initial_chunk = initial_flat[start:start + 1_000_000].to(torch.float64)
                if not torch.isfinite(trained_chunk).all() or not torch.isfinite(initial_chunk).all():
                    raise AssertionError(f"Non-finite parameter value in {name}")
                difference = trained_chunk - initial_chunk
                changed += torch.count_nonzero(difference).item()
                difference_squared += difference.square().sum().item()
                base_squared += initial_chunk.square().sum().item()
            delta_l2 = math.sqrt(difference_squared)
            base_l2 = math.sqrt(base_squared)
            relative_l2 = delta_l2 / base_l2 if base_l2 else None
            tensor_reports.append({
                "checkpoint_parameter": "encoder." + name,
                "base_parameter": base_name,
                "shape": list(trained.shape),
                "dtype": str(trained.dtype),
                "numel": trained.numel(),
                "changed_elements": changed,
                "changed": changed > 0,
                "delta_l2": delta_l2,
                "base_l2": base_l2,
                "relative_delta_l2": relative_l2,
                "zero_base_norm": base_l2 == 0.0,
            })
            total_elements += trained.numel()
            changed_elements += changed
            changed_tensors += changed > 0
            all_diff_squared += difference_squared
            all_base_squared += base_squared
        base_encoder_names = {
            name for name in base_names if name.startswith("embeddings.") or name.startswith("encoder.")
        }
        unused_base_encoder = sorted(base_encoder_names - set(encoder_state))
        if unused_base_encoder:
            raise AssertionError(f"Original encoder parameters are absent from saved model: {unused_base_encoder}")
        ignored_non_encoder = sorted(base_names[name] for name in set(base_names) - set(encoder_state))
    if changed_tensors == 0 or all_diff_squared <= 0:
        raise AssertionError("Encoder weights are identical to base; actual encoder fine-tuning is unproven")
    comparison = {
        "all_saved_encoder_parameters_matched": True,
        "all_original_encoder_parameters_present": True,
        "encoder_parameter_tensors_checked": len(encoder_state),
        "encoder_parameter_tensors_changed": changed_tensors,
        "all_encoder_parameter_tensors_changed": changed_tensors == len(encoder_state),
        "encoder_parameter_elements_checked": total_elements,
        "encoder_parameter_elements_changed": changed_elements,
        "global_delta_l2": math.sqrt(all_diff_squared),
        "global_base_l2": math.sqrt(all_base_squared),
        "global_relative_delta_l2": math.sqrt(all_diff_squared / all_base_squared) if all_base_squared else None,
        "ignored_base_non_encoder_parameters": ignored_non_encoder,
        "normalization": "Drop optional bert. prefix; legacy LayerNorm .gamma/.beta map to .weight/.bias, as in HF BERT loading",
        "per_tensor": tensor_reports,
    }
    # Avoid retaining two complete BERT copies during subsequent inference.
    del checkpoint, encoder_state
    gc.collect()
    return comparison


def assert_legal_bio(tags: list[str]) -> None:
    previous = "O"
    for position, tag in enumerate(tags):
        if tag == "O":
            previous = tag
            continue
        if not isinstance(tag, str) or tag[:2] not in {"B-", "I-"} or not tag[2:]:
            raise AssertionError(f"Malformed BIO tag at character {position}: {tag!r}")
        if tag.startswith("I-") and previous not in {"B-" + tag[2:], tag}:
            raise AssertionError(f"Illegal I continuation at character {position}: {previous!r} -> {tag!r}")
        previous = tag


def verify_prediction(predictor: NERPredictor, text: str, identifier: str) -> dict:
    observed_windows = []

    def observe_forward(module, positional, keywords, output):
        if output.predictions is None:
            raise AssertionError("Predictor did not request decoded BIO paths")
        char_mask = keywords["char_mask"]
        if not torch.isfinite(output.emissions[char_mask]).all():
            raise AssertionError("Inference generated non-finite active emissions")
        expected_lengths = char_mask.long().sum(1).tolist()
        for path, expected_length in zip(output.predictions, expected_lengths):
            if len(path) != expected_length:
                raise AssertionError("Decoded sequence length does not match active character mask")
            tags = [module.id2label[index] for index in path]
            assert_legal_bio(tags)
            observed_windows.append({"character_count": len(tags), "bio_legal": True})

    # Observe the REAL public inference call without altering the model or
    # synthesizing legal tags in place of checking its raw decoded paths.
    hook = predictor.model.register_forward_hook(observe_forward, with_kwargs=True)
    try:
        result = predictor.predict(text)
    finally:
        hook.remove()
    if result["text"] != text:
        raise AssertionError("Inference changed original text")
    if len(observed_windows) != result["windows_used"]:
        raise AssertionError("Observed raw BIO paths do not cover every inference window")
    merged_tags = ["O"] * len(text)
    previous_end = 0
    expected_entities = []
    for entity in result["entities"]:
        start, end, label = entity["start"], entity["end"], entity["label"]
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(text):
            raise AssertionError(f"Entity lies outside original text: {entity}")
        if start < previous_end:
            raise AssertionError(f"Merged entities overlap or are not sorted: {entity}")
        if entity["text"] != text[start:end]:
            raise AssertionError(f"Entity text does not match original character offsets: {entity}")
        if "B-" + label not in predictor.model.label2id or "I-" + label not in predictor.model.label2id:
            raise AssertionError(f"Predicted unknown entity type: {label}")
        merged_tags[start] = "B-" + label
        merged_tags[start + 1:end] = ["I-" + label] * (end - start - 1)
        expected_entities.append((start, end, label))
        previous_end = end
    assert_legal_bio(merged_tags)
    if bio_to_entities(merged_tags) != expected_entities:
        raise AssertionError("Merged entity offsets are inconsistent with their full-text BIO representation")
    return {
        "id": identifier,
        "fictional_demo": True,
        **result,
        "verification": {
            "raw_window_bio_legal": True,
            "decoded_lengths_match_character_masks": True,
            "finite_active_emissions": True,
            "entity_offsets_and_text_exact": True,
            "merged_entities_nonoverlapping": True,
            "merged_bio_legal": True,
            "raw_windows_checked": len(observed_windows),
            "raw_window_character_counts": [window["character_count"] for window in observed_windows],
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True, help="Local base directory or a single model.safetensors file")
    parser.add_argument("--report-dir", type=Path, default=Path("reports/v1"))
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    started = time.perf_counter()
    checkpoint_file = args.model / "model.pt"
    base_file = args.base_model / "model.safetensors" if args.base_model.is_dir() else args.base_model
    if not checkpoint_file.is_file() or not base_file.is_file():
        raise FileNotFoundError("Both final model.pt and original model.safetensors must exist locally")
    initial_checkpoint_sha = sha256(checkpoint_file)
    comparison = compare_encoder_weights(checkpoint_file, base_file)
    predictor = NERPredictor(args.model, device="cpu", max_length=256, overlap=48, batch_size=4)
    fictional_text = "【虚构说明书示例，仅用于模型演示】成人口服，一次2片，一日3次；儿童应在医生指导下使用。连续使用3天，若症状未缓解应咨询医生。"
    long_text = (
        "【虚构长文本，仅用于检验窗口拼接与字符偏移】\n"
        + "成人口服，一次2片，一日3次；儿童应在医生指导下使用。对本品过敏者禁用。\n" * 18
        + " 末尾标记A💊：连续使用3天，若症状未缓解应咨询医生。"
    )
    predictions = [
        verify_prediction(predictor, fictional_text, "fictional-short"),
        verify_prediction(predictor, long_text, "fictional-long"),
    ]
    if predictions[0]["windows_used"] != 1 or predictions[1]["windows_used"] <= 1:
        raise AssertionError("Both single-window and multi-window inference must actually be exercised")
    if sha256(checkpoint_file) != initial_checkpoint_sha:
        raise AssertionError("Checkpoint changed during verification; run only after training/checkpoint replacement has finished")
    artifacts = {
        "model.pt": {"path": str(checkpoint_file.resolve()), "sha256": initial_checkpoint_sha, "bytes": checkpoint_file.stat().st_size},
        "base_model.safetensors": {"path": str(base_file.resolve()), "sha256": sha256(base_file), "bytes": base_file.stat().st_size},
    }
    for name in ("ner_config.json", "labels.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt"):
        path = args.model / name
        if path.is_file():
            artifacts[name] = {"path": str(path.resolve()), "sha256": sha256(path), "bytes": path.stat().st_size}
    report = {
        "status": "passed",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "seconds": time.perf_counter() - started,
        "artifacts": artifacts,
        "encoder_weight_comparison": comparison,
        "inference_checks": [
            {"id": result["id"], "characters": len(result["text"]), "entities": len(result["entities"]),
             "windows_used": result["windows_used"], **result["verification"]}
            for result in predictions
        ],
        "scope_note": "Verifies actual encoder weight updates and inference mechanics; fictional demos are not gold labels and do not establish clinical correctness or extraction accuracy.",
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    with (args.report_dir / "demo_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for result in predictions:
            handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    (args.report_dir / "checkpoint_verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        "status": "passed", "encoder_tensors_checked": comparison["encoder_parameter_tensors_checked"],
        "encoder_tensors_changed": comparison["encoder_parameter_tensors_changed"],
        "global_delta_l2": comparison["global_delta_l2"], "global_relative_delta_l2": comparison["global_relative_delta_l2"],
        "reports": str(args.report_dir.resolve()),
    }, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
