"""Train and evaluate character-aligned drug-leaflet NER locally.

Example (all model/data paths are local)::

    python -m yaomingbai.train --data-dir data/processed/v1 \
        --base-model models/base/bert-base-chinese \
        --output-dir models/yaomingbai-ner-v1 --epochs 5

The test set is evaluated ONCE after selecting the checkpoint on validation F1.
Silver/weak supervision is recorded explicitly; test metrics do not establish
clinical accuracy or human annotation quality.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from functools import partial
import hashlib
import json
import math
import platform
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
import transformers
from transformers import AutoTokenizer

from .metrics import bio_to_entities, entity_metrics
from .ner import BertCharNER, collate_character_batch, encode_characters


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_records(path: Path, limit: int | None) -> list[dict]:
    records = []
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record.get("text"), str) or not record["text"]:
                raise ValueError(f"{path}:{line_number}: text must be a nonempty string")
            if len(record["tags"]) != len(record["text"]):
                raise ValueError(f"{path}:{line_number}: tags do not match original character count")
            records.append(record)
            if limit is not None and len(records) >= limit:
                break
    if not records:
        raise ValueError(f"No usable records in {path}")
    return records


def _check_split_leakage(records: dict[str, list[dict]]) -> dict:
    groups, texts = {}, {}
    for split, values in records.items():
        groups[split] = {str(row["group_id"]) for row in values if row.get("group_id") is not None}
        texts[split] = {row["text"] for row in values}
    names = list(records)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            common_groups = groups[left] & groups[right]
            common_texts = texts[left] & texts[right]
            if common_groups or common_texts:
                raise ValueError(
                    f"Dataset leakage between {left} and {right}: "
                    f"{len(common_groups)} shared group_id(s), {len(common_texts)} identical text(s). "
                    "Split at source-drug/document groups and deduplicate BEFORE training."
                )
    return {"cross_split_shared_group_ids": 0, "cross_split_identical_texts": 0}


class CharacterDataset(Dataset):
    """Pre-encode once, rejecting truncation and illegal BIO supervision."""

    def __init__(self, records: list[dict], tokenizer, label2id: dict[str, int], max_length: int):
        self.records = records
        self.encodings = []
        for index, record in enumerate(records):
            previous = "O"
            for tag in record["tags"]:
                if tag not in label2id:
                    raise ValueError(f"Unknown tag {tag!r} in sample {record.get('id', index)}")
                if tag.startswith("I-") and previous not in {"B-" + tag[2:], tag}:
                    raise ValueError(f"Illegal BIO supervision in sample {record.get('id', index)}")
                previous = tag
            before=record.get("context_before","")
            after=record.get("context_after","")
            if not isinstance(before,str) or not isinstance(after,str):
                raise ValueError("OCR context must contain text")
            encoding = encode_characters(before+record["text"]+after, tokenizer, max_length=max_length)
            if encoding["truncated"]:
                raise ValueError(
                    f"Sample {record.get('id', index)} has {len(record['text'])} characters but only "
                    f"{encoding['char_count']} fit into max_length={max_length}. Split data at safe entity "
                    "boundaries or increase max_length; training never silently truncates annotations."
                )
            encoding["labels"] = [label2id[tag] for tag in record["tags"]]
            if before or after:
                # BERT reads its surrounding document. The CRF receives only the
                # contiguous, reviewed region and never treats unreviewed context as O.
                a,b=len(before),len(before)+len(record["text"])
                encoding["char_positions"]=encoding["char_positions"][a:b]
                encoding["char_mask"]=encoding["char_mask"][a:b]
                encoding["char_count"]=b-a
            self.encodings.append(encoding)

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, index):
        return self.encodings[index]


def _autocast(device: torch.device, dtype):
    return torch.autocast(device_type="cuda", dtype=dtype) if device.type == "cuda" else nullcontext()


@torch.no_grad()
def evaluate(model, loader, records, device, amp_dtype, entity_types, *, return_predictions=False):
    """Strict entity-level evaluation. Loader MUST be sequential, not shuffled."""
    model.eval()
    predicted_tags, gold_tags, prediction_records = [], [], []
    loss_sum = sample_count = 0
    for batch in loader:
        batch = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
        with _autocast(device, amp_dtype):
            output = model(**batch, return_predictions=True)
        if output.loss is None or not torch.isfinite(output.loss):
            raise FloatingPointError("Non-finite evaluation loss")
        loss_sum += output.loss.item() * batch["input_ids"].shape[0]
        for ids in output.predictions:
            record = records[sample_count]
            tags = [model.id2label[index] for index in ids]
            predicted_tags.append(tags)
            gold_tags.append(record["tags"])
            if return_predictions:
                entities = [
                    {"start": start, "end": end, "label": label, "text": record["text"][start:end]}
                    for start, end, label in bio_to_entities(tags)
                ]
                prediction_records.append({
                    "id": record.get("id", sample_count),
                    "text": record["text"],
                    "group_id": record.get("group_id"),
                    "source_dataset": record.get("source_dataset"),
                    "label_quality": record.get("label_quality", "unspecified"),
                    "gold_tags": record["tags"],
                    "predicted_tags": tags,
                    "gold_entities_from_bio": [
                        {"start": start, "end": end, "label": label, "text": record["text"][start:end]}
                        for start, end, label in bio_to_entities(record["tags"])
                    ],
                    "predicted_entities": entities,
                })
            sample_count += 1
    metrics = entity_metrics(gold_tags, predicted_tags, entity_types=entity_types)
    metrics["loss"] = loss_sum / sample_count
    return metrics, prediction_records


def _build_optimizer(model, args):
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lr = args.crf_lr if name.startswith("crf.") else args.head_lr if name.startswith("classifier.") else args.lr
        decay = 0.0 if name.endswith("bias") or "LayerNorm.weight" in name or name.startswith("crf.") else args.weight_decay
        groups.setdefault((lr, decay), []).append(parameter)
    return AdamW([{"params": parameters, "lr": lr, "weight_decay": decay} for (lr, decay), parameters in groups.items()], eps=1e-8)


def _scheduler(optimizer, warmup_steps, total_steps):
    def scale(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    return LambdaLR(optimizer, scale)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--decoder", choices=["crf", "softmax"], default="crf")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--crf-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-validation-samples", type=int)
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument("--resume-model", type=Path)
    parser.add_argument("--resume-training-state", type=Path, help="Exact continuation only; requires identical data/step plan and --resume-model")
    parser.add_argument("--save-training-state", choices=["none", "best", "last", "both"], default="best")
    parser.add_argument("--validation-only", action="store_true", help="Train/select on train and validation only; never read or evaluate test")
    parser.add_argument("--save-last", action="store_true", help="Also save full last-epoch model (additional disk space)")
    args = parser.parse_args(argv)
    if not args.resume_model and not args.base_model:
        parser.error("Specify --base-model for a new model or --resume-model for continued fine-tuning")
    if args.resume_training_state and not args.resume_model:
        parser.error("--resume-training-state requires --resume-model")
    for name in ("epochs", "batch_size", "eval_batch_size", "max_length", "patience", "log_every", "cpu_threads"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("max_train_samples", "max_validation_samples", "max_test_samples"):
        if getattr(args, name) is not None and getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 0 <= args.warmup_ratio < 1:
        parser.error("--warmup-ratio must be in [0, 1)")
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be in [0, 1)")
    if args.grad_clip <= 0 or min(args.lr, args.head_lr, args.crf_lr) <= 0:
        parser.error("Learning rates and --grad-clip must be positive")
    if args.weight_decay < 0 or args.min_delta < 0 or args.num_workers < 0:
        parser.error("--weight-decay, --min-delta and --num-workers must be nonnegative")
    if args.resume_training_state and args.resume_model.resolve() != args.resume_training_state.parent.resolve():
        parser.error("--resume-model and --resume-training-state must refer to the SAME checkpoint directory")
    if args.save_training_state in {"last", "both"}:
        args.save_last = True
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Check the CUDA PyTorch installation or use --device cpu explicitly for a small smoke run.")
    device = torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("high")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    try:
        import numpy as np
        np.random.seed(args.seed)
    except ImportError:
        pass
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_dir, last_dir = args.output_dir / "best", args.output_dir / "last"
    if (best_dir / "model.pt").exists() and not args.resume_training_state:
        raise FileExistsError(f"{best_dir} already contains a checkpoint. Use a fresh --output-dir for a new experiment or --resume-training-state for exact continuation.")
    log_handle = (args.output_dir / "train_log.jsonl").open("a", encoding="utf-8", buffering=1)

    def log(event, **values):
        record = {"event": event, "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **values}
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        print(line, flush=True)
        log_handle.write(line + "\n")

    labels_document = json.loads((args.data_dir / "labels.json").read_text(encoding="utf-8-sig"))
    labels, entity_types = labels_document["labels"], labels_document["entity_types"]
    label2id = {label: index for index, label in enumerate(labels)}
    tokenizer_path = args.resume_model or args.base_model
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), use_fast=True, local_files_only=True)
    if args.resume_model:
        model = BertCharNER.from_pretrained(args.resume_model)
        if model.labels != labels:
            raise ValueError("Resume model labels differ from dataset labels; explicit head migration is required")
        if model.decoder_type != args.decoder:
            raise ValueError("--decoder does not match the resume checkpoint decoder")
        if not args.resume_training_state:
            model.dropout.p = args.dropout
            model.dropout_probability = args.dropout
    else:
        model = BertCharNER.from_encoder_pretrained(args.base_model, labels, decoder=args.decoder, dropout=args.dropout, local_files_only=True)
    if args.max_length > model.encoder.config.max_position_embeddings:
        raise ValueError("max_length exceeds the BERT position embedding capacity")
    splits = ("train", "validation") if args.validation_only else ("train", "validation", "test")
    file_paths = {split: args.data_dir / (split + ".jsonl") for split in splits}
    data_hashes = {split: _sha256(path) for split, path in file_paths.items()}
    data_hashes["labels"] = _sha256(args.data_dir / "labels.json")
    limits = {"train": args.max_train_samples, "validation": args.max_validation_samples, "test": args.max_test_samples}
    records = {split: _read_records(file_paths[split], limits[split]) for split in splits}
    leakage_check = _check_split_leakage(records)
    log("encoding_start", sample_counts={name: len(values) for name, values in records.items()})
    datasets = {name: CharacterDataset(values, tokenizer, label2id, args.max_length) for name, values in records.items()}
    generator = torch.Generator().manual_seed(args.seed)
    collator = partial(collate_character_batch, pad_token_id=tokenizer.pad_token_id)
    loader_options = dict(collate_fn=collator, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True, generator=generator, **loader_options)
    validation_loader = DataLoader(datasets["validation"], batch_size=args.eval_batch_size, shuffle=False, **loader_options)
    test_loader = None if args.validation_only else DataLoader(datasets["test"], batch_size=args.eval_batch_size, shuffle=False, **loader_options)
    model.to(device)
    optimizer = _build_optimizer(model, args)
    total_steps = len(train_loader) * args.epochs
    training_plan = {
        name: getattr(args, name) for name in (
            "epochs", "batch_size", "max_length", "lr", "head_lr", "crf_lr", "weight_decay", "warmup_ratio",
            "dropout", "seed", "decoder", "grad_clip", "patience", "min_delta", "num_workers",
            "eval_batch_size", "max_train_samples", "max_validation_samples", "max_test_samples",
        )
    }
    scheduler = _scheduler(optimizer, math.floor(total_steps * args.warmup_ratio), total_steps)
    training_plan["validation_only"] = args.validation_only
    training_plan["device_type"] = device.type
    training_plan["amp_dtype"] = str(amp_dtype) if device.type == "cuda" else "float32"
    history, global_step, start_epoch, optimizer_updates = [], 0, 0, 0
    best_f1, best_epoch, no_improvement = -1.0, 0, 0
    if args.resume_training_state:
        state = torch.load(args.resume_training_state, map_location="cpu", weights_only=True)
        saved_plan = dict(state.get("training_plan") or {})
        saved_plan.setdefault("validation_only", False)
        if state["dataset_sha256"] != data_hashes or state["total_steps"] != total_steps or saved_plan != training_plan:
            raise ValueError("Exact training continuation requires identical dataset hashes and total steps; omit --resume-training-state for a fresh fine-tuning schedule")
        if state.get("checkpoint_model_sha256") != _sha256(args.resume_model / "model.pt"):
            raise ValueError("Model weights do not match the saved optimizer state; the checkpoint may have been interrupted during replacement")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, global_step, start_epoch = state["history"], state["global_step"], state["next_epoch"]
        optimizer_updates = state["optimizer_updates"]
        best_f1, best_epoch, no_improvement = state["best_f1"], state["best_epoch"], state["no_improvement"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        generator.set_state(state["loader_generator_rng"])
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if not (best_dir / "model.pt").exists():
            raise ValueError("Exact continuation must use the original output-dir containing its best checkpoint")
    run_config = {
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "hardware": {
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_memory_bytes": torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None,
            "amp_dtype": str(amp_dtype) if device.type == "cuda" else "float32",
            "platform": platform.platform(),
            "python": sys.version,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "dataset_sha256": data_hashes,
        "leakage_check": leakage_check,
        "sample_counts": {name: len(values) for name, values in records.items()},
        "source_counts": {name: dict(Counter(row.get("source_dataset", "unspecified") for row in values)) for name, values in records.items()},
        "label_quality_counts": {name: dict(Counter(row.get("label_quality", "unspecified") for row in values)) for name, values in records.items()},
        "labels": labels_document,
        "supervision_note": "银标/弱监督数据的指标仅衡量对现有标注的拟合，不能等同于人工金标或临床事实正确率。",
        "selection_rule": "Best validation strict micro entity F1; test evaluated once after selection",
        "training_steps_planned": total_steps,
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "reproducibility_note": "Fixed Python/NumPy/Torch/data-loader seeds; GPU numerical kernels may remain nondeterministic.",
    }
    _write_json(args.output_dir / ("resume_run_config.json" if args.resume_training_state else "run_config.json"), run_config)
    log("training_start", device=str(device), amp=run_config["hardware"]["amp_dtype"], total_steps=total_steps, start_epoch=start_epoch)

    def save_checkpoint(directory, next_epoch, save_state):
        model.save_pretrained(directory)
        tokenizer.save_pretrained(directory)
        _write_json(directory / "labels.json", labels_document)
        if save_state:
            training_state = {
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "next_epoch": next_epoch, "global_step": global_step, "best_f1": best_f1, "best_epoch": best_epoch,
                "no_improvement": no_improvement, "history": history, "dataset_sha256": data_hashes, "total_steps": total_steps,
                "training_plan": training_plan,
                "checkpoint_model_sha256": _sha256(directory / "model.pt"), "optimizer_updates": optimizer_updates,
                "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "loader_generator_rng": generator.get_state(),
            }
            state_temp = directory / "training_state.pt.tmp"
            torch.save(training_state, state_temp)
            state_temp.replace(directory / "training_state.pt")

    training_start = time.perf_counter()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_start = interval_start = time.perf_counter()
        epoch_loss_sum = interval_loss_sum = 0.0
        epoch_examples = interval_examples = interval_steps = 0
        for batch in train_loader:
            batch = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, amp_dtype):
                output = model(**batch, return_predictions=False)
            if output.loss is None or not torch.isfinite(output.loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}, step {global_step + 1}")
            global_step += 1
            size = batch["input_ids"].shape[0]
            scalar_loss = output.loss.item()
            epoch_loss_sum += scalar_loss * size
            interval_loss_sum += scalar_loss * size
            epoch_examples += size
            interval_examples += size
            interval_steps += 1
            scaler.scale(output.loss).backward()
            scaler.unscale_(optimizer)
            gradient_norm = clip_grad_norm_(model.parameters(), args.grad_clip)
            if not torch.isfinite(gradient_norm):
                if scaler.is_enabled():
                    # FP16 overflow is a normal GradScaler adaptation event.
                    # Skip explicitly: even a finite-element norm overflow
                    # must not accidentally step after clipping to zero.
                    previous_scale = scaler.get_scale()
                    scaler.update(new_scale=previous_scale * 0.5)
                    log("amp_step_skipped", epoch=epoch + 1, global_step=global_step,
                        loss=scalar_loss, previous_scale=previous_scale, new_scale=scaler.get_scale())
                    continue
                raise FloatingPointError(f"Non-finite gradient norm at step {global_step}")
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer_updates += 1
            if global_step % args.log_every == 0:
                elapsed = time.perf_counter() - interval_start
                log("train_step", epoch=epoch + 1, global_step=global_step, loss=interval_loss_sum / interval_examples,
                    learning_rates=scheduler.get_last_lr(), steps_per_second=interval_steps / elapsed,
                    examples_per_second=interval_examples / elapsed, gradient_norm=gradient_norm.item())
                interval_start, interval_loss_sum, interval_examples, interval_steps = time.perf_counter(), 0.0, 0, 0
        validation, _ = evaluate(model, validation_loader, records["validation"], device, amp_dtype, entity_types)
        improved = validation["f1"] > best_f1 + args.min_delta
        if improved:
            best_f1, best_epoch, no_improvement = validation["f1"], epoch + 1, 0
        else:
            no_improvement += 1
        epoch_record = {
            "epoch": epoch + 1, "global_step": global_step, "train_loss": epoch_loss_sum / epoch_examples,
            "validation": validation, "seconds": time.perf_counter() - epoch_start, "best": improved,
        }
        history.append(epoch_record)
        _write_json(args.output_dir / "history.json", history)
        if improved:
            save_checkpoint(best_dir, epoch + 1, args.save_training_state in {"best", "both"})
        if args.save_last:
            save_checkpoint(last_dir, epoch + 1, args.save_training_state in {"last", "both"})
        log("epoch_end", **epoch_record, best_epoch=best_epoch)
        if no_improvement >= args.patience:
            log("early_stopping", epoch=epoch + 1, patience=args.patience, best_epoch=best_epoch)
            break
    training_seconds = time.perf_counter() - training_start
    if args.validation_only:
        selection = {
            "checkpoint": str(best_dir.resolve()), "best_epoch": best_epoch,
            "best_validation_f1": best_f1, "test_evaluation_count": 0,
            "test_file_read": False, "dataset_sha256": data_hashes,
            "epochs_completed": len(history), "global_steps_completed": global_step,
            "optimizer_updates_completed": optimizer_updates,
            "training_seconds_this_invocation": training_seconds,
            "sample_counts": run_config["sample_counts"],
        }
        _write_json(args.output_dir / "validation_selection.json", selection)
        log("validation_only_complete", **selection)
        log_handle.close()
        return
    # Discard the training model/optimizer before reloading the selected model.
    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    selected = BertCharNER.from_pretrained(best_dir, map_location=device)
    selected.eval()
    test_metrics, predictions = evaluate(selected, test_loader, records["test"], device, amp_dtype, entity_types, return_predictions=True)
    evaluation = {
        "checkpoint": str(best_dir.resolve()), "best_epoch": best_epoch, "best_validation_f1": best_f1,
        "test": test_metrics, "test_evaluation_count": 1, "dataset_sha256": data_hashes,
        "sample_counts": run_config["sample_counts"], "label_quality_counts": run_config["label_quality_counts"],
        "supervision_note": run_config["supervision_note"], "training_seconds_this_invocation": training_seconds,
        "epochs_completed": len(history), "global_steps_completed": global_step,
        "optimizer_updates_completed": optimizer_updates,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
    _write_json(args.output_dir / "evaluation.json", evaluation)
    with (args.output_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n")
    log("training_complete", **evaluation)
    log_handle.close()


if __name__ == "__main__":
    main()
