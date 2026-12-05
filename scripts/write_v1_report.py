"""Build the v1 model card only from a completed, verifiable local run.

Run from the project root:
    .venv/Scripts/python.exe scripts/write_v1_report.py

Missing evaluation/history/run configuration is an error, never a zero score.
No ML dependencies, training, model selection or data mutation occur here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TYPES = ("DOSE", "FREQ", "ROUTE", "DURATION", "POP", "COND", "MODAL")
CN = {"DOSE": "用量", "FREQ": "给药频次", "ROUTE": "给药途径", "DURATION": "用药疗程",
      "POP": "用药人群", "COND": "触发条件", "MODAL": "限制/不确定性表达"}
WARNING = "主测试集是规则银标，分数衡量对留出银标的恢复，不是人工金标准确率或临床事实正确率。"


def load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"必需结果文件不存在：{path}。必须完成真实训练及评估后再生成模型报告。")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_metrics(metrics: dict, name: str) -> dict:
    for key in ("precision", "recall", "f1", "macro_f1"):
        value = metrics[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name}.{key} 不是有效的实际指标")
    for entity_type in TYPES:
        values = metrics["per_type"][entity_type]
        for key in ("precision", "recall", "f1"):
            value = values[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name}.per_type.{entity_type}.{key} 无效")
        if not isinstance(values["support"], int) or values["support"] < 0:
            raise ValueError(f"{name}.per_type.{entity_type}.support 无效")
    return metrics


def link(path: Path, output: Path, title: str) -> str:
    relative = os.path.relpath(path.resolve(), output.resolve()).replace("\\", "/")
    return f"[{title}](<{relative}>)"


def ps_quote(value) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def percent(value) -> str:
    return f"{value * 100:.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-run-dir", type=Path, default=ROOT / "models/yaomingbai-ner-v1")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/v1")
    parser.add_argument("--challenge-metrics", type=Path, default=ROOT / "reports/challenge_v1/metrics.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/v1")
    args = parser.parse_args()
    run_dir, data_dir, output = args.model_run_dir.resolve(), args.data_dir.resolve(), args.output_dir.resolve()
    input_paths = {"evaluation": run_dir / "evaluation.json", "history": run_dir / "history.json",
                   "run_config": run_dir / "run_config.json", "manifest": data_dir / "manifest.json"}
    # Read every mandatory source before creating output files/directories.
    evaluation = load_json(input_paths["evaluation"])
    history = load_json(input_paths["history"])
    config = load_json(input_paths["run_config"])
    manifest = load_json(input_paths["manifest"])
    if not isinstance(history, list) or not history:
        raise ValueError("history.json 必须含有实际完成的训练轮次")
    if manifest["label_quality"] != "silver_regex_v1":
        raise ValueError("本报告脚本专用于 v1 规则银标语料；其他监督类型请显式修订报告模板")
    if set(config["labels"]["entity_types"]) != set(TYPES):
        raise ValueError("实际模型任务不是预期的七类实体识别")
    if config["sample_counts"] != evaluation["sample_counts"]:
        raise ValueError("run_config 与 evaluation 的实际样本数不一致")
    if evaluation["epochs_completed"] != len(history):
        raise ValueError("evaluation 的轮次与 history 不一致")
    best_rows = [row for row in history if row["epoch"] == evaluation["best_epoch"]]
    if len(best_rows) != 1:
        raise ValueError("最优轮必须能在 history 中唯一定位")
    best_validation = checked_metrics(best_rows[0]["validation"], "best_validation")
    if not math.isclose(evaluation["best_validation_f1"], best_validation["f1"], abs_tol=1e-10):
        raise ValueError("最优轮验证 F1 与 evaluation 不一致")
    test = checked_metrics(evaluation["test"], "test")
    if test["sentence_count"] != evaluation["sample_counts"]["test"]:
        raise ValueError("测试指标样本数与实际测试样本数不一致")
    for name in ("training_seconds_this_invocation", "global_steps_completed", "optimizer_updates_completed"):
        if evaluation[name] < 0:
            raise ValueError(f"evaluation.{name} 不能为负值")
    best = Path(evaluation["checkpoint"]).resolve()
    if best != (run_dir / "best").resolve():
        raise ValueError("evaluation 指向的 checkpoint 不是当前运行目录中的 best，拒绝混用结果")
    if not (best / "model.pt").is_file() or (best / "model.pt").stat().st_size == 0:
        raise FileNotFoundError(f"实际 best 模型权重不存在或为空：{best / 'model.pt'}")
    checkpoint_config = load_json(best / "ner_config.json")
    if set(checkpoint_config["id2label"]) != set(config["labels"]["labels"]):
        raise ValueError("best 检查点标签与训练配置不同")

    data_verification = {}
    for split in ("train", "validation", "test"):
        path = data_dir / manifest["files"][split]["file"]
        actual_hash = sha256(path)
        if not (actual_hash == manifest["files"][split]["sha256"] == config["dataset_sha256"][split] == evaluation["dataset_sha256"][split]):
            raise ValueError(f"{split} 当前数据/manifest/训练/评估的哈希不一致")
        with path.open(encoding="utf-8-sig") as stream:
            count = sum(bool(line.strip()) for line in stream)
        if count != manifest["splits"][split]["samples"]:
            raise ValueError(f"{split} 当前文件样本数与 manifest 不一致")
        used = evaluation["sample_counts"][split]
        if not 0 < used <= count:
            raise ValueError(f"{split} 实际使用样本数不合法")
        data_verification[split] = {"path": str(path), "sha256": actual_hash,
                                    "prepared_samples": count, "used_samples": used,
                                    "full_prepared_split_used": used == count}
    labels_hash = sha256(data_dir / "labels.json")
    if not (labels_hash == config["dataset_sha256"]["labels"] == evaluation["dataset_sha256"]["labels"]):
        raise ValueError("当前 labels.json 与训练/评估哈希不一致")
    model_hash = sha256(best / "model.pt")

    challenge_path = args.challenge_metrics.resolve()
    challenge = None
    if challenge_path.is_file():
        challenge = checked_metrics(load_json(challenge_path), "challenge")
        if challenge["label_quality"] != "assistant_authored_not_human_gold":
            raise ValueError("独立诊断结果缺少明确的非人工金标声明")
        if challenge["model_sha256"] != model_hash or Path(challenge["model_path"]).resolve() != best:
            raise ValueError("独立诊断结果来自其他模型，拒绝混入 v1 报告")
        challenge_input = Path(challenge["input_path"])
        if not challenge_input.is_file() or sha256(challenge_input) != challenge["input_sha256"]:
            raise ValueError("独立诊断输入已变化或缺失，拒绝引用旧分数")
        input_paths["challenge_metrics"] = challenge_path

    audit_path = ROOT / "reports/v1/data_audit_results.json"
    audit = load_json(audit_path) if audit_path.is_file() else None
    audit_matches = bool(audit) and all(
        audit.get("counts", {}).get(split, {}).get("file_sha256") == row["sha256"]
        for split, row in data_verification.items()
    )
    audit_summary = {"path": str(audit_path), "exists": audit is not None,
                     "matches_current_dataset_hashes": audit_matches,
                     "reported_status": audit.get("status") if audit else None,
                     "reported_errors": audit.get("errors") if audit else None}
    arguments, hardware = config["arguments"], config["hardware"]
    actual_epochs = [row["epoch"] for row in history]
    summary = {
        "model_name": "药明白：中文药品说明书七类实体识别 v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "character_aligned_7class_ner", "entity_types": list(TYPES),
        "supervision": manifest["label_quality"], "interpretation_limit": WARNING,
        "checkpoint": str(best), "checkpoint_sha256": model_hash,
        "architecture": checkpoint_config["architecture"], "decoder": checkpoint_config["decoder"],
        "data_source": manifest["source"], "data_source_sha256": manifest["source_sha256"],
        "source_statistics": manifest["source_statistics"], "prepared_splits": manifest["splits"],
        "actual_sample_counts": evaluation["sample_counts"], "data_verification": data_verification,
        "label_quality_counts": evaluation["label_quality_counts"],
        "hardware": hardware, "training_arguments": arguments,
        "trainable_parameters": config["trainable_parameters"],
        "epochs_completed": evaluation["epochs_completed"], "completed_epoch_numbers": actual_epochs,
        "best_epoch": evaluation["best_epoch"], "selection_rule": config["selection_rule"],
        "training_seconds_this_invocation": evaluation["training_seconds_this_invocation"],
        "sum_epoch_seconds": sum(row["seconds"] for row in history),
        "global_steps_completed": evaluation["global_steps_completed"],
        "optimizer_updates_completed": evaluation["optimizer_updates_completed"],
        "peak_cuda_memory_bytes": evaluation["peak_cuda_memory_bytes"],
        "best_validation": best_validation, "silver_test": test,
        "test_evaluation_count": evaluation["test_evaluation_count"],
        "independent_synthetic_challenge": challenge,
        "audit": audit_summary, "leakage_checks_reported_by_preparation": manifest["leakage_audit"],
        "leakage_checks_reported_by_training": config["leakage_check"],
        "input_evidence": {key: {"path": str(path.resolve()), "sha256": sha256(path)} for key, path in input_paths.items()},
    }
    py = ps_quote(str(ROOT / ".venv/Scripts/python.exe"))
    infer_cmd = f"& {py} -m yaomingbai.predict --model {ps_quote(best)} --text '口服，每次2片，每日2次。' --device cpu"
    resume_cmd = (
        f"& {py} -m yaomingbai.train --resume-model {ps_quote(best)} --data-dir {ps_quote(ROOT / 'data/processed/v2')} "
        f"--output-dir {ps_quote(ROOT / 'models/yaomingbai-ner-v2')} --decoder {checkpoint_config['decoder']} "
        f"--epochs 3 --lr 1e-5 --head-lr 3e-5 --crf-lr 1e-4 --device {hardware['device']}"
    )
    summary["commands"] = {"inference": infer_cmd, "continued_finetuning_example": resume_cmd}
    lines = [
        "# 药明白：第一版模型卡", "",
        f"已完成模型：`{checkpoint_config['architecture']}` + `{checkpoint_config['decoder'].upper()}`，七类中文说明书实体识别。", "",
        "**" + WARNING + "** 本模型只提取原文要素，不生成通俗改写，也不完成临床一致性判断。", "",
        "## 模型与数据", "",
        "| 标签 | 含义 |", "|---|---|",
    ]
    lines += [f"| {label} | {CN[label]} |" for label in TYPES]
    lines += ["", f"来源：`{manifest['source']}`；标注质量：`{manifest['label_quality']}`。", "",
              "| 划分 | 准备样本数 | 实际使用数 | 来源文档数 | 银标实体数 |", "|---|---:|---:|---:|---:|"]
    for split, chinese in (("train", "训练"), ("validation", "验证"), ("test", "测试")):
        counts = manifest["splits"][split]
        lines.append(f"| {chinese} | {counts['samples']:,} | {evaluation['sample_counts'][split]:,} | {counts['documents']:,} | {sum(counts['entities'].values()):,} |")
    lines += ["", "来源文档数及实体数描述准备后的完整划分；如实际使用数较小，不能将其视为全量训练。所有当前数据文件哈希已与准备清单、训练配置及评估记录交叉核对。", "",
              "数据证据：" + "、".join((link(ROOT / "DATA_SOURCES.md", output, "来源与许可"), link(data_dir / "manifest.json", output, "准备清单"), link(ROOT / "reports/v1/DATA_AUDIT.md", output, "独立审计说明"), link(audit_path, output, "审计机器结果"))) + "。", "",
              f"审计机器结果与当前数据哈希匹配：`{audit_matches}`；审计状态：`{audit_summary['reported_status']}`。检查范围与源数据问题详见独立审计说明。", "",
              "## 实际训练", "",
              f"设备：`{hardware['device']}`；GPU：`{hardware.get('cuda_device')}`；GPU显存：`{hardware.get('cuda_memory_bytes')}` 字节；混合精度：`{hardware['amp_dtype']}`。", "",
              f"可训练参数：{config['trainable_parameters']:,}；PyTorch：`{hardware['torch']}`；Transformers：`{hardware['transformers']}`。", "",
              "| 参数 | 实际值 |", "|---|---|" ]
    for key in ("base_model", "resume_model", "epochs", "batch_size", "eval_batch_size", "max_length", "lr", "head_lr", "crf_lr", "warmup_ratio", "weight_decay", "seed", "patience"):
        lines.append(f"| {key} | `{arguments[key]}` |")
    elapsed = evaluation["training_seconds_this_invocation"]
    lines += ["", f"实际完成 {evaluation['epochs_completed']} 轮，最优为第 {evaluation['best_epoch']} 轮；本次调用训练阶段耗时 {elapsed:.2f} 秒（{elapsed / 60:.2f} 分钟，含验证与检查点操作，不含最终测试）。", "",
              f"累计训练步：{evaluation['global_steps_completed']:,}；优化器更新：{evaluation['optimizer_updates_completed']:,}。选模规则：`{config['selection_rule']}`。", "",
              "| 轮次 | 训练损失 | 验证 micro F1 | 验证 macro F1 | 本轮秒数 | 是否刷新最佳 |", "|---:|---:|---:|---:|---:|---|"]
    for row in history:
        lines.append(f"| {row['epoch']} | {row['train_loss']:.6f} | {percent(row['validation']['f1'])} | {percent(row['validation']['macro_f1'])} | {row['seconds']:.2f} | {row['best']} |")
    lines += ["", "## 严格实体级评估", "",
              "实体起点、终点和类别同时正确才计为正确；不使用重叠匹配。macro F1 固定平均七类，包括缺失类别。", "",
              f"最佳验证集：micro F1 {percent(best_validation['f1'])}，macro F1 {percent(best_validation['macro_f1'])}。", "",
              f"留出银标测试集：precision {percent(test['precision'])}，recall {percent(test['recall'])}，**micro F1 {percent(test['f1'])}**，macro F1 {percent(test['macro_f1'])}；记录的最终测试次数为 {evaluation['test_evaluation_count']}。", "",
              "| 类别 | Precision | Recall | F1 | 参考实体数 |", "|---|---:|---:|---:|---:|"]
    for label in TYPES:
        score = test["per_type"][label]
        lines.append(f"| {label} | {percent(score['precision'])} | {percent(score['recall'])} | {percent(score['f1'])} | {score['support']:,} |")
    lines += ["", "## 独立合成诊断与局限", ""]
    if challenge is None:
        lines += ["尚无独立合成诊断结果文件；本报告不填充或推测其分数。后续可用 `scripts/evaluate_challenge.py` 对已经选定的 best 模型评估一次。", ""]
    else:
        lines += [f"独立诊断 {challenge['sentence_count']} 句：micro F1 {percent(challenge['f1'])}，macro F1 {percent(challenge['macro_f1'])}；全负例 {challenge['all_negative_examples']} 条，其中有误提取的句子 {challenge['all_negative_examples_with_false_positive']} 条。", "",
                  "标签明确为 `assistant_authored_not_human_gold`：助手编写的虚构短句，不是人工金标或临床评估；只用于选模结束后的行为诊断，不用于训练、调参或选模。已核对诊断记录对应同一模型权重和同一输入文件。", "",
                  "诊断证据：" + link(challenge_path, output, "指标") + "、" + link(challenge_path.parent / "cases.md", output, "正确与错误案例") + "。", ""]
    lines += ["银标与模型可能共享遗漏或误判；来源说明书可能陈旧、含网页抽取问题。真实说明书及人工校对标签上的效果仍待验证。下一步应人工校对独立样本，补充复杂剂量、长条件、人群边界，再从本版权重继续微调。", "",
              "## 推理与后续微调", "",
              f"可加载检查点：`{best}`。推理示例中的文本是虚构技术测试句。", "", "```powershell", infer_cmd, "```", "",
              "继续微调示例（新优化器/学习率计划；不是精确恢复旧训练进度）。后续人工数据准备好后替换 `--data-dir`；下列学习率和轮数仅为后续实验命令示例，不是本次训练结果。", "", "```powershell", resume_cmd, "```", "",
              "运行前在项目目录激活环境或确保项目已安装。精确恢复旧训练还需匹配训练状态文件与原数据/步数计划，不能把 `--resume-model` 单独称为完整训练状态恢复。", "",
              "原始结果：" + "、".join(link(input_paths[name], output, name + ".json") for name in ("evaluation", "history", "run_config")) + "。结构化摘要见 " + link(output / "summary.json", output, "summary.json") + "。", ""]
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (output / "MODEL_CARD.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"model_card": str(output / "MODEL_CARD.md"), "summary": str(output / "summary.json"),
                      "source": "actual_completed_run_files", "strict_silver_test_f1": test["f1"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
