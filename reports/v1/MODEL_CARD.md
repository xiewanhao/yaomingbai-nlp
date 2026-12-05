# 药明白：第一版模型卡

已完成模型：`BertCharNER` + `CRF`，七类中文说明书实体识别。

**主测试集是规则银标，分数衡量对留出银标的恢复，不是人工金标准确率或临床事实正确率。** 本模型只提取原文要素，不生成通俗改写，也不完成临床一致性判断。

## 模型与数据

| 标签 | 含义 |
|---|---|
| DOSE | 用量 |
| FREQ | 给药频次 |
| ROUTE | 给药途径 |
| DURATION | 用药疗程 |
| POP | 用药人群 |
| COND | 触发条件 |
| MODAL | 限制/不确定性表达 |

来源：`liwu/MNBVC medical/20250624`；标注质量：`silver_regex_v1`。

| 划分 | 准备样本数 | 实际使用数 | 来源文档数 | 银标实体数 |
|---|---:|---:|---:|---:|
| 训练 | 16,800 | 16,800 | 7,104 | 63,278 |
| 验证 | 3,600 | 3,600 | 1,461 | 13,266 |
| 测试 | 3,600 | 3,600 | 1,513 | 13,106 |

来源文档数及实体数描述准备后的完整划分；如实际使用数较小，不能将其视为全量训练。所有当前数据文件哈希已与准备清单、训练配置及评估记录交叉核对。

数据证据：[来源与许可](<../../DATA_SOURCES.md>)、[准备清单](<../../data/processed/v1/manifest.json>)、[独立审计说明](<DATA_AUDIT.md>)、[审计机器结果](<data_audit_results.json>)。

审计机器结果与当前数据哈希匹配：`True`；审计状态：`PASS_STRUCTURE_WITH_SILVER_LABEL_LIMITATIONS`。检查范围与源数据问题详见独立审计说明。

## 实际训练

设备：`cuda`；GPU：`NVIDIA GeForce RTX 4070 SUPER`；GPU显存：`12878086144` 字节；混合精度：`torch.bfloat16`。

可训练参数：101,688,846；PyTorch：`2.9.0+cu128`；Transformers：`4.57.1`。

| 参数 | 实际值 |
|---|---|
| base_model | `models\base\bert-base-chinese` |
| resume_model | `None` |
| epochs | `5` |
| batch_size | `32` |
| eval_batch_size | `32` |
| max_length | `256` |
| lr | `3e-05` |
| head_lr | `0.0001` |
| crf_lr | `0.001` |
| warmup_ratio | `0.1` |
| weight_decay | `0.01` |
| seed | `42` |
| patience | `2` |

实际完成 5 轮，最优为第 5 轮；本次调用训练阶段耗时 800.44 秒（13.34 分钟，含验证与检查点操作，不含最终测试）。

累计训练步：2,625；优化器更新：2,625。选模规则：`Best validation strict micro entity F1; test evaluated once after selection`。

| 轮次 | 训练损失 | 验证 micro F1 | 验证 macro F1 | 本轮秒数 | 是否刷新最佳 |
|---:|---:|---:|---:|---:|---|
| 1 | 13.838433 | 96.70% | 94.23% | 128.59 | True |
| 2 | 0.450417 | 98.23% | 96.79% | 130.00 | True |
| 3 | 0.182645 | 98.68% | 97.66% | 129.87 | True |
| 4 | 0.090884 | 98.97% | 98.05% | 184.01 | True |
| 5 | 0.036181 | 99.01% | 98.10% | 221.36 | True |

## 严格实体级评估

实体起点、终点和类别同时正确才计为正确；不使用重叠匹配。macro F1 固定平均七类，包括缺失类别。

最佳验证集：micro F1 99.01%，macro F1 98.10%。

留出银标测试集：precision 98.66%，recall 99.57%，**micro F1 99.11%**，macro F1 98.13%；记录的最终测试次数为 1。

| 类别 | Precision | Recall | F1 | 参考实体数 |
|---|---:|---:|---:|---:|
| DOSE | 96.22% | 99.44% | 97.81% | 1,255 |
| FREQ | 99.24% | 100.00% | 99.62% | 1,179 |
| ROUTE | 96.33% | 98.68% | 97.49% | 1,064 |
| DURATION | 94.02% | 97.92% | 95.93% | 337 |
| POP | 99.47% | 99.76% | 99.62% | 4,160 |
| COND | 95.86% | 97.35% | 96.60% | 642 |
| MODAL | 99.80% | 99.96% | 99.88% | 4,469 |

## 独立合成诊断与局限

独立诊断 40 句：micro F1 94.96%，macro F1 94.14%；全负例 12 条，其中有误提取的句子 2 条。

标签明确为 `assistant_authored_not_human_gold`：助手编写的虚构短句，不是人工金标或临床评估；只用于选模结束后的行为诊断，不用于训练、调参或选模。已核对诊断记录对应同一模型权重和同一输入文件。

诊断证据：[指标](<../challenge_v1/metrics.json>)、[正确与错误案例](<../challenge_v1/cases.md>)。

银标与模型可能共享遗漏或误判；来源说明书可能陈旧、含网页抽取问题。真实说明书及人工校对标签上的效果仍待验证。下一步应人工校对独立样本，补充复杂剂量、长条件、人群边界，再从本版权重继续微调。

## 推理与后续微调

可加载检查点：`D:\My Documents\ChatGPT\NLP大作业\models\yaomingbai-ner-v1\best`。推理示例中的文本是虚构技术测试句。

```powershell
& 'D:\My Documents\ChatGPT\NLP大作业\.venv\Scripts\python.exe' -m yaomingbai.predict --model 'D:\My Documents\ChatGPT\NLP大作业\models\yaomingbai-ner-v1\best' --text '口服，每次2片，每日2次。' --device cpu
```

继续微调示例（新优化器/学习率计划；不是精确恢复旧训练进度）。后续人工数据准备好后替换 `--data-dir`；下列学习率和轮数仅为后续实验命令示例，不是本次训练结果。

```powershell
& 'D:\My Documents\ChatGPT\NLP大作业\.venv\Scripts\python.exe' -m yaomingbai.train --resume-model 'D:\My Documents\ChatGPT\NLP大作业\models\yaomingbai-ner-v1\best' --data-dir 'D:\My Documents\ChatGPT\NLP大作业\data\processed\v2' --output-dir 'D:\My Documents\ChatGPT\NLP大作业\models\yaomingbai-ner-v2' --decoder crf --epochs 3 --lr 1e-5 --head-lr 3e-5 --crf-lr 1e-4 --device cuda
```

运行前在项目目录激活环境或确保项目已安装。精确恢复旧训练还需匹配训练状态文件与原数据/步数计划，不能把 `--resume-model` 单独称为完整训练状态恢复。

原始结果：[evaluation.json](<../../models/yaomingbai-ner-v1/evaluation.json>)、[history.json](<../../models/yaomingbai-ner-v1/history.json>)、[run_config.json](<../../models/yaomingbai-ner-v1/run_config.json>)。结构化摘要见 [summary.json](<summary.json>)。
