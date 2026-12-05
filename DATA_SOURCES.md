# 药明白数据来源与第一版使用方式

## 第一版实际训练来源

**MNBVC medical/20250624 药品说明书文本**

- 发布页：[liwu/MNBVC medical](https://huggingface.co/datasets/liwu/MNBVC/tree/main/medical/20250624)
- 固定版本下载：[output.jsonl.gz](https://huggingface.co/datasets/liwu/MNBVC/resolve/c153d877b4af9c66026ee6fa4eefbc29dd8c11b0/medical/20250624/output.jsonl.gz)
- 已下载文件：`data/raw/mnbvc/medical_20250624.jsonl.gz`，73,218,878 字节。
- SHA256：`b4928f883728ad9981dcfc371f4c332f63d22d7b45fc8f13eed2a8c012d81b2b`。
- 实查 114,367 行说明书记录，段落带列名、原始内容及标题链接；来源 URL 和批准文号保留在原始数据中。
- 这份数据提供原文和字段，**没有本项目七类人工实体跨度**。第一版由规则产生可审计银标，再训练 BERT-CRF。不得写成“114,367 条人工标注 NER 数据”。
- 数据卡的许可标识与第三方原始说明书内容的权利需要分别理解；源说明书也可能过时或有抓取错误，不作为药品信息权威库。

第一版扫描全部原始记录，选择 12,000 个药名族代表文档，按药名与重复内容分组。最终样本为训练 16,800、验证 3,600、测试 3,600；所有七类均出现在三个集合。SHA、去重数量和类别分布见 `data/processed/v1/manifest.json`。

## 后续人工校对与微调的结构化来源

**yangsha/Medical_dataset 用法用量表抽取数据**

- 发布者仓库：[Medical_dataset](https://github.com/yangsha/Medical_dataset)
- 固定提交：`d552ad40699334da5f877665f369f1048b5aedb0`。
- 固定下载：[dosage.zip](https://raw.githubusercontent.com/yangsha/Medical_dataset/d552ad40699334da5f877665f369f1048b5aedb0/dosage.zip)
- 已下载：`data/raw/medical_dataset/dosage.zip`，142,476 字节。
- SHA256：`3b3a8005716d6e79451d5ef3d8a7f155e0a73c0f892d7b97fd3ac438cd8bbe94`。
- 实查 200 对 TXT/JSON、538 条人工结构化记录，JSON 包含 `condition` 与 `dosage` 字符串列表，没有七类实体的字符坐标。
- 统一空白和连字号后，1,801 个字段值中有 1,466 个能匹配原文；其余含概括、占位、单位变体或错字，不能强制定位。
- 去 HTML、空白与连字号归一后，仅 149 个完全不同文本，另有近重复。原始手工表标注和自动建议已并存于 `data/curation/medical_dataset_200.jsonl`；这一文件未混入第一版训练或测试。
- 原仓库未发现明确数据许可证。保留原始 README 与证据，不推断任意再分发授权。

## 已下载备用语料

**MedGraphRAG-Drug-DB**

- 发布者仓库：[MedGraphRAG-Drug-DB](https://github.com/lanciSTar/MedGraphRAG-Drug-DB)
- 下载：[drug_db_v2.json](https://raw.githubusercontent.com/lanciSTar/MedGraphRAG-Drug-DB/main/drug_db_v2.json)
- 已下载：`data/raw/medgraphrag/drug_db_v2.json`，31,737,357 字节。
- SHA256：`8c693243d2a64cecc16beedcc765be84088d4a82005778e61bf16fb77b0829cc`。
- 实查 12,043 条药品，11,316 条有用法用量、10,511 条有注意事项、8,453 条有禁忌，每条带来源 URL。
- 没有七类 NER 人工标签。与其他来源可能重复，因此没有直接混入第一版划分。
- 发布者声明来源为药典网；LICENSE 和 NOTICE 说明仓库代码许可不自动赋予第三方内容的再分发权。相关原文已一并保存在本地。

## 模型基础权重

- [google-bert/bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese)
- 固定 revision：`8f23c25b06e129b6c986331a13d8d025a92cf0ea`。
- 中文 BERT 预训练编码器，第一版新增字级分类与 CRF 层并进行实际参数训练。
- 权重和 tokenizer 校验记录见 `models/base/bert-base-chinese/asset_manifest.json`，原模型卡一并保存。

## 后续扩展候选

[药品说明书 PDF 样例20份](https://github.com/lengfeng650-star/drug-instructions-sample-20)提供 PDF 与文件清单，可在核对来源后独立人工标注；未将其称为已具备 NER 金标的数据。CMeEE 的疾病、药物等类别与本项目剂量、频次标签不同，天池 TCM-NER 的 `DRUG_DOSAGE` 实际指药物剂型，均未被用来冒充本项目的剂量训练标签。
