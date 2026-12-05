# 药明白 · 药品说明书识别工作台

本项目训练中文 BERT 字级命名实体识别模型，提取药品说明书中的剂量、频次、给药途径、疗程、人群、条件和限制表达。第一版使用真实说明书原文上的可审计银标；后续可以在人工修订的相同标签数据上继续微调。

模型权重、数据和环境均在本地。网络下载不要求上传训练语料，也不调用付费模型 API。

## GitHub 备份与恢复

仓库内有前端、服务端、训练与评测代码、逐图报告和[课题汇报 PPT](docs/药明白_课题与进展汇报.pptx)。[当前中文模型复测报告](reports/photo_head_to_head/v11_confirmation/复测结果.txt)记录了 16 张新图上的数字命中情况。

模型和数据的发布标签为 `project-2026-12-05`。在 Releases 下载附件到同一个目录。只启动工作台时，下载 `models-yaomingbai-cn-photo-v11.zip`、`models-yaomingbai-ner-v2-silver-dev-b8.zip`、`models-yaozhidao-english-v5.zip`，用 Python 3.11 或更高版本执行以下命令。

```powershell
python scripts/restore_release.py "D:/Downloads/yaomingbai-assets"
```

GitHub 仅附中文照片 V11、中文文本 V2 和英文 V5 的推理权重。本地原工作台仍优先使用已安装的英文 V2，按本备份新装时自动使用 V5。

恢复模型、数据和评测记录时下载[清单](docs/release-manifest.json)内所有附件，在命令末尾加 `--all`。脚本会校验 SHA-256，再将文件恢复到训练和推理代码使用的目录。第三方语料和基础模型的来源、使用说明见 [DATA_SOURCES.md](DATA_SOURCES.md)。

## 拍照识别工作台

中文实拍图片的训练轮次、各批新图上的实体精确率与召回表现见[中文照片迭代验收](reports/中文照片迭代验收.md)。工作台根据输入来源选择中文模型，照片走实拍模型，手动粘贴文本走原中文模型。

在项目根目录运行以下命令，然后打开 [本机工作台](http://127.0.0.1:8765)。第一次安装网页端依赖时执行第一行，之后只需执行第二行。

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[web]"
.\.venv\Scripts\python.exe scripts/serve_reader.py
```

服务默认监听本机的 8765 端口。终端显示地址后即可打开，演示期间保持服务运行；按 Ctrl+C 可停止。需要其他端口时可在启动命令后加 `--port 8766`，使用终端显示的新地址。

点击「拍照识别」，允许浏览器使用相机，再点击「拍照」。也可以选择「上传图片」或「粘贴文字」。无摄像头时可点「试用示例」直接演示。上传或拍摄后会自动转写并提取，点击缩略图可查看原图。

电脑端左侧显示原文，右侧显示结果。手机窄屏先显示结果，点击词条即可展开并高亮原文。选择「校对原文」可以改字、修改识别语言并重新提取。图片识别使用本机 RapidOCR，中文使用 BERT-CRF，英文使用 V2 加上下文规则。

英文 V5 的训练配置、对照结果和使用决定见[英文 V5 微调记录](reports/english_v5/英文V5微调记录.md)。

### 界面选型与课堂演示

从扫描采集、OCR 校对、实体标注三个任务比较了八个 GitHub 前端。主参照选用 **Scribe OCR**，因为本项目需要演示每个提取结果在原始材料中的出处。界面在现有 HTML、CSS、JavaScript 和 Python 服务内实现。

| 候选项目 | 对本项目的取舍 |
| --- | --- |
| [Scribe OCR](https://github.com/scribeocr/scribeocr) | 采用原图校对思路。OCR 返回行范围，点击实体会同时标出原文片段和照片中的整行。 |
| [Squoosh](https://github.com/GoogleChromeLabs/squoosh) | 采用样例文件直接导入的方式。首页教学图经过与上传图片相同的识别流程。 |
| [doccano](https://github.com/doccano/doccano) | 借鉴实体标注方式，使用类别色和字符偏移展示剂量、频次等词条。 |
| [Label Studio](https://github.com/HumanSignal/label-studio) | 适合多人、多类型标注；本次演示只涉及单份说明书。 |
| [Umi-OCR](https://github.com/hiroi-sora/Umi-OCR) | 截图、批量识别适合桌面资料整理。 |
| [OSS DocumentScanner](https://github.com/Akylas/OSS-DocumentScanner) | 适合移动端扫描采集，当前工作台还需要支持电脑投影和文本输入。 |
| [Paperless-ngx](https://github.com/paperless-ngx/paperless-ngx) | 文档归档、检索适合管理多份材料。 |
| [Uppy](https://github.com/transloadit/uppy) | 适合多来源文件导入；当前一次处理一张图片。 |

点「试用示例」运行本机 OCR 和中文模型，选「一日2次」，可以在照片上看见行框，在转写中看见精确的词条高亮。样例图片是 AI 生成的虚构教学材料。修改原文后，页面关闭原图行框，避免把修改后的内容定位到旧照片坐标；用户仍可放大照片自行核对。

## 本次已完成的训练

已在 RTX 4070 SUPER 上完成 5 轮、2,625 次参数更新，使用全部 16,800 / 3,600 / 3,600 条训练、验证、测试样本，最佳检查点为第 5 轮。

| 评估 | 严格实体 micro F1 | 七类 macro F1 |
| --- | ---: | ---: |
| 留出规则银标测试集（3,600 条） | 99.11% | 98.13% |
| 助手编写的独立合成诊断集（40 条，非人工金标） | 94.96% | 94.14% |

197 个编码器参数张量与原始 BERT 相比均已更新；CPU 加载、短文本和长文本字符位置检查通过，39 项测试通过。完整结果见 [模型卡](reports/v1/MODEL_CARD.md)，诊断中的 4 条错误见 [错误案例](reports/challenge_v1/cases.md)。这些分数不能解读为临床准确率。

## 主要目录

| 路径 | 内容 |
| --- | --- |
| `models/yaomingbai-ner-v1/best/` | 验证集选出的第一版完整模型及分词器 |
| `models/yaomingbai-ner-v1/evaluation.json` | 训练完成后生成的留出集指标 |
| `models/yaomingbai-ner-v1/history.json` | 每轮训练损失与验证结果 |
| `data/processed/v1/` | 已分组和去重的训练、验证、测试 JSONL |
| `data/curation/medical_dataset_200.jsonl` | 200 份原始人工表标注及待核对实体建议 |
| `data/evaluation/challenge_v1.jsonl` | 独立编写的诊断例句，不参与训练和选模 |
| `data/raw/` | 三份下载来源、原始数据、SHA256 与说明 |
| `reports/v1/` | 模型与数据验收结果、使用示例及限制 |
| `src/yaomingbai/` | 模型、训练、推理、规则银标和严格实体指标 |

## 中文模型代码结构

```text
scripts/prepare_data.py        说明书清洗、分组切分、去重和 BIO 数据导出
src/yaomingbai/
  weak_label.py                七类实体的规则银标
  ner.py                       字符与 WordPiece 对齐、BERT、分类层和 CRF
  train.py                     数据加载、反向传播、验证集选模和权重保存
  predict.py                   权重加载、长文本分窗、BIO 解码结果转成实体
  metrics.py                   BIO 标签转原文跨度、严格实体评测
scripts/evaluate_checkpoint.py 从保存的权重重跑本地评测
scripts/evaluate_cn_transfer.py 跨来源说明书与糖尿病文本评测
scripts/evaluate_chinese_content.py 忽略字符位置并归一化常见等价表达的离线评测
```

同一个 [`BertCharNER`](src/yaomingbai/ner.py) 实现两个本地模型。分词时，`encode_characters` 记录每个原文字符对应的第一个 WordPiece 位置。BERT 编码后，模型按这些位置取出字符向量，经过 Dropout 和线性分类层，为每个字符输出 15 个 BIO 标签分数。两个分支共享这套代码。

| 解码方式 | 训练 | 推理 |
| --- | --- | --- |
| `--decoder crf` | `BIOConstrainedCRF` 计算参考标签序列的负对数似然，并学习标签转移参数。初版的转移参数从零初始化。 | Viterbi 在满足 BIO 约束的路径中找整段得分最高的一条。 |
| `--decoder softmax` | 逐字符计算交叉熵，填充位置不计入损失。 | 逐字符取最高分标签。 |

[`train.py`](src/yaomingbai/train.py) 的 `CharacterDataset` 把 `text` 和参考 `tags` 对齐成批次。训练循环反向传播，用 AdamW 更新 BERT、分类层和所选分支的可训练参数。每轮以验证集严格实体微平均 F1 判断是否保存 `best/`。[`predict.py`](src/yaomingbai/predict.py) 的 `NERPredictor` 从该目录加载模型，`predict` 解码后从原文切出实体，返回 `start`、`end`、`label`、`text`。

| 模型版本 | 可直接推理的权重目录 |
| --- | --- |
| BERT-CRF 初版 | `models/yaomingbai-ner-v1/best/` |
| BERT-CRF 第二轮继续训练 | `models/yaomingbai-ner-v2-silver-dev-b8/best/` |
| BERT-Softmax 第二轮对照 | `models/yaomingbai-softmax-round2-b8/best/` |
| BERT-CRF 万创杯语料微调实验 | `models/yaomingbai-crf-wanchuang-pilot/best/` |

每个 `best/` 含完整模型权重 `model.pt`、记录架构和解码方式的 `ner_config.json`、`labels.json` 与分词器文件。带训练状态的 checkpoint 还含 `training_state.pt`。万创杯微调版与原版在各来源的实测结果见 [中文跨数据集泛化报告](reports/cn_transfer/中文跨数据集泛化报告.txt)。

豆包和 DeepSeek 是同集外部基线，由 [`api_benchmark.py`](src/yaomingbai/api_benchmark.py) 调用。3,600 段中文样本的结果见 [同集对比报告](reports/api_runs/doubao_chinese_local_02/豆包与DeepSeek同集对比.txt) 和 [关键内容评分](reports/api_runs/中文关键内容匹配.json)。

## 使用已训练模型

2026-11-06 已完成第二轮本地训练和完整测试。详细训练参数、三模型比较、置信区间及限制见 [第二轮本地训练与评测报告](reports/round2/第二轮本地训练与评测报告.txt)，独立复核见 [result_audit.json](reports/round2/result_audit.json)。按验证集选出的本轮最佳本地方案为 BERT-Softmax。测试集采用规则银标。

外部 API 响应可用 `python -m yaomingbai.external_eval` 离线评分。该入口以全部样本为分母，报告格式错误、缺失和覆盖率。操作步骤见 [外部预测评分使用说明](reports/round2/外部预测评分使用说明.txt)。

豆包和 DeepSeek 的实际调用入口为 `scripts/run_api_baseline.ps1`，默认只调用一条，支持隐藏输入密钥和续跑全量。配置与命令见 [API接入说明](API接入说明.txt)。

在项目目录打开 PowerShell，运行：

```powershell
.\.venv\Scripts\python.exe -m yaomingbai.predict --model models/yaomingbai-ner-v1/best --text "口服，一次2片，一日3次。" --device cpu
```

这里是虚构的模型输入示例，不对应具体药品。输出实体包含原文右开区间 `start/end`、类别及对应文本；它是语言信息抽取结果，不是用药方案。

批量输入为每行包含 `text` 的 JSON 对象：

```powershell
.\.venv\Scripts\python.exe -m yaomingbai.predict --model models/yaomingbai-ner-v1/best --input-jsonl my_texts.jsonl --output my_predictions.jsonl --device cuda
```

长文本由推理模块分窗处理，输出偏移仍对应原始输入。跨窗或复杂关系可能识别不完整；模型不推断实体间的临床关系。

## 数据和标签

七类实体为 `DOSE`、`FREQ`、`ROUTE`、`DURATION`、`POP`、`COND`、`MODAL`，采用 15 个 BIO 标签。每条样本保存来源 URL、原文所属字段、实体位置、产生该标签的 `rule_id` 和 `label_quality`。`confidence` 是规则启发式值，不是模型校准概率。

第一版的七类跨度是 **silver_regex_v1 银标**。公开来源没有直接提供完全相同的七类人工 NER 标签，不能把派生标签称为人工金标准。留出集 F1 反映模型复现既定标注规范的能力，不能直接解读为真实用药事实正确率。

切分先按药名族及完整说明书重复/近重复分组，再形成句段。跨集合完全相同、规范化相同和规定 SimHash 阈值内的近重复句段被过滤。具体数量及每类实体分布见 `data/processed/v1/manifest.json`。

## 后续人工标注和继续微调

先复制 `data/curation/medical_dataset_200.jsonl` 作为标注起点，对 `suggested_entities` 逐条核对，补充漏检、修正边界与类别。原始 `condition/dosage` 表标注应保留，不强制对齐未在原文出现的概括表达。示例诊断集也是助手编写、尚待人工复核，不能称为专家金标。

训练数据每行的最小格式：

```json
{"id":"example-1","group_id":"drug-family-example","text":"儿童慎用。","tags":["B-POP","I-POP","B-MODAL","I-MODAL","O"],"entities":[{"start":0,"end":2,"label":"POP","text":"儿童"},{"start":2,"end":4,"label":"MODAL","text":"慎用"}],"source_dataset":"your-reviewed-source","label_quality":"human_reviewed"}
```

只有真正经过人工核对的数据才能使用 `human_reviewed`。保持右开偏移、合法 BIO、原文字符与标签等长；同一药品及重复说明书不得跨集合。分别准备 `data/processed/v2/train.jsonl`、`validation.jsonl`、`test.jsonl`，并沿用相同的 `labels.json`。

若要评价对未见药品的泛化能力，新的独立测试药品还应避开 v1 已见药品与重复说明书；另一个来源的 200 份资料并不自动保证与 MNBVC 无重叠。

```powershell
.\.venv\Scripts\python.exe -m yaomingbai.train --data-dir data/processed/v2 --resume-model models/yaomingbai-ner-v1/best --output-dir models/yaomingbai-ner-v2 --decoder crf --epochs 5 --lr 1e-5 --batch-size 16
```

`--resume-model` 用旧权重启动新的微调计划。`--resume-training-state` 仅用于同一数据、同一步数计划的精确中断恢复，不能混作换数据后的微调。训练入口会核对标签、跨度长度、BIO 合法性和跨集合泄漏；测试集仅在验证集选出权重后评价。

## 复现第一版

本次环境使用独立 `.venv`，避免改动系统 Python。新机器可按以下步骤配置；CUDA 版 PyTorch 需匹配显卡和驱动。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts/fetch_assets.py --stage-data --model
.\.venv\Scripts\python.exe scripts/prepare_data.py --max-documents 12000 --max-samples 24000 --max-chars 200
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m yaomingbai.train --data-dir data/processed/v1 --base-model models/base/bert-base-chinese --output-dir models/yaomingbai-ner-v1 --decoder crf --epochs 5 --batch-size 32
```

第一次重跑训练请选新的 `--output-dir`，避免覆盖已有权重。实际环境版本、数据哈希、随机种子、硬件、训练参数和指标以本次 `run_config.json`、锁定依赖文件和报告为准。

## 数据来源及边界

详见 [DATA_SOURCES.md](DATA_SOURCES.md)。原始语料有源网站内容及授权范围不明确的部分；公开下载不等于拥有任意再分发权。仓库默认忽略原始数据与模型大文件，保留下载、核验及处理脚本。第一版用于 NLP 课程实验，后续重点是对真实说明书补标、人工评估及条件关系核验。
