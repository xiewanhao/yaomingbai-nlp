"""Recompute the image-level audit from the frozen reference and saved predictions."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]/'scripts'))
from evaluate_chinese_content import saved_entities
from evaluate_chinese_numbers import quantities

NAMES = {'local':'药明白照片 V10', 'deepseek':'DeepSeek Flash', 'doubao':'豆包 Seed 2.1 Lite'}
FIELDS = {'DOSE':'剂量','FREQ':'频次','DURATION':'疗程'}


def show(counts):
    return '、'.join(FIELDS[field]+' '+'～'.join(map(str, nums))+(f' ×{n}' if n>1 else '')
                    for (field, nums), n in counts.items()) or '无'


gold_file = ROOT/'gold.json'
assert hashlib.sha256(gold_file.read_bytes()).hexdigest() == '170f9b837d8660a48e21a90e1cfe777ac4d180b036c420ac19fcfe0456bb19f4'
gold = json.loads(gold_file.read_text(encoding='utf8'))
summary = {}
lines = ['# 网上药品照片用药数值对照', '',
    '2026-12-03，从方舟健客商品图库历史索引中的 1,019 个此前未取过的商品编号按种子 2026120301 打乱，在线重新下载。首批排除非药品，继续在同一随机顺序中取药品。另按药品名和原图 SHA-256 排除了既有照片语料中的重复项。每个入选药品人工选一张能读到用法的包装或说明书图，整组遮挡则留一张对照。随机的是商品候选，照片选择兼顾可读性。', '',
    '14 张原图中有 10 张可读，共 21 项；4 张为商家遮挡图。参考答案在推理前按原图固定。两家外部接口使用同一中文提示及原图字节，本地走线上同款 RapidOCR 和中文 BERT-CRF 照片 V10 及后处理。', '',
    '计分沿用项目的中文数值评测。按照片、类别、完整数值序列逐项一对一匹配，范围需要两个端点。忽略位置、单位和没有数值的实体。单独输出的“一日”会被既有评分器读作数字 1，因此可构成频次误报。剂量可指单次用量或每日总量。包装、复诊期限、成分含量不属于目标。', '',
    '| 系统 | 成功原图 | 命中 / 参考 | 命中 / 输出 | 整图完全正确 |',
    '|---|---:|---:|---:|---:|']
details = {r['id']: [] for r in gold}
for system, name in NAMES.items():
    totals = Counter()
    records = []
    for r in gold:
        assert hashlib.sha256((ROOT/r['file']).read_bytes()).hexdigest() == r['sha256']
        file = ROOT/system/(r['id']+'.json')
        if not file.exists():
            continue
        raw = json.loads(file.read_text(encoding='utf8'))
        assert raw['image_sha256'] == r['sha256']
        if system == 'local':
            assert raw.get('engine') == '中文 BERT-CRF · 照片 V10'
            answer = raw['entities']
        else:
            answer = saved_entities({'status':'ok','raw_response':raw['choices'][0]['message']['content']})
            assert answer is not None
        expected, pred = quantities(r['entities']), quantities(answer)
        missing, extra = expected-pred, pred-expected
        totals.update(dict(samples=1, correct=(expected & pred).total(), expected=expected.total(),
                           predicted=pred.total(), exact=int(expected==pred)))
        records.append(dict(id=r['id'],missing=show(missing),extra=show(extra),output=show(pred)))
        details[r['id']].append(f'{name}：'+('全对' if expected==pred else f'漏报 {show(missing)}；多报 {show(extra)}'))
    summary[system] = dict(totals=dict(totals), by_image=records)
    if not totals:
        reason = json.loads((ROOT/'doubao_failure.json').read_text(encoding='utf8'))['code']
        lines.append(f'| {name} | 0/14（HTTP 403，{reason}） | 待测 | 待测 | 待测 |')
        continue
    for s in ('expected','predicted'):
        assert totals[s] > 0
    lines.append(f"| {name} | {totals['samples']}/14 | {totals['correct']}/{totals['expected']}（{totals['correct']/totals['expected']:.2%}） | {totals['correct']}/{totals['predicted']}（{totals['correct']/totals['predicted']:.2%}） | {totals['exact']}/{totals['samples']} |")

lines.extend(['','## 逐图核对','','| 药品与来源 | 原图参考 | 三方运行中已取得的结果 |','|---|---|---|'])
for r in gold:
    lines.append(f"| [{r['drug']}]({r['page']}) · [本次原图]({r['file']}) | {r['manual_reading']} | {'<br>'.join(details[r['id']])} |")
lines.extend(['','## 两张需要复查的原图','',
    '- 糠酸莫米松乳膏。用法写“适量”，图中明确的给药频次只有每日 1 次。本地系统正确识别频次，又把包装栏的“每支5克”识别为给药剂量。原始 OCR 的“【包 / 装】铝管包装，每支5克，每盒1支”仍可辨认，问题出在抽取时没有排除包装语境。DeepSeek 也额外给出“适量”，其中没有数字，按本次指标忽略。',
    '- 葡萄糖酸钙锌口服溶液。两个剂量范围表示婴幼儿与成人各自的每日总量。“分2～3次”是频次。本地系统识别了全部三项，但另外输出了两个独立的“一日”频次。DeepSeek 识别了两个剂量范围，把“分2～3次”标成疗程，另报一个“一日”频次。两种系统都读取到了关键数字，差异出在数字的用途。','',
    '逐图原始响应位于 local、deepseek 和 doubao 子目录。gold.json 保存了参考、来源链接及图像哈希。此小样本只描述这批图片。'])
(ROOT/'逐图评测.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
(ROOT/'scores.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
