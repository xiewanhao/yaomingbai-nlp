"""Summarize one fully scored Chinese API run alongside saved local checkpoints."""
import argparse
from collections import Counter
from pathlib import Path

from yaomingbai.external_eval import TYPES, bio_to_entities, digest, index_unique, read_rows, strict_json


def literal_score(refs, raw_by_id):
    tp = predicted = reference = exact = 0
    for identifier, r in refs.items():
        expected = Counter((e['text'], e['label']) for e in r['entities'])
        reference += sum(expected.values())
        try:
            obj = strict_json(raw_by_id[identifier])
            items = obj['entities']
            if not isinstance(items, list) or any(not isinstance(e, dict) or not isinstance(e.get('text'), str)
                    or not e['text'] or e.get('label') not in TYPES for e in items):
                raise ValueError('invalid literal entities')
            actual = Counter((e['text'], e['label']) for e in items)
        except (TypeError, ValueError, KeyError):
            continue
        tp += sum((actual & expected).values())
        predicted += sum(actual.values())
        exact += actual == expected
    return exact, 2 * tp / (reference + predicted)


def load(path):
    return strict_json(path.read_text(encoding='utf8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    run = parser.parse_args().run
    primary = load(run / 'evaluation/metrics.json')
    metadata = primary['provider_metadata']
    diagnostic = load(run / 'offset_diagnostic.json')
    refs = index_unique(read_rows(Path('data/processed/v1/test.jsonl')), 'references')
    responses = index_unique(read_rows(run / 'responses.jsonl'), 'responses')
    scored = index_unique(read_rows(run / 'evaluation/predictions.jsonl'), 'scored')
    n = len(refs)
    assert refs.keys() == scored.keys() == responses.keys() and metadata['full_coverage']
    assert primary['response_file_sha256'] == diagnostic['primary_response_sha256'] == digest((run/'responses.jsonl').read_bytes())
    span_total = sum(len(r['entities']) for r in refs.values())
    lines = ['中文药品说明书实体抽取：同一测试集实测', '',
             f'共 {n:,} 段，来自 {len({r["group_id"] for r in refs.values()}):,} 个来源组，含 {span_total:,} 个规则标注实体。每个模型以同一份参考答案评分。整段正确要求所有实体边界和类别完全匹配，API 还须返回有效结构。', '',
             '模型/方法 | 整段正确数 | 整段完全正确率 | 实体微平均 F1 | 七类宏平均 F1']

    def add(name, exact, metrics):
        assert metrics['support'] == span_total
        lines.append(f"{name} | {exact:,}/{n:,} | {exact/n:.2%} | {metrics['f1']:.2%} | {metrics['macro_f1']:.2%}")

    for folder, name in [('v1_test_matched_b8','BERT-CRF 初版'), ('crf_test','BERT-CRF 继续训练'), ('softmax_test','BERT-Softmax')]:
        local = load(Path('reports/round2') / folder / 'metrics.json')
        assert local['input_sha256'] == primary['input_sha256'] and local['sample_count'] == n
        add(name, round(local['metrics']['sentence_exact_match']*n), local['metrics'])
    valid = [r for r in scored.values() if r['response_status']=='valid']
    exact = sum(r['gold_tags'] == r['predicted_tags'] for r in valid)
    add(metadata['model_id'] + ' 原始 API 输出', exact, primary['metrics'])
    secondary = diagnostic['diagnostic']
    add(metadata['model_id'] + ' 加唯一原文匹配（补充诊断）', round(n*secondary['operational_sentence_exact_match']), secondary['metrics'])
    lines += ['', '原始 API 的运行和评分', '']
    statuses = primary['response_status_counts']
    attempts = read_rows(run/'attempts.jsonl')
    usage = Counter()
    for r in responses.values():
        for key in ('prompt_tokens', 'completion_tokens'):
            usage[key] += (r.get('usage') or {}).get(key, 0)
    lines += [f"正式模型 ID 为 {metadata['model_id']}。共记录 {len(attempts):,} 次 HTTP/传输尝试，"
              f"收到 {len(responses):,} 条最终记录。有效格式 {len(valid):,} 条，格式失败 {statuses['format_error']:,} 条，"
              f"服务错误 {statuses['provider_error']:,} 条，缺失 {statuses['missing']:,} 条。",
              f"已记录的输入 token 为 {usage['prompt_tokens']:,}，输出 token 为 {usage['completion_tokens']:,}。",
              '外部模型零样本调用，输入为固定提示词和原文。本地模型在同一套规则标注规范下训练。格式失败的整段按空预测计入实体 F1，并计为整段错误。',
              f"在 {len(valid):,} 条格式有效的输出中有 {exact:,} 条整段正确。以下每类结果仍按全量计算。",'',
              '类型 | 参考实体数 | 精确率 | 召回率 | F1']
    for kind, m in primary['metrics']['per_type'].items():
        lines.append(f"{kind} | {m['support']} | {m['precision']:.2%} | {m['recall']:.2%} | {m['f1']:.2%}")
    lines += ['', '格式失败的首个原因（每条响应只计一次）']
    for why, count in Counter(diagnostic['primary_failures']).most_common():
        lines.append(f'{count:,} 条：{why}')
    lines += ['', '字符偏移补充诊断', '',
              f"仅对返回文字在原文中恰好出现一次的错误偏移重新定位，保留类型、文字及原有顺序，并重新执行完整格式校验。共恢复 {diagnostic['corrected_count']:,} 条整段输出。该处理未读取参考标签，也没有重新请求 API。", '',
              '下面的样本按测试集原顺序挑选，帮助解释系统的行为。']
    for status in ('format_error','valid'):
        for r in scored.values():
            if r['response_status'] != status or (status=='valid' and r['gold_tags']==r['predicted_tags']):
                continue
            lines += ['', f"样本 {r['id']}（{status}）", r['text']]
            if status=='format_error':
                lines += [f"失败原因：{r['failure_reason']}", '原始返回：'+str(responses[r['id']]['raw_response'])[:700]]
            else:
                gold, pred = map(lambda seq:set(bio_to_entities(seq)), [r['gold_tags'],r['predicted_tags']])
                for label, spans in [('漏抽', gold-pred),('多抽',pred-gold)]:
                    lines.append(label+'：'+'，'.join(f"{r['text'][a:b]}（{t}）" for a,b,t in sorted(spans)))
            break
    import json
    lines += ['', '补充指标：忽略位置的实体文字与类型匹配', '',
              '在每段内按（原样文字，类型）及出现次数比较，重复实体逐个计数。原文位置、预测顺序不参与这一项。无法解析实体列表的响应计整段错误，漏抽仍计入召回率。',
              '方法 | 整段文字及类别全对 | 文字及类别微 F1']
    for folder, name in [('crf_test','BERT-CRF 继续训练'),('softmax_test','BERT-Softmax')]:
        local = read_rows(Path('reports/round2') / folder / 'predictions.jsonl')
        raw = {r['id']:json.dumps(dict(entities=r['predicted_entities'])) for r in local}
        literal_exact, literal_f1 = literal_score(refs, raw)
        lines.append(f'{name} | {literal_exact:,}/{n:,}（{literal_exact/n:.2%}） | {literal_f1:.2%}')
    literal_exact, literal_f1 = literal_score(refs, {key:r['raw_response'] for key,r in responses.items()})
    lines.append(f"{metadata['model_id']} | {literal_exact:,}/{n:,}（{literal_exact/n:.2%}） | {literal_f1:.2%}")
    lines += ['', '以上分数表示与本项目规则银标的一致程度。说明书实体识别的临床正确性仍需独立人工标注验证。']
    (run/'同集评测报告.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
