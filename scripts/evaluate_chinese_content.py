"""Score saved Chinese entity outputs with lexical normalization and no offsets."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

from yaomingbai.external_eval import digest, index_unique, read_rows, strict_json


NUMBER = r'(?:[0-9]+(?:\.[0-9]+)?)(?:~[0-9]+(?:\.[0-9]+)?)?'
UNITS = r'(?:mg|kg|g|ml|μg|l|iu|毫克|微克|千克|克|毫升|升|单位|片|粒|袋|丸|支|滴|揿|喷|包|贴|枚)'
CHINESE_DIGITS = dict(zip('零一二三四五六七八九', range(10))) | {'两': 2}
ROUTES = {
    '肌注': '肌内注射', '肌肉注射': '肌内注射',
    '静注': '静脉注射', '静滴': '静脉滴注', '静脉点滴': '静脉滴注',
    '皮下注': '皮下注射',
}
POPULATIONS = {'老年患者': '老年人', '妊娠期妇女': '孕妇', '过敏体质': '过敏体质者'}
MODALS = {
    '禁止使用': '禁用', '禁止服用': '禁用', '禁服': '禁用', '禁止用药': '禁用',
    '应慎用': '慎用', '应谨慎使用': '慎用', '谨慎使用': '慎用',
    '应立即停止用药': '立即停药', '应立即停药': '立即停药',
    '不宜使用': '不宜', '不宜服用': '不宜',
    '或遵医嘱': '遵医嘱',
}


def decimal_digits(match):
    word = match.group()
    if word in CHINESE_DIGITS:
        return str(CHINESE_DIGITS[word])
    tens, ones = word.split('十')
    return str(10 * CHINESE_DIGITS.get(tens, 1) + CHINESE_DIGITS.get(ones, 0))


def normalize(label, value):
    value = unicodedata.normalize('NFKC', value)
    value = re.sub(r'\s+', '', value).strip('。.,，；;：:、')
    if label in {'DOSE', 'FREQ', 'DURATION'}:
        value = re.sub(r'(?<=[0-9零一二两三四五六七八九十])(?:至|～|—|–|-)(?=[0-9零一二两三四五六七八九十])', '~', value)
        value = re.sub(r'[一二两三四五六七八九]?十[一二三四五六七八九]?|[零一二两三四五六七八九]',
                       decimal_digits, value)
    if label == 'DOSE':
        value = value.lower()
        value = re.sub(rf'^(?:每次|1次)(?={NUMBER}{UNITS})', '', value)
        for alias, unit in {'毫克': 'mg', '微克': 'μg', '千克': 'kg', '毫升': 'ml', '克': 'g', '升': 'l'}.items():
            value = re.sub(rf'(?<=[0-9/]){alias}', unit, value)
    elif label == 'FREQ':
        value = re.sub(rf'^(?:每日|每天|1日|1天)(?={NUMBER}次)', '每日', value)
    elif label == 'DURATION':
        value = re.sub(rf'^(?:连续)?(?:服用|服药|用药)(?={NUMBER})', '', value)
        value = re.sub(rf'^({NUMBER})(?:日|天)$', r'\1天', value)
    elif label == 'ROUTE':
        value = ROUTES.get(value, value)
    elif label == 'POP':
        value = POPULATIONS.get(value, value)
    elif label == 'COND':
        value = re.sub(r'^(?:如果|若|如(?=有|出现|正在|症状|发热))(?=.{2,})', '若', value)
        value = value.replace('其它', '其他')
    elif label == 'MODAL':
        if re.fullmatch(r'(?:应)?在(?:医师|医生)指导下(?:服用|使用|用药)?', value):
            value = '在医师指导下用药'
        value = MODALS.get(value, value)
    return value


def saved_entities(response):
    if response['status'] != 'ok':
        return None
    raw = response.get('raw_response')
    if not isinstance(raw, str):
        return None
    fenced = re.fullmatch(r'\s*```(?:json)?\s*(.*?)\s*```\s*', raw, flags=re.I | re.S)
    try:
        value = strict_json(fenced[1] if fenced else raw)
    except ValueError:
        return None
    return value['entities'] if isinstance(value, dict) and isinstance(value.get('entities'), list) else None


def normalized_counts(entities):
    counts = Counter()
    for item in entities:
        if isinstance(item, dict) and isinstance(item.get('label'), str) and isinstance(item.get('text'), str):
            counts[item['label'], normalize(item['label'], item['text'])] += 1
        else:
            counts[None, None] += 1
    return counts


def score(references, outputs):
    matched = expected_total = predicted_total = complete = readable = 0
    for identifier, reference in references.items():
        expected = normalized_counts(reference['entities'])
        entities = outputs[identifier]
        predicted = normalized_counts(entities) if entities is not None else Counter()
        expected_total += expected.total()
        predicted_total += predicted.total()
        matched += (predicted & expected).total()
        readable += entities is not None
        complete += entities is not None and predicted == expected
    return {
        'samples': len(references), 'readable': readable, 'complete': complete,
        'matched': matched, 'reference_entities': expected_total, 'predicted_entities': predicted_total,
        'precision': matched / predicted_total if predicted_total else 0.0,
        'recall': matched / expected_total if expected_total else 0.0,
        'f1': 2 * matched / (predicted_total + expected_total) if predicted_total + expected_total else 0.0,
    }


def evaluate_saved(score_outputs):
    reference_path = Path('data/processed/v1/test.jsonl')
    references = index_unique(read_rows(reference_path), 'references')
    reference_hash = digest(reference_path.read_bytes())
    runs = Path('reports/api_runs')
    results = {}
    for name, directory in {
        '豆包 Seed 2.1 Lite': runs / 'doubao_chinese_local_02' / 'after_activation_recovery',
        'DeepSeek Flash': runs / 'deepseek_chinese_local_01',
        'BERT-CRF': Path('reports/round2/crf_test'),
        'BERT-Softmax': Path('reports/round2/softmax_test'),
    }.items():
        is_api = (directory / 'responses.jsonl').exists()
        scored = directory / 'evaluation' if is_api else directory
        metrics = strict_json((scored / 'metrics.json').read_text(encoding='utf8'))
        if metrics['input_sha256'] != reference_hash:
            raise ValueError(f'{name}: reference hash differs')
        predictions_path = directory / ('responses.jsonl' if is_api else 'predictions.jsonl')
        rows = index_unique(read_rows(predictions_path), name)
        if rows.keys() != references.keys():
            raise ValueError(f'{name}: incomplete or mismatched sample IDs')
        if is_api and metrics['response_file_sha256'] != digest(predictions_path.read_bytes()):
            raise ValueError(f'{name}: response hash differs')
        outputs = {identifier: saved_entities(row) if is_api else row['predicted_entities']
                   for identifier, row in rows.items()}
        results[name] = score_outputs(references, outputs)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    results = evaluate_saved(score)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
