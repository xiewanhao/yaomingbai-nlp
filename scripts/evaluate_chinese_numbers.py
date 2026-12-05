"""Compare sequences of numeric values within the same passage and entity type."""
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re
import unicodedata

from evaluate_chinese_content import evaluate_saved


FIELDS = ('DOSE', 'FREQ', 'DURATION')
DIGITS = dict(zip('零一二三四五六七八九', '0123456789')) | {'两': '2', '〇': '0'}
POWERS = {'十': 10, '百': 100, '千': 1000}
CHINESE = r'[零〇一二两三四五六七八九十百千]+'
NUMBER = r'(?:\d+(?:\.\d+)?|\.\d+)'
RANGE = r'[-~～—–至到]'


def chinese_number(match):
    whole, _, fraction = match.group().partition('点')
    if any(c in POWERS for c in whole):
        total = digit = 0
        for char in whole:
            if char in POWERS:
                total += (digit or 1) * POWERS[char]
                digit = 0
            else:
                digit = int(DIGITS[char])
        number = str(total + digit)
    else:
        number = ''.join(DIGITS[c] for c in whole)
    return number + ('.' + ''.join(DIGITS[c] for c in fraction) if fraction else '')


def values(field, text):
    text = re.sub(r'\s+', '', unicodedata.normalize('NFKC', text))
    text = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', text)
    # These words introduce a quantity without contributing a separate value.
    text = re.sub(r'一般|一共|一疗程|一个疗程', '', text)
    if field == 'DOSE':
        text = re.sub(r'(?<![\d.十百千])(?:一|1)次(?=[服用给量为约各:]*[0-9零一二两三四五六七八九十半.])', '', text)
    elif field == 'FREQ':
        text = re.sub(r'(?<![\d.十百千~至到\-])(?:一|1)(?:日|天|周|星期|个月|月)(?=.*次)', '', text)
    text = re.sub(CHINESE + r'(?:点[零〇一二两三四五六七八九]+)?', chinese_number, text)
    text = text.replace('半', '0.5')
    # A shared magnitude in “50~100万” applies to both endpoints.
    text = re.sub(rf'({NUMBER})({RANGE})({NUMBER})([万亿])', r'\1\4\2\3\4', text)
    scales = {'': 1, '万': 10000, '亿': 100000000}
    return tuple(Decimal(n) * scales[s] for n, s in re.findall(rf'({NUMBER})([万亿]?)', text))


def quantities(entities):
    counts = Counter()
    for entity in entities or []:
        if not isinstance(entity, dict) or entity.get('label') not in FIELDS:
            continue
        if isinstance(entity.get('text'), str):
            field = entity['label']
            numbers = values(field, entity['text'])
            if numbers:
                counts[field, numbers] += 1
    return counts


def score_numbers(references, predictions):
    reference, predicted, matched = Counter(), Counter(), Counter()
    positive = exact = 0
    for identifier, row in references.items():
        gold = quantities(row['entities'])
        answer = quantities(predictions[identifier])
        positive += bool(gold)
        exact += bool(gold) and gold == answer
        for counter, items in ((reference, gold), (predicted, answer), (matched, gold & answer)):
            for (field, _), count in items.items():
                counter[field] += count
    def summary(hit, expected, returned):
        return dict(matched=hit, reference=expected, predicted=returned,
                    target_hit_rate=hit / expected if expected else None,
                    precision=hit / returned if returned else None)
    return dict(samples=len(references), positive_samples=positive, exact_positive_samples=exact,
                exact_positive_rate=exact / positive,
                overall=summary(matched.total(), reference.total(), predicted.total()),
                fields={f: summary(matched[f], reference[f], predicted[f]) for f in FIELDS})


if __name__ == '__main__':
    result = evaluate_saved(score_numbers)
    path = Path('reports/api_runs/中文数值命中评测.json')
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
