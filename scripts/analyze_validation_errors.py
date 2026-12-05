"""Describe disagreements on validation silver, never assert clinical truth."""
from collections import Counter
import json
from pathlib import Path
from yaomingbai.metrics import bio_to_entities

root = Path(__file__).resolve().parents[1]
folder = root / 'reports/round2/v1_validation_cpu_diagnostic'
meta = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
reference = {r['id']: r for r in (json.loads(l) for l in (root / 'data/processed/v1/validation.jsonl').read_text(encoding='utf-8').splitlines())}
counts = Counter()
cases = []
for line in (folder / 'predictions.jsonl').read_text(encoding='utf-8').splitlines():
    row = json.loads(line)
    source = reference[row['id']]
    if source['text'] != row['text'] or source['tags'] != row['gold_tags']:
        raise ValueError('Diagnostic predictions no longer match validation source')
    gold = set(bio_to_entities(row['gold_tags']))
    predicted = set(bio_to_entities(row['predicted_tags']))
    if gold == predicted:
        continue
    fp, fn = sorted(predicted - gold), sorted(gold - predicted)
    for a, b, label in fp:
        if any(label == g[2] and a < g[1] and g[0] < b for g in gold):
            counts['overlapping_same_type_boundary_disagreement'] += 1
        elif any(a == g[0] and b == g[1] and label != g[2] for g in gold):
            counts['same_boundary_different_type'] += 1
        else:
            counts['other_extra_span_relative_to_silver'] += 1
    for _, _, label in fn:
        counts['missing_relative_to_silver:' + label] += 1
    def spans(items):
        return [{'start': a, 'end': b, 'label': label, 'text': row['text'][a:b]} for a, b, label in items]
    cases.append({'id': row['id'], 'field': source['field'], 'source_url': source['source_url'],
                  'text': row['text'], 'extra_relative_to_silver': spans(fp),
                  'missing_relative_to_silver': spans(fn)})
result = {'source_evaluation': meta, 'disagreement_sentence_count': len(cases),
          'categories': dict(counts), 'cases': cases,
          'purpose': 'Training/validation diagnosis only; CPU FP32 results are not used as a matched GPU benchmark.',
          'limitation': 'References are silver. Differences can reflect model errors or rule omissions; no human adjudication performed.'}
target = root / 'reports/round2/validation_disagreements.json'
if target.exists():
    raise FileExistsError('Preserve the prior diagnostic')
target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'disagreement_sentences': len(cases), 'categories': dict(counts)}, ensure_ascii=False))
