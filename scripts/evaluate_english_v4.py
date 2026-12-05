"""Evaluate frozen English checkpoints on the original and reviewed holdouts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from check_english_generalization import clinical_cases
from prepare_english_v4 import key
from yaomingbai.english_context import enrich
from yaomingbai.english_data import TYPES, read_jsonl, tags_for, write_jsonl
from yaomingbai.english_ner import evaluate, extract
from yaomingbai.metrics import entity_metrics


EQUIVALENT = {
    'ROUTE': {'po': 'orally', 'oral': 'orally', 'by mouth': 'orally', 'oral administration': 'orally',
              'iv': 'intravenously', 'im': 'intramuscularly'},
    'FREQ': {'bid': 'twice daily', 'twice a day': 'twice daily', 'tid': 'three times daily',
             'three times a day': 'three times daily', '3 times daily': 'three times daily',
             'once a day': 'once daily', 'qid': 'four times daily', '4 times daily': 'four times daily',
             '2 times daily': 'twice daily'},
}


def content_key(entity):
    kind = entity['label']
    value = unicodedata.normalize('NFKC', entity['text']).casefold()
    value = ' '.join(value.split())
    if kind in {'DOSE', 'DURATION'}:
        value = re.sub(r'(?<=\d)\s*(?:–|—|-|\bto\b)\s*(?=\d)', '~', value)
        value = re.sub(r'(?<=\d)[\s-]+(?=[a-zμ])', '', value)
        value = re.sub(r'\s*/\s*', '/', value)
    return kind, EQUIVALENT.get(kind, {}).get(value, value)


def content_score(rows, predictions):
    matched = truth_count = prediction_count = complete = 0
    for row, found in zip(rows, predictions, strict=True):
        reference = Counter(map(content_key, row['entities']))
        candidates = Counter(map(content_key, found))
        matched += (reference & candidates).total()
        truth_count += reference.total()
        prediction_count += candidates.total()
        complete += reference == candidates
    return dict(matched=matched, reference=truth_count, predicted=prediction_count, complete=complete,
                f1=2 * matched / (truth_count + prediction_count) if truth_count + prediction_count else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('reports/english_v4'))
    parser.add_argument('--versions', nargs='+', default=['rules', 'v2', 'v4', 'v4-replay'])
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = args.out
    out.mkdir(exist_ok=False)
    base = Path('data/processed/english_v2')
    train = read_jsonl(Path('data/processed/english_v4/train.jsonl'))
    previous = json.loads(Path('data/curation/english_v2/reviewed.json').read_text(encoding='utf8'))
    older = {key(r['text']) for split in ('train', 'validation', 'test')
             for r in read_jsonl(base / f'{split}.jsonl')}
    older.update(key(r['text']) for r in read_jsonl(Path('data/processed/english_v3/train.jsonl')))
    earlier_review = [row for row in previous if key(row['text']) not in older]
    ref_file = Path('data/curation/english_v4/reviewed.jsonl')
    new_review = read_jsonl(ref_file)
    training_keys = {key(row['text']) for row in train}
    assert not training_keys.intersection(key(row['text']) for row in earlier_review + new_review)
    training_groups = {row['group_id'] for row in train}
    assert not training_groups.intersection(row['group_id'] for row in new_review)
    original_test = read_jsonl(base / 'test.jsonl')
    suites = {'earlier_review': (earlier_review, TYPES), 'new_review': (new_review, TYPES),
              'maccrobat': (clinical_cases(), ('DOSE',))}
    results = {'review_sha256': sha256(ref_file.read_bytes()).hexdigest(), 'device': device, 'models': {}}
    for version in args.versions:
        tokenizer = model = None
        metrics = results['models'][version] = {}
        if version != 'rules':
            path = Path('models') / f'yaozhidao-english-{version}' / 'best'
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = AutoModelForTokenClassification.from_pretrained(path, local_files_only=True).to(device)
            metrics['silver'] = evaluate(model, tokenizer, original_test, device, 16)
        for name, (rows, labels) in suites.items():
            actual = [row['entities'] for row in rows]
            plain = [extract(row['text'], tokenizer, model, device) if model is not None else
                     extract(row['text']) for row in rows]
            hybrid = [enrich(row['text'], spans)['entities'] for row, spans in zip(rows, plain)]
            for variant, output in (('plain', plain), ('context', hybrid)):
                filtered = [[entity for entity in found if entity['label'] in labels] for found in output]
                gold = [tags_for(row['text'], found) for row, found in zip(rows, actual)]
                tags = [tags_for(row['text'], found) for row, found in zip(rows, filtered)]
                metrics[f'{name}_{variant}'] = dict(strict=entity_metrics(gold, tags, entity_types=labels),
                                                  content=content_score(rows, filtered))
                if name == 'new_review':
                    write_jsonl(out / f'{version}_{variant}_new_review.jsonl',
                                [dict(row, predicted_entities=found) for row, found in zip(rows, filtered)])
        print(version, {name: round(value.get('strict', value)['f1'], 4) for name, value in metrics.items()},
              flush=True)
    (out / 'metrics.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
