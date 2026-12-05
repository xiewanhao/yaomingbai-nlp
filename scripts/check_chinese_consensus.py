"""Evaluate fixed two-out-of-three span voting. Gate test access on validation F1."""
from collections import Counter
import json
from pathlib import Path

from yaomingbai.external_eval import TYPES, digest, index_unique, read_rows
from yaomingbai.metrics import bio_to_entities, entity_metrics


def ensemble(split, folders):
    reference = Path('data/processed/v1') / (split + '.jsonl')
    rows = index_unique(read_rows(reference), split)
    predictions = []
    members = []
    for folder in folders:
        metrics = json.loads((folder/'metrics.json').read_text(encoding='utf8'))
        assert metrics['input_sha256'] == digest(reference.read_bytes())
        by_id = index_unique(read_rows(folder/'predictions.jsonl'), str(folder))
        assert rows.keys() == by_id.keys()
        predictions.append(by_id)
        members.append(dict(model_sha256=metrics['model_sha256'], micro_f1=metrics['metrics']['f1']))
    gold, predicted = [], []
    for identifier, row in rows.items():
        votes = Counter()
        for model in predictions:
            r = model[identifier]
            assert r['text'] == row['text'] and r['gold_tags'] == row['tags']
            votes.update(set(bio_to_entities(r['predicted_tags'])))
        tags = ['O'] * len(row['text'])
        for (a,b,t), count in votes.items():
            if count >= 2:
                assert all(tag == 'O' for tag in tags[a:b])
                tags[a:b] = ['B-'+t] + ['I-'+t]*(b-a-1)
        gold.append(row['tags'])
        predicted.append(tags)
    return dict(metrics=entity_metrics(gold,predicted,entity_types=TYPES), members=members)


def main():
    out = Path('reports/chinese_consensus')
    base = Path('reports/round2')
    validation = ensemble('validation', [base/'v1_validation_b8',out/'validation_crf',out/'validation_softmax'])
    f1 = validation['metrics']['f1']
    passed = f1 > max(m['micro_f1'] for m in validation['members'])
    result = dict(rule='At least two of three members agree on start, end and type.',
                  gate='Validation entity micro F1 strictly greater than every member.',passed=passed, validation=validation)
    if passed:
        result['test'] = ensemble('test',[base/'v1_test_matched_b8',base/'crf_test',base/'softmax_test'])
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('validation micro F1',f1,'passed',passed)
    if passed:
        print('test micro F1',result['test']['metrics']['f1'])


if __name__ == '__main__':
    main()
