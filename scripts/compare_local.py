"""Compare complete, paired predictions; bootstrap by source group, never select models."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from yaomingbai.metrics import bio_to_entities


def f1(counts):
    tp, fp, fn = counts
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0


def counts(row):
    g = set(bio_to_entities(row['gold_tags']))
    p = set(bio_to_entities(row['predicted_tags']))
    return [len(g & p), len(p - g), len(g - p)]


def load(folder):
    meta = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    rows = [json.loads(l) for l in (folder / 'predictions.jsonl').read_text(encoding='utf-8').splitlines() if l]
    indexed = {r['id']: r for r in rows}
    if len(indexed) != len(rows) or len(rows) != meta['sample_count']:
        raise ValueError('Incomplete or duplicate prediction records')
    return meta, indexed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a', type=Path, required=True)
    p.add_argument('--b', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=2000)
    args = p.parse_args()
    if args.bootstrap < 1:
        p.error('Bootstrap replicate count must be positive')
    if args.output.exists():
        p.error('Do not overwrite an existing comparison')
    a, ar = load(args.a)
    b, br = load(args.b)
    if not a.get('evaluation_settings') or not b.get('evaluation_settings'):
        raise ValueError('Explicit evaluation settings are required for a matched comparison')
    for key in ('device', 'batch_size', 'max_length', 'amp_dtype', 'float32_matmul_precision'):
        if a.get('evaluation_settings', {}).get(key) != b.get('evaluation_settings', {}).get(key):
            raise ValueError('Mismatched evaluation setting: ' + key)
    if a['input_sha256'] != b['input_sha256'] or a['labels_sha256'] != b['labels_sha256'] or ar.keys() != br.keys():
        raise ValueError('Models must use exactly the same inputs and labels')
    grouped = defaultdict(lambda: [[0, 0, 0], [0, 0, 0]])
    for identifier, row in ar.items():
        other = br[identifier]
        if row['text'] != other['text'] or row['gold_tags'] != other['gold_tags'] or row['group_id'] != other['group_id']:
            raise ValueError('Paired rows do not align')
        for i, item in enumerate([row, other]):
            c = counts(item)
            for j in range(3):
                grouped[row['group_id']][i][j] += c[j]
    clusters = list(grouped.values())
    for i, meta in enumerate([a, b]):
        total = [sum(group[i][j] for group in clusters) for j in range(3)]
        if abs(f1(total) - meta['metrics']['f1']) > 1e-12:
            raise ValueError('Stored F1 does not match the complete prediction records')
        for key, value in zip(('tp', 'fp', 'fn'), total):
            if meta['metrics'][key] != value:
                raise ValueError('Stored entity counts differ from prediction records')
    rng = random.Random(42)
    delta = []
    for _ in range(args.bootstrap):
        totals = [[0, 0, 0], [0, 0, 0]]
        for _ in clusters:
            sampled = clusters[rng.randrange(len(clusters))]
            for i in range(2):
                for j in range(3):
                    totals[i][j] += sampled[i][j]
        delta.append(f1(totals[0]) - f1(totals[1]))
    delta.sort()
    interval = [delta[int(.025 * (len(delta) - 1))], delta[int(.975 * (len(delta) - 1))]]
    result = {'model_a': a, 'model_b': b, 'difference_micro_f1': a['metrics']['f1'] - b['metrics']['f1'],
              'paired_source_group_bootstrap_95_percent_interval': interval, 'bootstrap_replicates': args.bootstrap,
              'source_groups': len(clusters), 'selection_performed': False,
              'scope': 'Preliminary silver-label agreement only. No Doubao/DeepSeek scores were produced by this comparison.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'difference_micro_f1': result['difference_micro_f1'], '95_percent_interval': interval}, ensure_ascii=False))


if __name__ == '__main__':
    main()
