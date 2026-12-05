"""Compare saved English checkpoints on held-out labels and MACCROBAT Dosage."""
import json
from collections import defaultdict
from pathlib import Path
import random

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from yaomingbai.english_context import enrich
from yaomingbai.english_data import TYPES, read_jsonl, tags_for
from yaomingbai.english_ner import extract
from yaomingbai.metrics import bio_to_entities, entity_metrics


def clinical_cases():
    seen = set()
    cases = []
    for row in read_jsonl(Path('data/raw/maccrobat_en/data.jsonl')):
        tokens = tuple(row['tokens'])
        if tokens in seen:
            continue
        seen.add(tokens)
        assert len(tokens) == len(row['tags'])
        starts = []
        offset = 0
        for token in tokens:
            starts.append(offset)
            offset += len(token) + 1
        text = ' '.join(tokens)
        entities = []
        for start, end, kind in bio_to_entities(row['tags']):
            if kind == 'Dosage':
                a, b = starts[start], starts[end - 1] + len(tokens[end - 1])
                entities.append(dict(start=a, end=b, label='DOSE', text=text[a:b]))
        cases.append(dict(text=text, entities=entities))
    return cases


def main():
    torch.set_num_threads(4)
    reviewed = json.loads(Path('data/curation/english_v2/reviewed.json').read_text(encoding='utf8'))
    seen = {' '.join(row['text'].casefold().split())
            for split in ('train', 'validation', 'test')
            for revision in ('english_v2', 'english_v3')
            for row in read_jsonl(Path('data/processed') / revision / (split + '.jsonl'))}
    exclusions = []
    unique = []
    for row in reviewed:
        normalized = ' '.join(row['text'].casefold().split())
        if normalized in seen:
            exclusions.append(dict(set_id=row['set_id'], section=row['section'], start=row['start']))
        else:
            unique.append(row)
            seen.add(normalized)
    reviewed = unique
    cases = clinical_cases()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    diagnostic = json.loads(Path('reports/english_v1/model_audit.json').read_text())['challenge']
    suites = [('reviewed', reviewed, TYPES), ('maccrobat', cases, ('DOSE',)),
              ('diagnostic', [dict(text=r['text'], entities=r['expected']) for r in diagnostic], TYPES)]
    counts = defaultdict(lambda: defaultdict(list))
    report = {}
    for version in ('rules', 'v1', 'v2', 'v3'):
        model = tokenizer = None
        if version != 'rules':
            path = Path('models/yaozhidao-english-' + version) / 'best'
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = AutoModelForTokenClassification.from_pretrained(path, local_files_only=True).to(device)
        for name, rows, kinds in suites:
            gold, plain, hybrid = [], [], []
            for row in rows:
                text = row['text']
                learned = extract(text, tokenizer, model, device)
                gold.append(tags_for(text, row['entities']))
                plain.append(tags_for(text, [e for e in learned if e['label'] in kinds]))
                if version in ('rules', 'v2', 'v3'):
                    enriched = enrich(text, learned)['entities']
                    hybrid.append(tags_for(text, [e for e in enriched if e['label'] in kinds]))
            results = report.setdefault(name, {})
            results[version] = entity_metrics(gold, plain, entity_types=kinds)
            if hybrid:
                results[version + '_context'] = entity_metrics(gold, hybrid, entity_types=kinds)
            if name == 'reviewed':
                for variant, predictions in [(version, plain), (version+'_context', hybrid)]:
                    for row, ref, pred in zip(rows, gold, predictions):
                        a, b = set(bio_to_entities(ref)), set(bio_to_entities(pred))
                        counts[variant][row['set_id']].append((2 * len(a & b), len(a) + len(b)))
    groups = sorted(counts['v1'])
    rng = random.Random(422)
    changes = []
    for _ in range(2000):
        sample = rng.choices(groups, k=len(groups))
        estimates = []
        for variant in ('v1', 'v2_context'):
            pairs = [pair for key in sample for pair in counts[variant][key]]
            numerator, denominator = map(sum, zip(*pairs))
            estimates.append(numerator / denominator if denominator else 0.)
        changes.append(estimates[1] - estimates[0])
    changes.sort()
    dest = Path('reports/english_v3/verification.json')
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(dict(suites=report, reviewed_groups=len(groups), excluded_exact_duplicates=exclusions,
        reviewed_bootstrap_delta_v2_context_vs_v1=[changes[49], changes[1949]]), indent=2), encoding='utf8')
    for name, results in report.items():
        print(name, {k: round(v['f1'], 4) for k, v in results.items()})


if __name__ == '__main__':
    main()
