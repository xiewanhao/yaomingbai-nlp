"""Replace the homogeneous positive templates and add reviewed multi-section negatives."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import shutil

from yaomingbai.english_data import passages, read_jsonl, tags_for, write_jsonl


def annotated(parts):
    text = ''.join(word for _, word in parts)
    entities = []
    i = 0
    for kind, word in parts:
        if kind:
            entities.append(dict(start=i, end=i + len(word), text=word, label=kind))
        i += len(word)
    return dict(text=text, entities=entities, tags=tags_for(text, entities))


def templates():
    rng = random.Random(138)
    forms = [('two tablets', 'by mouth'), ('1 capsule', 'orally'), ('2 puffs', 'via inhalation'),
             ('1 drop', 'into the affected eye'), ('0.3 mg/kg', 'subcutaneously'),
             ('3 to 6 mg', 'intravenously'), ('12/18 mg', 'PO'), ('8 mg', 'by mouth')]
    for _ in range(700):
        dose, route = rng.choice(forms)
        d = ('DOSE', dose)
        r = ('ROUTE', route)
        f = ('FREQ', rng.choice(['BID', 'twice daily', 'each morning', 'at bedtime', 'every 8 hours']))
        t = ('DURATION', rng.choice(['5 days', 'two weeks', '3 months', '10 days']))
        space = ('', ' ')
        yield annotated(rng.choice([
            [('', 'Administer '), d, space, r, space, f, ('', ' for '), t, ('', '.')],
            [('', 'The recommended dose is '), d, space, r, space, f, ('', '.')],
            [('', 'If symptoms recur, give '), d, space, r, ('', '.')],
            [('', 'Continue treatment '), f, ('', ' for up to '), t, ('', '.')],
            [('', 'Administer '), d, space, r, ('', '; monitor vital signs daily.')],
        ]))


def main():
    base = Path('data/processed/english_v1')
    source = Path('data/processed/english_v2')
    output = Path('data/processed/english_v3')
    original = read_jsonl(base / 'train.jsonl')
    normalized = lambda text: ' '.join(text.casefold().split())
    seen = {normalized(r['text']) for split in ('train', 'validation', 'test')
            for r in read_jsonl(base / (split + '.jsonl'))}
    groups = {r['set_id']: r['group_id'] for r in original}
    rows = list(original)
    for row in read_jsonl(source / 'train.jsonl'):
        if row.get('label_quality') == 'synthetic_template' and (not row['entities'] or row['text'].startswith('In patients weighing')):
            rows.append(row)
            seen.add(normalized(row['text']))
    for row in templates():
        key = normalized(row['text'])
        if key not in seen:
            seen.add(key)
            rows.append(dict(row, id=f'v3-form-{len(rows)}', group_id='synthetic-training',
                             label_quality='synthetic_template'))
    catalog = read_jsonl(Path('data/raw/english_pilot/openfda_labels.jsonl'))
    # Locations of independently read four-class negatives, in the original training groups only.
    for section in ('contraindications', 'warnings_and_cautions', 'pregnancy', 'pediatric_use', 'use_in_specific_populations'):
        options = []
        for rec in catalog:
            if rec['set_id'] in groups:
                for j, block in enumerate(rec['sections'].get(section, [])):
                    for start, text in passages(block):
                        if 45 < len(text) < 180 and re.search(r'\d|once daily|orally|every|if |children|pregnan|should not', text, re.I):
                            options.append((rec, j, start, text))
        random.Random(166).shuffle(options)
        for rec, j, start, text in options[:7]:
            if normalized(text) in seen:
                continue
            seen.add(normalized(text))
            identifier = rec['set_id']
            rows.append(dict(annotated([('', text)]), id=f'{identifier}:{section}:{j}:{start}', section=section,
                             set_id=identifier, group_id=groups[identifier], source_url=rec['source_url'],
                             block_index=j, section_start=start, label_quality='assistant_reviewed_training'))
    output.mkdir()
    write_jsonl(output / 'train.jsonl', rows)
    for split in ('validation', 'test'):
        shutil.copyfile(base / (split + '.jsonl'), output / (split + '.jsonl'))
    manifest = json.loads((base / 'manifest.json').read_text())
    manifest['splits']['train'] = dict(rows=len(rows), groups=len({r['group_id'] for r in rows}),
        entities=dict(Counter(e['label'] for r in rows for e in r['entities'])),
        sha256=sha256((output / 'train.jsonl').read_bytes()).hexdigest())
    manifest['training_sources'] = dict(Counter(r['label_quality'] for r in rows))
    manifest['catalog_sha256'] = sha256(Path('data/raw/english_pilot/openfda_labels.jsonl').read_bytes()).hexdigest()
    assert manifest['catalog_sha256'] == manifest['source_sha256']
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    print(manifest['training_sources'])


if __name__ == '__main__':
    main()
