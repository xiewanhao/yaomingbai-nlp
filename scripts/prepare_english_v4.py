"""Add silver training spans from newer openFDA labels and reserve new ingredients for review."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import shutil

from yaomingbai.english_context import ACTION, enrich, make_span
from yaomingbai.english_data import DOSAGE, groups_for, passages, read_jsonl, tags_for, weak_entities, write_jsonl


NEW_ROUTE = re.compile(
    r'\b(?:by\s+oral\s+inhalation|by\s+nebulization|via\s+(?:a\s+)?nebulizer|'
    r'(?:into|in)\s+(?:each|the\s+affected)\s+eye(?:\(s\)|s\b|\b)|'
    r'(?:into|in)\s+(?:each|the\s+affected)\s+nostril(?:\(s\)|s\b|\b)|'
    r'to\s+the\s+affected(?:\s+and\s+surrounding)?\s+(?:skin\s+)?areas?\b|'
    r'by\s+(?:subcutaneous|intramuscular|intravenous)\s+injection|'
    r'for\s+(?:oral|ophthalmic|topical|intranasal|inhalation)\s+use\b)', re.I)
NEW_DOSE = re.compile(
    r'\b(?:(?:one|two|three|four|[0-9]+)\s+(?:pump\s+actuations?|inhalations?|sprays?)\b|'
    r'a thin (?:film|layer)\b)', re.I)
ROUTE_HINT = re.compile(r'\b(?:eye|eye\(s\)|nostril|skin|inhalation|nebuliz\w+|sprays?|pump)\b', re.I)
NEGATED = re.compile(r'\b(?:not|never|avoid|without)\b', re.I)
NON_ADMIN = re.compile(r'\b(?:supplied|contains?|strength|shelf life|store|monitor\w*)\b', re.I)
RANDOM_SEED = 911


def key(text):
    return ' '.join(re.findall(r'\w+|[^\w\s]', text.casefold()))


def silver(text):
    found = enrich(text, weak_entities(text))['entities']
    additions = []
    for kind, pattern in (('ROUTE', NEW_ROUTE), ('DOSE', NEW_DOSE)):
        for match in pattern.finditer(text):
            prefix = re.split(r'[;!?]|(?<!\d)\.(?!\d)', text[:match.start()])[-1]
            if NEGATED.search(prefix) or NON_ADMIN.search(prefix):
                continue
            if kind == 'DOSE' and not (ACTION.search(prefix) or re.search(r'\bapply\b', prefix, re.I)):
                continue
            start, end = match.span()
            if kind == 'ROUTE' and match[0].lower().startswith('for '):
                start += 4
                end -= 4
            additions.append(make_span(text, start, end, kind))
    entities = additions.copy()
    for item in found:
        if all(item['end'] <= e['start'] or item['start'] >= e['end'] for e in entities):
            entities.append(item)
    return sorted(entities, key=lambda e: e['start']), bool(additions)


def main():
    source = Path('data/raw/english_v4/openfda_labels.jsonl')
    base = Path('data/processed/english_v2')
    output = Path('data/processed/english_v4')
    old = {split: read_jsonl(base / f'{split}.jsonl') for split in ('train', 'validation', 'test')}
    reviewed = json.loads(Path('data/curation/english_v2/reviewed.json').read_text(encoding='utf8'))
    unseen = {row['set_id']: dict(row, generic_names=[]) for row in reviewed}
    original = {row['set_id']: row for row in read_jsonl(Path('data/raw/english_pilot/openfda_labels.jsonl'))}
    fresh = {row['set_id']: row for row in read_jsonl(source)}
    catalog = fresh | unseen | original
    groups = groups_for(catalog.values())
    known_groups = {groups[identifier] for identifier in original.keys() | unseen.keys()}
    keep = {groups[identifier] for identifier in fresh if groups[identifier] not in known_groups
            and fresh[identifier]['ingredients']}
    randomizer = random.Random(RANDOM_SEED)
    available_groups = sorted(keep)
    randomizer.shuffle(available_groups)
    heldout = set(available_groups[:min(45, max(10, len(available_groups) // 5))])
    seen = {key(row['text']) for rows in old.values() for row in rows}
    seen.update(key(row['text']) for row in reviewed)
    seen.update(key(row['text']) for row in read_jsonl(Path('data/processed/english_v3/train.jsonl')))
    claimed = set()
    candidates = defaultdict(list)
    train_rows = defaultdict(list)
    for identifier, doc in fresh.items():
        group = groups[identifier]
        if group not in keep or not doc['ingredients']:
            continue
        for block, content in enumerate(doc['sections'][DOSAGE]):
            for start, text in passages(content, limit=280):
                normalized = key(text)
                if not 18 <= len(text) <= 280 or normalized in seen or normalized in claimed:
                    continue
                row = dict(id=f'v4:{identifier}:{block}:{start}', set_id=identifier, group_id=group,
                           source_url=doc['source_url'], ingredients=doc['ingredients'], block_index=block,
                           section_start=start, section=DOSAGE, text=text)
                if group in heldout:
                    if ROUTE_HINT.search(text) or re.search(r'\d|daily', text, re.I):
                        candidates[group].append(row)
                else:
                    entities, targeted = silver(text)
                    if entities and (targeted or any(e['label'] in {'DOSE', 'ROUTE'} for e in entities)):
                        train_rows[group].append((targeted, row, entities))
    audit = []
    for group in sorted(candidates):
        entries = candidates[group]
        randomizer.shuffle(entries)
        entries.sort(key=lambda row: bool(ROUTE_HINT.search(row['text'])), reverse=True)
        for row in entries[:2]:
            if key(row['text']) not in claimed:
                audit.append(row)
                claimed.add(key(row['text']))
    # First reserve all candidate texts from held-out ingredients, including unsampled variants.
    claimed.update(key(row['text']) for entries in candidates.values() for row in entries)
    additions = []
    for group in sorted(train_rows):
        entries = train_rows[group]
        randomizer.shuffle(entries)
        entries.sort(key=lambda data: data[0], reverse=True)
        accepted = 0
        for targeted, row, entities in entries:
            normalized = key(row['text'])
            if normalized in claimed:
                continue
            additions.append(dict(row, entities=entities, tags=tags_for(row['text'], entities),
                                  label_quality='silver_english_openfda_v4', targeted=targeted))
            claimed.add(normalized)
            accepted += 1
            if accepted == 6:
                break
    if not additions or len(audit) < 10:
        raise ValueError('Need new training data and ingredient-disjoint review candidates')
    assert not ({row['group_id'] for row in additions} & heldout)
    output.mkdir(exist_ok=False)
    train = old['train'] + additions
    path = output / 'train.jsonl'
    write_jsonl(path, train)
    write_jsonl(output / 'review_candidates.jsonl', audit)
    manifest = json.loads((base / 'manifest.json').read_text(encoding='utf8'))
    for split in ('validation', 'test'):
        shutil.copyfile(base / f'{split}.jsonl', output / f'{split}.jsonl')
    manifest['splits']['train'] = dict(rows=len(train), groups=len({x['group_id'] for x in train}),
        sha256=sha256(path.read_bytes()).hexdigest(), entities=dict(Counter(e['label'] for row in train for e in row['entities'])))
    manifest['v4'] = dict(catalog_sha256=sha256(source.read_bytes()).hexdigest(), seed=RANDOM_SEED,
        new_rows=len(additions), new_drug_groups=len({x['group_id'] for x in additions}),
        new_entities=dict(Counter(e['label'] for row in additions for e in row['entities'])),
        new_targeted_rows=sum(x['targeted'] for x in additions), heldout_candidates=len(audit),
        heldout_groups=len(candidates), grouping='Normalized ingredient/generic connected components; exact normalized text exclusion')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
    print(json.dumps(manifest['v4']))


if __name__ == '__main__':
    main()
