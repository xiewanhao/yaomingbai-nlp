"""Prepare English medication instruction spans from a saved openFDA snapshot."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re

TYPES = ('DOSE', 'FREQ', 'ROUTE', 'DURATION')
LABELS = ['O'] + [f'{prefix}-{kind}' for kind in TYPES for prefix in ('B', 'I')]
DOSAGE = 'dosage_and_administration'
NUM = r'\d+(?:\.\d+)?'
COUNT = r'(?:\d+|one|two|three|four|five|six|seven|eight|twelve|twenty[- ]four)'
PATTERNS = {
    'FREQ': re.compile(rf'\b(?:once|twice|{COUNT}\s+times)\s+(?:daily|weekly|monthly|(?:a|per)\s+(?:day|week|month))\b|'
                       rf'\bevery\s+{COUNT}(?:\s*[-–]\s*{COUNT})?\s+(?:hours?|days?|weeks?|months?)\b|\b(?:daily|weekly|monthly|at bedtime)\b', re.I),
    'ROUTE': re.compile(r'\b(?:orally|by mouth|intravenously|intramuscularly|subcutaneously|topically|'
                        r'per rectum|via inhalation|intravenous infusion|intramuscular injection|subcutaneous injection)\b', re.I),
    'DURATION': re.compile(rf'\bfor\s+(?:(?:at least|up to)\s+)?({COUNT}(?:\s*[-–]\s*{COUNT})?\s+(?:days?|weeks?|months?))\b', re.I),
    'DOSE': re.compile(rf'(?<![\w.]){NUM}(?:\s*(?:[-–]|to)\s*{NUM})?\s*'
                       r'(?:mcg|µg|mg|g|mL|units?|tablets?|capsules?|drops?|puffs?)\b(?:\s*/\s*kg\b)?', re.I),
}
DOSE_CONTEXT = re.compile(r'\b(?:dose|dosage|take|give|administer|receive|increase|reduce|titrate|initial|starting|maximum)\b', re.I)
BREAK = re.compile(r'(?<=[.!?])\s+(?=[A-Z])|[\r\n]+')


def passages(text, limit=380):
    """Yield exact text slices and offsets, using sentence then whitespace breaks."""
    start = 0
    for stop in [*(match.start() for match in BREAK.finditer(text)), len(text)]:
        while start < stop:
            while start < stop and text[start].isspace():
                start += 1
            end = min(stop, start + limit)
            if end < stop:
                space = text.rfind(' ', start + limit // 2, end)
                if space > start:
                    end = space
            segment = text[start:end].rstrip()
            if segment:
                yield start, segment
            start = end


def weak_entities(text):
    entities = []
    for kind, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            start, end = match.span(1 if kind == 'DURATION' else 0)
            if kind == 'DOSE':
                before, after = text[max(0, start - 45):start], text[end:end + 42]
                if re.match(r'\s*/\s*(?:m[lL]|[gG]|tablet)', after) or re.search(r'\b(?:strength|contains|supplied as)\b', before, re.I):
                    continue
                if not (DOSE_CONTEXT.search(before) or PATTERNS['FREQ'].search(after) or PATTERNS['ROUTE'].search(after)):
                    continue
            if any(start < item['end'] and end > item['start'] for item in entities):
                continue
            entities.append({'start': start, 'end': end, 'label': kind, 'text': text[start:end]})
    return sorted(entities, key=lambda item: item['start'])


def tags_for(text, entities):
    tags = ['O'] * len(text)
    for item in entities:
        start, end, kind = item['start'], item['end'], item['label']
        tags[start:end] = [f'B-{kind}'] + [f'I-{kind}'] * (end - start - 1)
    return tags


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def write_jsonl(path, rows):
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def groups_for(labels):
    """Connected components by exact normalized ingredient or generic names."""
    components = {row['set_id']: row['set_id'] for row in labels}
    owner = {}

    def root(key):
        while components[key] != key:
            key = components[key]
        return key

    for row in labels:
        key = row['set_id']
        for name in row['ingredients'] + row['generic_names']:
            normalized = ' '.join(name.casefold().split())
            if normalized:
                components[root(key)] = root(owner.setdefault(normalized, key))
    return {key: root(key) for key in components}


def prepare(source, output):
    labels = read_jsonl(source)
    groups = groups_for(labels)
    ordered = sorted(set(groups.values()))
    random.Random(42).shuffle(ordered)
    boundary = len(ordered) * 7 // 10
    midpoint = boundary + (len(ordered) - boundary) // 2
    split_groups = {'train': ordered[:boundary], 'validation': ordered[boundary:midpoint], 'test': ordered[midpoint:]}
    rows_by_split = {split: [] for split in split_groups}
    candidates = []
    seen = set()
    by_group = {group: split for split, members in split_groups.items() for group in members}
    for label in labels:
        identifier = label['set_id']
        group = groups[identifier]
        split = by_group[group]
        for block_index, block in enumerate(label['sections'][DOSAGE]):
            for start, text in passages(block):
                normalized = ' '.join(text.casefold().split())
                if normalized in seen or len(normalized) < 16 or not re.search(r'[a-zA-Z]{2}', text):
                    continue
                seen.add(normalized)
                row = {'id': f'{identifier}:{block_index}:{start}', 'set_id': identifier,
                       'group_id': group, 'source_url': label['source_url'], 'section': DOSAGE,
                       'block_index': block_index, 'section_start': start, 'text': text}
                entities = weak_entities(text)
                rows_by_split[split].append(dict(row, tags=tags_for(text, entities), entities=entities,
                                                label_quality='silver_english_rules_v1'))
                if split == 'test':
                    candidates.append(dict(row, entities=None, label_quality='unannotated'))
    output.mkdir(parents=True)
    manifest = {'source_sha256': sha256(source.read_bytes()).hexdigest(), 'seed': 42,
                'label_quality': 'silver_english_rules_v1', 'labels': LABELS, 'splits': {},
                'grouping': 'Connected components of exact normalized ingredient or generic names. Exact normalized duplicate passages removed across splits. Unlisted aliases and semantic near duplicates may remain.'}
    for split, rows in rows_by_split.items():
        path = output / f'{split}.jsonl'
        write_jsonl(path, rows)
        manifest['splits'][split] = {'rows': len(rows), 'groups': len(split_groups[split]),
                                    'sha256': sha256(path.read_bytes()).hexdigest(),
                                    'entities': dict(Counter(e['label'] for r in rows for e in r['entities']))}
    write_jsonl(output / 'test_review_unannotated.jsonl', candidates)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/raw/english_pilot/openfda_labels.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('data/processed/english_v1'))
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), indent=2))
