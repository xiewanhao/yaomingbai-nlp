"""Build the smaller V4 replay variant from the same frozen training pool."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil

from yaomingbai.english_data import read_jsonl, write_jsonl


def main():
    pool = Path('data/processed/english_v4')
    out = Path('data/processed/english_v4_replay')
    manifest = json.loads((pool / 'manifest.json').read_text(encoding='utf8'))
    rows = read_jsonl(pool / 'train.jsonl')
    original = [row for row in rows if row.get('label_quality') != 'silver_english_openfda_v4']
    priority = [row for row in rows if row.get('targeted')]
    other_route = [row for row in rows if row.get('label_quality') == 'silver_english_openfda_v4'
                   and not row.get('targeted') and any(e['label'] == 'ROUTE' for e in row['entities'])]
    rng = random.Random(911)
    added = priority + rng.sample(other_route, min(len(other_route), 96))
    replay = original + added
    out.mkdir(exist_ok=False)
    train_path = out / 'train.jsonl'
    write_jsonl(train_path, replay)
    for name in ('validation.jsonl', 'test.jsonl'):
        shutil.copyfile(pool / name, out / name)
    manifest['splits']['train'] = dict(rows=len(replay), groups=len({row['group_id'] for row in replay}),
        sha256=sha256(train_path.read_bytes()).hexdigest(),
        entities=dict(Counter(e['label'] for row in replay for e in row['entities'])))
    manifest['v4_replay'] = dict(new_rows=len(added), targeted_rows=len(priority),
        groups=len({row['group_id'] for row in added}), seed=911)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
    print(manifest['v4_replay'])


if __name__ == '__main__':
    main()
