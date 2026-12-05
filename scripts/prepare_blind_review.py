"""Reserve unseen-source review candidates WITHOUT model or rule entity labels."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prepare', root / 'scripts/prepare_data.py')
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)
output = root / 'data/curation/blind_review_round2'
if output.exists():
    raise FileExistsError('Do not replace a frozen blind annotation batch')
old = json.loads((root / 'data/processed/v1/document_groups.json').read_text(encoding='utf-8'))
old_families = {r['family'] for r in old}
docs, stats = prep.read_documents(root / 'data/raw/mnbvc/medical_20250624.jsonl.gz', 1000000, 42)
prep.assign_groups(docs, 42)
seen_groups = {d['group_id'] for d in docs if d['family'] in old_families}
candidates = [d for d in docs if d['family'] not in old_families and d['group_id'] not in seen_groups]
existing = set()
near = prep.NearIndex()
for split in ('train', 'validation', 'test'):
    for line in (root / f'data/processed/v1/{split}.jsonl').read_text(encoding='utf-8').splitlines():
        value = prep.normalized(json.loads(line)['text'])
        existing.add(value)
        if len(value) >= 30:
            near.add(prep.simhash(value), len(existing))
rows = []
used_docs = set()
for d in candidates:
    if len(used_docs) >= 30:
        break
    for field in ('dosage', 'warnings'):
        source_text = d['fields'].get(field, '')
        for match in re.finditer(r'[^。；;\n]+[。；;]?', source_text):
            value = match.group().strip()
            n = prep.normalized(value)
            if not 15 <= len(value) <= 200 or n in existing:
                continue
            if len(n) >= 30 and any(near.candidates(prep.simhash(n))):
                continue
            rows.append({'id': f"blind:{d['doc_id']}:{field}:{match.start()}",
                         'doc_id': d['doc_id'], 'drug_name': d['drug_name'], 'family': d['family'],
                         'group_id': d['group_id'], 'source_url': d['source_url'], 'field': field,
                         'text': value, 'source_field_context': source_text,
                         'entities': None, 'tags': None, 'annotation_status': 'unreviewed',
                         'label_quality': 'unannotated', 'used_in_training': False})
            used_docs.add(d['doc_id'])
            existing.add(n)
            break
output.mkdir(parents=True)
target = output / 'review_candidates.jsonl'
target.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
manifest = {'utc': datetime.now(timezone.utc).isoformat(), 'source_statistics': stats,
            'unseen_family_and_content_group_candidates': len(candidates),
            'review_documents': len(used_docs), 'review_samples': len(rows),
            'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
            'status': 'Unannotated review candidates, NOT gold and NOT an evaluated benchmark',
            'blinding': 'No predictions or rule-generated entity spans supplied',
            'isolation': 'Excluded v1 selected families and all merged full-document content groups containing them; normalized exact and defined SimHash fragment matches filtered',
            'limitations': ['Source facts require checking; grouping does not establish chemical synonym equivalence.', 'Human annotation, adjudication and freezing are required before use as gold.', 'This batch is reserved for review, not added to current training.']}
(output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(manifest, ensure_ascii=False))
