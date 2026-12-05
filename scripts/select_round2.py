"""Freeze checkpoint choices using validation evidence only."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone

root = Path(__file__).resolve().parents[1]
protocol = json.loads((root / 'reports/round2/experiment_protocol.json').read_text(encoding='utf-8'))
old = root / 'models/yaomingbai-ner-v1'
new = root / 'models/yaomingbai-ner-v2-silver-dev-b8'
control = root / 'models/yaomingbai-softmax-round2-b8'
v1_validation = root / 'reports/round2/v1_validation_b8'
if not v1_validation.exists():
    subprocess.run([sys.executable, str(root / 'scripts/evaluate_checkpoint.py'),
                    '--model', str(old / 'best'), '--input', str(root / 'data/processed/v1/validation.jsonl'),
                    '--output', str(v1_validation), '--batch-size', '8',
                    '--expected-input-sha256', protocol['data_hashes']['validation']], check=True)
v1_reference = json.loads((v1_validation / 'metrics.json').read_text(encoding='utf-8'))
if v1_reference['input_sha256'] != protocol['data_hashes']['validation']:
    raise ValueError('Re-evaluated v1 validation data differs from protocol')
sources = []
for folder, kind in [(old, 'crf'), (new, 'crf'), (control, 'softmax')]:
    config = json.loads((folder / 'run_config.json').read_text(encoding='utf-8'))
    if config['dataset_sha256']['validation'] != protocol['data_hashes']['validation']:
        raise ValueError('Validation datasets differ')
    if folder != old:
        selection = json.loads((folder / 'validation_selection.json').read_text(encoding='utf-8'))
        if selection['test_file_read'] or selection['test_evaluation_count']:
            raise ValueError('Development run accessed the test set')
    history = json.loads((folder / 'history.json').read_text(encoding='utf-8'))
    best = max(history, key=lambda h: h['validation']['f1'])
    score = v1_reference['metrics']['f1'] if folder == old else best['validation']['f1']
    sources.append({'model': str((folder / 'best').resolve()), 'decoder': kind,
                    'validation_f1': score, 'evaluation_batch_size': 8, 'best_epoch': best['epoch'],
                    'model_sha256': hashlib.sha256((folder / 'best/model.pt').read_bytes()).hexdigest()})
winner = max([s for s in sources if s['decoder'] == 'crf'], key=lambda s: s['validation_f1'])
output = root / 'reports/round2/frozen_selection.json'
if output.exists():
    raise FileExistsError('Do not overwrite a frozen selection')
result = {'utc': datetime.now(timezone.utc).isoformat(), 'selection_basis': 'validation F1 only',
          'candidates': sources, 'selected_crf': winner,
          'best_local_by_validation': max(sources, key=lambda s: s['validation_f1']),
          'softmax_control': next(s for s in sources if s['decoder'] == 'softmax')}
output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False))
