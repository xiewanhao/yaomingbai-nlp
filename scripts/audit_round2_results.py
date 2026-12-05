"""Independent raw-span/count audit of the COMPLETE local preliminary test."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / 'reports/round2'
protocol = json.loads((out / 'experiment_protocol.json').read_text(encoding='utf-8'))
selection = json.loads((out / 'frozen_selection.json').read_text(encoding='utf-8'))
source_path = root / 'data/processed/v1/test.jsonl'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(source_path) == protocol['data_hashes']['test']
source_rows = [json.loads(l) for l in source_path.read_text(encoding='utf-8').splitlines()]
source = {r['id']: r for r in source_rows}
assert len(source) == len(source_rows) == 3600
types = ('DOSE', 'FREQ', 'ROUTE', 'DURATION', 'POP', 'COND', 'MODAL')


def scores(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.
    r = tp / (tp + fn) if tp + fn else 0.
    f = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.
    return p, r, f


audits = []
for name in ('crf_test', 'softmax_test', 'v1_test_matched_b8'):
    folder = out / name
    if name == 'v1_test_matched_b8' and not folder.exists():
        assert selection['selected_crf']['model_sha256'] == selection['candidates'][0]['model_sha256']
        folder = out / 'crf_test'
    meta = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    predictions = [json.loads(l) for l in (folder / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(predictions) == meta['sample_count'] == 3600
    assert {r['id'] for r in predictions} == source.keys()
    assert len({r['id'] for r in predictions}) == len(predictions)
    assert meta['input_sha256'] == protocol['data_hashes']['test']
    assert sha(Path(meta['model']) / 'model.pt') == meta['model_sha256']
    assert meta['created_at_utc'] >= selection['utc']
    settings = meta['evaluation_settings']
    assert settings['device'] == 'cuda' and settings['batch_size'] == 8
    assert settings['amp_dtype'] == 'torch.bfloat16' and settings['max_length'] == 256
    assert settings['float32_matmul_precision'] == 'high'
    tp, fp, fn = Counter(), Counter(), Counter()
    characters = correct_characters = exact_sentences = 0
    for row in predictions:
        ref = source[row['id']]
        assert row['text'] == ref['text'] and row['gold_tags'] == ref['tags']
        assert len(row['predicted_tags']) == len(ref['text'])
        g = {(e['start'], e['end'], e['label']) for e in ref['entities']}
        p = set()
        end = 0
        for e in row['predicted_entities']:
            assert e['label'] in types
            assert end <= e['start'] < e['end'] <= len(ref['text'])
            assert e['text'] == ref['text'][e['start']:e['end']]
            p.add((e['start'], e['end'], e['label']))
            end = e['end']
        assert len(p) == len(row['predicted_entities'])
        tp.update(e[2] for e in g & p)
        fp.update(e[2] for e in p - g)
        fn.update(e[2] for e in g - p)
        characters += len(ref['text'])
        correct_characters += sum(a == b for a, b in zip(ref['tags'], row['predicted_tags']))
        exact_sentences += ref['tags'] == row['predicted_tags']
    p, r, f = scores(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    macro = sum(scores(tp[k], fp[k], fn[k])[2] for k in types) / len(types)
    independently_calculated = {'precision': p, 'recall': r, 'f1': f, 'macro_f1': macro,
                                'token_accuracy': correct_characters / characters,
                                'sentence_exact_match': exact_sentences / 3600}
    for key, value in independently_calculated.items():
        assert abs(meta['metrics'][key] - value) < 1e-12, (name, key)
    for key, value in [('tp', sum(tp.values())), ('fp', sum(fp.values())), ('fn', sum(fn.values()))]:
        assert meta['metrics'][key] == value
    audits.append({'name': name, 'samples': 3600, 'coverage': 1.0,
                   'model_sha256': meta['model_sha256'], 'metrics': independently_calculated})
assert (out / 'LOCAL_RESULTS.txt').is_file()
result = {'utc': datetime.now(timezone.utc).isoformat(), 'status': 'LOCAL_PRELIMINARY_EVALUATION_VERIFIED',
          'input_sha256': protocol['data_hashes']['test'], 'audits': audits,
          'best_local_by_validation': selection['best_local_by_validation'],
          'report_sha256': sha(out / 'LOCAL_RESULTS.txt'),
          'full_user_goal_complete': False,
          'pending': ['Real Doubao/DeepSeek predictions and matched comparison',
                      'Human-reviewed independent references before genuine-generalization claims'],
          'scope': 'Recomputed from original reference spans and complete predictions. Silver agreement only, not clinical accuracy.'}
target = out / 'result_audit.json'
if target.exists():
    raise FileExistsError('Preserve an existing audit')
target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False))
