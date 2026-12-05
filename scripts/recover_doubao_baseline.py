"""Supplement the first-pass benchmark only where Ark explicitly rejected inference."""
import argparse
from collections import Counter
from pathlib import Path
import json
import shutil

from yaomingbai import api_benchmark as api
from yaomingbai.external_eval import digest, index_unique, read_rows


def write_rows(path, rows):
    with path.open('w', encoding='utf8', newline='\n') as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')


def unavailable(attempt):
    return (attempt.get('http_status') == 404 and
            json.loads(attempt['raw_http_response']).get('error', {}).get('code') == 'ModelNotOpen')


def cost_units(attempt, maximum):
    # Units of 1e-7 CNY. Use standard, uncached prices, with no free allowance.
    usage = attempt.get('usage') or {}
    if 'prompt_tokens' in usage and 'completion_tokens' in usage:
        return usage['prompt_tokens'] * 8 + usage['completion_tokens'] * 27
    return 0 if unavailable(attempt) else maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('primary', type=Path)
    parser.add_argument('--other-paid-runs', type=Path, nargs='*', required=True)
    opts = parser.parse_args()
    root = opts.primary
    bundle = Path('data/benchmarks/round2_silver')
    manifest, inputs, prompt = api.load_bundle(bundle)
    meta = json.loads((root / 'run_metadata.json').read_text(encoding='utf8'))
    config = meta['config']
    assert meta['full_coverage'] and config['model_id'] == 'doubao-seed-2-1-lite-260915'
    assert config['inputs_sha256'] == manifest['inputs_sha256'] and config['prompt_sha256'] == manifest['prompt_sha256']
    assert config['inference_mode'] == 'disabled' and config['sampling']['max_tokens'] == 2048
    rows = index_unique(read_rows(root / 'responses.jsonl'), 'primary responses')
    assert set(rows) == {x['id'] for x in inputs}
    attempts = read_rows(root / 'attempts.jsonl')
    allowed = {a['id'] for a in attempts if unavailable(a) and rows[a['id']]['status'] == 'error'}
    out = root / 'after_activation_recovery'
    out.mkdir(exist_ok=False)
    max_input = max(len(prompt.encode()) + len(x['text'].encode()) + 512 for x in inputs)
    per_attempt = max_input * 8 + 2048 * 27
    used = sum(cost_units(a, per_attempt) for a in attempts)
    for prev in opts.other_paid_runs:
        used += sum(cost_units(a, per_attempt) for a in read_rows(prev / 'attempts.jsonl'))
    calls = Counter()
    batches = []
    # Success is defined by HTTP and completion envelope, independent of content.
    while allowed:
        capacity = (50_000_000 - used) // (per_attempt * config['max_attempts'])
        if capacity <= 0:
            break
        queued = sorted((x for x in inputs if x['id'] in allowed), key=lambda x: calls[x['id']])
        selected = queued[:min(capacity, 48)]
        batch = out / ('batch_%03d' % (len(batches) + 1))
        batch.mkdir()
        write_rows(batch / 'inputs.jsonl', selected)
        shutil.copyfile(bundle / 'system_prompt.txt', batch / 'system_prompt.txt')
        api.save(batch / 'manifest.json', dict(manifest, sample_count=len(selected),
                 inputs_sha256=digest((batch / 'inputs.jsonl').read_bytes())))
        run_dir = batch / 'run'
        args = argparse.Namespace(bundle=batch, output=run_dir, provider='doubao', model=config['model_id'],
            temperature=config['sampling']['temperature'], max_tokens=2048, thinking=config['inference_mode'],
            timeout=config['timeout_seconds'], max_attempts=config['max_attempts'], interval=config['interval_seconds'],
            limit=len(selected), dry_run=False, resume=False, workers=min(16, len(selected)))
        api.run(args)
        extra = read_rows(run_dir / 'attempts.jsonl')
        batches.append(str(batch.relative_to(out)))
        attempts.extend(extra)
        used += sum(cost_units(a, per_attempt) for a in extra)
        for a in extra:
            calls[a['id']] += 1
        received = read_rows(run_dir / 'responses.jsonl')
        for r in received:
            ident = r['id']
            if r['status'] == 'ok':
                r['attempts'] = rows[ident]['attempts'] + calls[ident]
                rows[ident] = r
                allowed.discard(ident)
            elif calls[ident] >= 6 or not all(unavailable(a) for a in extra if a['id'] == ident):
                allowed.discard(ident)
        if not any(r['status'] == 'ok' for r in received):
            break
    write_rows(out / 'responses.jsonl', (rows[x['id']] for x in inputs))
    write_rows(out / 'attempts.jsonl', attempts)
    api.save(out / 'run_metadata.json', dict(meta, finished_at_utc=api.now(),
        error_count=sum(r['status'] != 'ok' for r in rows.values()), recovery_batches=batches,
        primary_response_sha256=digest((root / 'responses.jsonl').read_bytes()),
        recovery_policy='Supplement only after ModelNotOpen. Keep first successful completion including malformed output.',
        cost_including_preflight_cny=used / 10_000_000))
    print(f'Recovery HTTP attempts: {sum(calls.values())}. Accounted across all runs: CNY {used/10_000_000:.5f}')


if __name__ == '__main__':
    main()
