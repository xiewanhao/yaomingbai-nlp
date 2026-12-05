"""Official DeepSeek/Doubao Chat API runner. No gold labels are read or sent."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from .external_eval import digest, index_unique, read_rows, strict_json

PROVIDERS = {
    'deepseek': ('https://api.deepseek.com/chat/completions', 'DEEPSEEK_API_KEY'),
    'doubao': ('https://ark.cn-beijing.volces.com/api/v3/chat/completions', 'ARK_API_KEY'),
}


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def append(path, obj):
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(obj, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def post(url, key, payload, timeout):
    request = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}, method='POST')
    opener = urllib.request.build_opener(NoRedirect)
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read().decode('utf-8')
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read().decode('utf-8', errors='replace')


def load_bundle(bundle):
    manifest = strict_json((bundle / 'manifest.json').read_text(encoding='utf-8'))
    for filename, field in [('inputs.jsonl', 'inputs_sha256'), ('system_prompt.txt', 'prompt_sha256')]:
        # Exporter froze the prompt string before Windows translated LF to CRLF.
        # Preserve that canonical-text hash; input JSONL hash is byte-exact.
        data = ((bundle / filename).read_text(encoding='utf-8').encode('utf-8')
                if filename == 'system_prompt.txt' else (bundle / filename).read_bytes())
        if digest(data) != manifest[field]:
            raise ValueError('Frozen bundle hash mismatch: ' + filename)
    rows = read_rows(bundle / 'inputs.jsonl')
    index_unique(rows, 'inputs')
    if len(rows) != manifest['sample_count'] or not rows:
        raise ValueError('Bundle count mismatch')
    if any(set(r) != {'id', 'text'} or not isinstance(r['text'], str) or not r['text'] for r in rows):
        raise ValueError('Inputs must contain only ID and nonempty text')
    return manifest, rows, (bundle / 'system_prompt.txt').read_text(encoding='utf-8')


def payload_for(config, prompt, text):
    payload = {'model': config['model_id'], 'messages': [
        {'role': 'system', 'content': prompt}, {'role': 'user', 'content': text}],
        'stream': False, 'max_tokens': config['sampling']['max_tokens']}
    temperature = config['sampling']['temperature']
    if temperature is not None:
        payload['temperature'] = temperature
    if config['inference_mode'] != 'provider-default':
        payload['thinking'] = {'type': config['inference_mode']}
    return payload


def final_from_attempts(item, attempts, config):
    """Select by transport outcome only, never by correctness/JSON quality."""
    if not attempts:
        return None
    successful = next((a for a in attempts if a['status'] == 'ok'), None)
    last = successful or attempts[-1]
    if not successful and last['retryable'] and len(attempts) < config['max_attempts']:
        return None
    return {'id': item['id'], 'status': last['status'],
            'request_text_sha256': digest(item['text'].encode('utf-8')),
            'prompt_sha256': config['prompt_sha256'], 'raw_response': last.get('raw_response'),
            'error': last.get('error'), 'attempts': len(attempts),
            'provider_response_id': last.get('provider_response_id'),
            'returned_model': last.get('returned_model'), 'usage': last.get('usage'),
            'finish_reason': last.get('finish_reason')}


def run(args, transport=post, sleeper=time.sleep):
    manifest, rows, prompt = load_bundle(args.bundle)
    endpoint, key_env = PROVIDERS[args.provider]
    config = {'provider': args.provider, 'model_id': args.model, 'endpoint': endpoint,
              'inputs_sha256': manifest['inputs_sha256'], 'prompt_sha256': manifest['prompt_sha256'],
              'prompt_file_sha256': digest((args.bundle / 'system_prompt.txt').read_bytes()),
              'sampling': {'temperature': args.temperature, 'max_tokens': args.max_tokens},
              'inference_mode': args.thinking, 'timeout_seconds': args.timeout,
              'max_attempts': args.max_attempts, 'interval_seconds': args.interval,
              'retry_policy': 'Only transport errors, HTTP 429 and 5xx. First HTTP-successful completion retained, even if malformed. No content-based retries.'}
    selected = rows[:args.limit]
    if args.dry_run:
        print(json.dumps({'network_calls': 0, 'planned_samples': len(selected), 'full_samples': len(rows),
                          'max_http_attempts': len(selected) * args.max_attempts,
                          'key_variable': key_env, 'config': config}, ensure_ascii=False, indent=2))
        return 0
    key = os.environ.get(key_env, '').strip()
    if not key:
        raise ValueError('Missing environment variable: ' + key_env + ' (do not send secrets in chat)')
    output = args.output
    if output.exists() and not args.resume:
        raise ValueError('Output exists; use --resume with identical configuration or a new directory')
    if args.resume and not output.exists():
        raise ValueError('No run to resume')
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / 'RUNNING.lock'
    try:
        lock = lock_path.open('x', encoding='utf-8')
    except FileExistsError:
        raise ValueError('Run lock exists. Verify its recorded PID is no longer live before removing the stale lock.') from None
    try:
        lock.write(str(os.getpid()))
        lock.flush()
        metadata_path = output / 'run_metadata.json'
        if args.resume:
            metadata = strict_json(metadata_path.read_text(encoding='utf-8'))
            if metadata['config'] != config:
                raise ValueError('Resume configuration mismatch')
        else:
            metadata = dict(config, config=config, started_at_utc=now(), finished_at_utc=None,
                            full_sample_count=len(rows), completed_count=0)
            save(metadata_path, metadata)
        log_path = output / 'attempts.jsonl'
        attempts = {}
        for attempt in read_rows(log_path) if log_path.exists() else []:
            attempts.setdefault(attempt['id'], []).append(attempt)
        final_path = output / 'responses.jsonl'
        finalized = index_unique(read_rows(final_path), 'responses') if final_path.exists() else {}
        workers = getattr(args, 'workers', 1)
        pending = iter([item for item in selected if item['id'] not in finalized])
        stopped = Event()
        disk = Lock()
        model_has_answered = any(r['status'] == 'ok' for r in finalized.values())
        activation_failures = 0
        metadata.setdefault('dispatches', []).append(dict(started_at_utc=now(), workers=workers,
            per_worker_interval_seconds=args.interval, selected_count=len(selected)))
        save(metadata_path, metadata)

        def worker():
            nonlocal model_has_answered, activation_failures
            while not stopped.is_set():
                with disk:
                    item = next(pending, None)
                if item is None:
                    return
                identifier = item['id']
                history = attempts.setdefault(identifier, [])
                record = final_from_attempts(item, history, config)
                while record is None:
                    if history:
                        sleeper(min(30, 2 ** (len(history) - 1)))
                    started = time.monotonic()
                    attempt = {'id': identifier, 'utc': now(), 'attempt': len(history) + 1}
                    try:
                        status, headers, body = transport(endpoint, key, payload_for(config, prompt, item['text']), args.timeout)
                        body = body.replace(key, '[REDACTED]')
                        attempt.update(http_status=status, raw_http_response=body,
                                       provider_request_id=headers.get('x-request-id') or headers.get('X-Request-Id'))
                        if 200 <= status < 300:
                            try:
                                response = strict_json(body)
                                choice = response['choices'][0]
                                content = choice['message']['content']
                                if not isinstance(content, str):
                                    raise ValueError('No string completion content')
                                attempt.update(status='ok', retryable=False, raw_response=content,
                                    provider_response_id=response.get('id'), returned_model=response.get('model'),
                                    usage=response.get('usage'), finish_reason=choice.get('finish_reason'))
                            except (ValueError, KeyError, IndexError, TypeError):
                                attempt.update(status='error', retryable=False, error='Invalid provider response envelope')
                        else:
                            attempt.update(status='error', retryable=status == 429 or 500 <= status < 600,
                                           error='HTTP ' + str(status))
                    except (urllib.error.URLError, TimeoutError, OSError) as exc:
                        attempt.update(status='error', retryable=True, error=type(exc).__name__)
                    attempt['seconds'] = time.monotonic() - started
                    with disk:
                        append(log_path, attempt)
                    history.append(attempt)
                    record = final_from_attempts(item, history, config)
                with disk:
                    append(final_path, record)
                    finalized[identifier] = record
                    last = history[-1]
                    fatal = last.get('http_status') in (400, 401, 402, 403, 404)
                    if args.provider == 'doubao' and last.get('http_status') == 404 and model_has_answered:
                        try:
                            code = json.loads(last['raw_http_response'])['error']['code']
                        except (ValueError, KeyError, TypeError):
                            code = None
                        if code == 'ModelNotOpen':
                            # Ark can reject individual requests even after this exact model has answered.
                            activation_failures += 1
                            fatal = activation_failures >= max(3, workers)
                    if record['status'] == 'ok':
                        model_has_answered = True
                        activation_failures = 0
                    if fatal:
                        stopped.set()
                    if workers == 1 or len(finalized) % 100 == 0:
                        print(json.dumps({'completed': len(finalized), 'total': len(rows), 'status': record['status']}), flush=True)
                if stopped.is_set():
                    return
                if args.interval:
                    sleeper(args.interval)

        def guarded_worker():
            try:
                worker()
            except BaseException:
                stopped.set()
                raise

        try:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                tasks = [executor.submit(guarded_worker) for _ in range(workers)]
                for task in tasks:
                    task.result()
        finally:
            metadata.update(finished_at_utc=now(), completed_count=len(finalized),
                            full_coverage=len(finalized) == len(rows),
                            error_count=sum(r['status'] != 'ok' for r in finalized.values()))
            save(metadata_path, metadata)
        return 0 if len(finalized) == len(selected) and all(r['status'] == 'ok' for r in finalized.values()) else 2
    finally:
        lock.close()
        lock_path.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider', choices=PROVIDERS, required=True)
    parser.add_argument('--model', required=True, help='Exact model ID or Ark inference endpoint ID')
    parser.add_argument('--bundle', type=Path, default=Path('data/benchmarks/round2_silver'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=1, help='First N fixed inputs; default 1, full test 3600')
    parser.add_argument('--max-tokens', type=int, default=2048)
    parser.add_argument('--temperature', type=float, default=None, help='Omitted by default; some models fix/ignore this setting')
    parser.add_argument('--thinking', choices=['disabled', 'enabled', 'provider-default'], default='disabled')
    parser.add_argument('--timeout', type=float, default=90)
    parser.add_argument('--max-attempts', type=int, default=3)
    parser.add_argument('--interval', type=float, default=1)
    parser.add_argument('--workers', type=int, choices=range(1, 65), default=1, metavar='1..64')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.limit < 1 or args.max_tokens < 1 or not 1 <= args.max_attempts <= 5 or not 0 < args.timeout <= 300 or args.interval < 0:
        parser.error('Invalid limit, token budget, timeout, attempts or interval')
    if args.temperature is not None and not 0 <= args.temperature <= 2:
        parser.error('Temperature must be within [0, 2]')
    try:
        return run(args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
