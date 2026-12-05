"""Offline provider contract tests; no real API calls or provider scores."""
from argparse import Namespace
import json
from unittest.mock import patch, MagicMock
import pytest

from yaomingbai.api_benchmark import post, run
from yaomingbai.external_eval import digest, score_rows


def setup(tmp_path, provider='deepseek'):
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    rows = [{'id': 'hidden-id', 'text': '儿童慎用。'}, {'id': 'other-id', 'text': '密封保存。'}]
    (bundle / 'inputs.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    (bundle / 'system_prompt.txt').write_text('fixture JSON instruction', encoding='utf-8')
    manifest = {'sample_count': 2, 'inputs_sha256': digest((bundle / 'inputs.jsonl').read_bytes()),
                'prompt_sha256': digest((bundle / 'system_prompt.txt').read_bytes())}
    (bundle / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return Namespace(bundle=bundle, provider=provider, model='fixture-model', temperature=None,
        max_tokens=200, thinking='disabled', timeout=5, max_attempts=3, interval=0,
        limit=2, dry_run=False, resume=False, output=tmp_path / 'run'), rows, manifest


def envelope(content='{"entities":[]}'):
    return 200, {'x-request-id': 'fixture-request'}, json.dumps({'id': 'fixture-id', 'model': 'fixture-version',
        'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}], 'usage': {'total_tokens': 10}})


def test_parallel_resume_calls_each_remaining_sample_once(tmp_path, monkeypatch):
    args, rows, _ = setup(tmp_path)
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fixture-secret')
    calls = []

    def transport(url, key, payload, timeout):
        calls.append(payload['messages'][-1]['content'])
        return envelope()

    args.limit = 1
    assert run(args, transport=transport) == 0
    args.limit, args.workers, args.resume = 2, 4, True
    assert run(args, transport=transport) == 0
    assert calls == [row['text'] for row in rows]
    assert len((args.output / 'responses.jsonl').read_text(encoding='utf8').splitlines()) == 2


@pytest.mark.parametrize('provider,key_env,host', [
    ('deepseek', 'DEEPSEEK_API_KEY', 'https://api.deepseek.com/chat/completions'),
    ('doubao', 'ARK_API_KEY', 'https://ark.cn-beijing.volces.com/api/v3/chat/completions')])
def test_provider_payload_and_eval_roundtrip(tmp_path, monkeypatch, provider, key_env, host):
    args, rows, manifest = setup(tmp_path, provider)
    monkeypatch.setenv(key_env, 'fixture-secret')
    calls = []
    def transport(url, key, payload, timeout):
        calls.append(payload)
        assert url == host and key == 'fixture-secret'
        assert payload['messages'][-1] == {'role': 'user', 'content': rows[len(calls)-1]['text']}
        assert 'hidden-id' not in json.dumps(payload)
        assert 'temperature' not in payload and payload['thinking'] == {'type': 'disabled'}
        return envelope()
    assert run(args, transport=transport) == 0
    responses = [json.loads(l) for l in (args.output / 'responses.jsonl').read_text(encoding='utf-8').splitlines()]
    refs = [dict(row, tags=['O'] * len(row['text']), entities=[], group_id=row['id']) for row in rows]
    scores, _ = score_rows(rows, refs, responses, manifest['prompt_sha256'])
    assert scores['comparison_ready'] and scores['received_count'] == 2
    metadata = json.loads((args.output / 'run_metadata.json').read_text())
    assert metadata['full_coverage'] and metadata['error_count'] == 0
    assert 'fixture-secret' not in ''.join(p.read_text() for p in args.output.iterdir())


def test_retry_limit_and_no_content_based_retry(tmp_path, monkeypatch):
    args, _, _ = setup(tmp_path)
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fixture-secret')
    replies = iter([(429, {}, 'rate limit'), envelope('not JSON'), (503, {}, 'down'),
                    (503, {}, 'down'), (503, {}, 'down')])
    assert run(args, transport=lambda *a: next(replies), sleeper=lambda _: None) == 2
    logs = [json.loads(l) for l in (args.output / 'attempts.jsonl').read_text().splitlines()]
    assert len(logs) == 5
    responses = [json.loads(l) for l in (args.output / 'responses.jsonl').read_text().splitlines()]
    assert responses[0]['status'] == 'ok' and responses[0]['raw_response'] == 'not JSON'
    assert responses[1]['status'] == 'error' and responses[1]['attempts'] == 3


def test_auth_error_halts_and_redacts_secret(tmp_path, monkeypatch):
    args, _, _ = setup(tmp_path)
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fixture-secret')
    assert run(args, transport=lambda *a: (401, {}, 'bad fixture-secret')) == 2
    assert len((args.output / 'attempts.jsonl').read_text().splitlines()) == 1
    assert 'fixture-secret' not in (args.output / 'attempts.jsonl').read_text()


def test_ark_intermittent_activation_error_keeps_other_inputs_running(tmp_path, monkeypatch):
    args, rows, manifest = setup(tmp_path, provider='doubao')
    monkeypatch.setenv('ARK_API_KEY', 'fixture-secret')
    rows.append({'id': 'third-id', 'text': '口服。'})
    inputs = args.bundle / 'inputs.jsonl'
    with inputs.open('a', encoding='utf8') as handle:
        handle.write(json.dumps(rows[-1], ensure_ascii=False) + '\n')
    manifest.update(sample_count=3, inputs_sha256=digest(inputs.read_bytes()))
    (args.bundle / 'manifest.json').write_text(json.dumps(manifest), encoding='utf8')
    args.limit = 3
    replies = iter([envelope(), (404, {}, '{"error":{"code":"ModelNotOpen"}}'), envelope()])
    assert run(args, transport=lambda *a: next(replies)) == 2
    records = [json.loads(line) for line in (args.output / 'responses.jsonl').read_text().splitlines()]
    assert [r['status'] for r in records] == ['ok', 'error', 'ok']


def test_resume_skips_completed_and_rejects_changed_config(tmp_path, monkeypatch):
    args, _, _ = setup(tmp_path)
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fixture-secret')
    args.limit = 1
    assert run(args, transport=lambda *a: envelope()) == 0
    args.limit, args.resume = 2, True
    calls = []
    def transport(*a):
        calls.append(1)
        return envelope()
    assert run(args, transport=transport) == 0 and len(calls) == 1
    args.model = 'different'
    with pytest.raises(ValueError, match='configuration mismatch'):
        run(args, transport=transport)
    assert len(calls) == 1


def test_resume_recovers_logged_success_without_rebilling(tmp_path, monkeypatch):
    args, _, _ = setup(tmp_path)
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fixture-secret')
    args.limit = 1
    run(args, transport=lambda *a: envelope())
    (args.output / 'responses.jsonl').unlink()  # simulate crash after durable attempt log
    args.resume = True
    def forbidden(*a):
        raise AssertionError('A durable successful attempt must not be called again')
    assert run(args, transport=forbidden) == 0


def test_dry_run_and_missing_key_never_call_network(tmp_path, monkeypatch):
    args, _, _ = setup(tmp_path)
    monkeypatch.delenv('DEEPSEEK_API_KEY', raising=False)
    def forbidden(*a):
        raise AssertionError('No network allowed')
    args.dry_run = True
    assert run(args, transport=forbidden) == 0 and not args.output.exists()
    args.dry_run = False
    with pytest.raises(ValueError, match='Missing environment'):
        run(args, transport=forbidden)
    assert not args.output.exists()


def test_http_wire_authorization_and_utf8_payload():
    response = MagicMock()
    response.__enter__.return_value = response
    response.status, response.headers = 200, {'x-request-id': 'fixture'}
    response.read.return_value = b'{}'
    opener = MagicMock()
    opener.open.return_value = response
    with patch('urllib.request.build_opener', return_value=opener):
        assert post('https://api.deepseek.com/chat/completions', 'fixture-key', {'text': '儿童'}, 5)[0] == 200
    request = opener.open.call_args.args[0]
    assert request.get_header('Authorization') == 'Bearer fixture-key'
    assert json.loads(request.data.decode('utf-8')) == {'text': '儿童'}


def test_windows_prompt_hash_matches_original_exporter(tmp_path):
    args, _, _ = setup(tmp_path)
    prompt = 'first line\n第二行'
    (args.bundle / 'system_prompt.txt').write_bytes(prompt.replace('\n', '\r\n').encode('utf-8'))
    manifest_path = args.bundle / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['prompt_sha256'] = digest(prompt.encode('utf-8'))
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    args.dry_run = True
    assert run(args) == 0
