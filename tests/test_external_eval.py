"""Synthetic fixtures only: no scores from these tests are provider results."""
import json
import pytest
from yaomingbai.external_eval import digest, main, parse_entities, score_rows


def fixtures():
    inputs = [{'id': 'positive', 'text': '儿童慎用。'}, {'id': 'negative', 'text': '密封保存。'}]
    refs = [dict(inputs[0], group_id='a', tags=['B-POP', 'I-POP', 'O', 'O', 'O'],
                 entities=[{'start': 0, 'end': 2, 'label': 'POP', 'text': '儿童'}]),
            dict(inputs[1], group_id='b', tags=['O'] * 5, entities=[])]
    return inputs, refs


def response(item, raw, status='ok'):
    return dict(id=item['id'], raw_response=raw, status=status,
                request_text_sha256=digest(item['text'].encode()), prompt_sha256='prompt')


def test_unicode_offsets_are_characters_and_exact():
    entities, tags = parse_entities('{"entities":[{"start":1,"end":3,"label":"POP","text":"儿童"}]}', '💊儿童')
    assert tags == ['O', 'B-POP', 'I-POP']
    assert entities[0]['text'] == '儿童'


@pytest.mark.parametrize('raw', [
    '```json\n{"entities":[]}\n```',
    '{"entities":[],"entities":[]}',
    '{"entities":[{"start":true,"end":2,"label":"POP","text":"儿童"}]}',
    '{"entities":[{"start":0,"end":2,"label":"OTHER","text":"儿童"}]}',
    '{"entities":[{"start":0,"end":2,"label":"POP","text":"小孩"}]}',
    '{"entities":[{"start":0,"end":3,"label":"POP","text":"儿童慎"},{"start":2,"end":4,"label":"MODAL","text":"慎用"}]}',
])
def test_no_silent_json_offset_or_overlap_repair(raw):
    with pytest.raises(ValueError):
        parse_entities(raw, '儿童慎用。')


def test_missing_positive_is_false_negative_not_dropped():
    inputs, refs = fixtures()
    result, rows = score_rows(inputs, refs, [response(inputs[1], '{"entities":[]}')], 'prompt')
    assert result['sample_count'] == 2 and len(rows) == 2
    assert result['metrics']['fn'] == 1 and result['metrics']['f1'] == 0
    assert result['valid_response_coverage'] == .5
    assert not result['comparison_ready']


def test_invalid_and_api_error_are_both_retained():
    inputs, refs = fixtures()
    result, _ = score_rows(inputs, refs, [response(inputs[0], 'bad'), response(inputs[1], '', 'error')], 'prompt')
    assert result['response_status_counts']['format_error'] == 1
    assert result['response_status_counts']['provider_error'] == 1
    assert result['sample_count'] == 2
    assert result['operational_sentence_exact_match'] == 0


def test_wrong_boundary_is_fp_and_fn():
    inputs, refs = fixtures()
    raw = json.dumps({'entities': [{'start': 0, 'end': 3, 'label': 'POP', 'text': '儿童慎'}]})
    result, _ = score_rows(inputs, refs, [response(inputs[0], raw), response(inputs[1], '{"entities":[]}')], 'prompt')
    assert result['metrics']['fp'] == result['metrics']['fn'] == 1
    assert result['comparison_ready']


def test_duplicate_unknown_and_different_request_fail_closed():
    inputs, refs = fixtures()
    valid = response(inputs[0], '{"entities":[]}')
    for bad in ([valid, valid], [dict(valid, id='unknown')],
                [dict(valid, prompt_sha256='wrong')], [dict(valid, request_text_sha256='wrong')]):
        with pytest.raises(ValueError):
            score_rows(inputs, refs, bad, 'prompt')


def test_cli_checks_frozen_files_and_preserves_output(tmp_path):
    inputs, refs = fixtures()
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    def write_jsonl(path, rows):
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    write_jsonl(bundle / 'inputs.jsonl', inputs)
    (bundle / 'system_prompt.txt').write_text('SYNTHETIC TEST ONLY', encoding='utf-8')
    gold_path = tmp_path / 'gold.jsonl'
    write_jsonl(gold_path, refs)
    inputs_hash = digest((bundle / 'inputs.jsonl').read_bytes())
    prompt_hash = digest((bundle / 'system_prompt.txt').read_bytes())
    manifest = dict(inputs_sha256=inputs_hash, prompt_sha256=prompt_hash,
                    source_test_sha256=digest(gold_path.read_bytes()), sample_count=2)
    (bundle / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    metadata_path = tmp_path / 'metadata.json'
    metadata = dict(provider='SYNTHETIC TEST', model_id='fixture', started_at_utc='2026-01-01T00:00:00Z',
                    finished_at_utc='2026-01-01T00:00:01Z', sampling={'temperature': 0},
                    inference_mode='synthetic', inputs_sha256=inputs_hash, prompt_sha256=prompt_hash)
    metadata_path.write_text(json.dumps(metadata), encoding='utf-8')
    responses_path = tmp_path / 'responses.jsonl'
    responses = [response(item, json.dumps({'entities': ref['entities']})) for item, ref in zip(inputs, refs)]
    for row in responses:
        row['prompt_sha256'] = prompt_hash
    write_jsonl(responses_path, responses)
    output = tmp_path / 'output'
    argv = ['--bundle', str(bundle), '--references', str(gold_path), '--responses', str(responses_path),
            '--run-metadata', str(metadata_path), '--output', str(output)]
    main(argv)
    result = json.loads((output / 'metrics.json').read_text(encoding='utf-8'))
    assert result['metrics']['f1'] == 1 and result['comparison_ready']
    assert result['provider_execution_verified_by_scorer'] is False
    with pytest.raises(SystemExit):
        main(argv)
    gold_path.write_text('tampered', encoding='utf-8')
    with pytest.raises(ValueError, match='hash mismatch'):
        main(argv[:-1] + [str(tmp_path / 'bad_output')])
    assert not (tmp_path / 'bad_output').exists()
