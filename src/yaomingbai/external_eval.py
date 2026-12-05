"""Score saved external-model responses against the frozen full benchmark.

This module does not call providers or generate predictions. Invalid/missing
responses become explicit abstentions; they never shrink the test denominator.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .metrics import bio_to_entities, entity_metrics

TYPES = ('DOSE', 'FREQ', 'ROUTE', 'DURATION', 'POP', 'COND', 'MODAL')


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def strict_json(value: str):
    return json.loads(value, object_pairs_hook=_unique_object,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def parse_entities(raw: str, text: str, entity_types=TYPES) -> tuple[list[dict], list[str]]:
    if not isinstance(raw, str):
        raise ValueError('raw_response must be a string')
    obj = strict_json(raw)
    if not isinstance(obj, dict) or set(obj) != {'entities'} or not isinstance(obj['entities'], list):
        raise ValueError('Expected exactly an entities list')
    tags = ['O'] * len(text)
    end = 0
    for entity in obj['entities']:
        if not isinstance(entity, dict) or set(entity) != {'start', 'end', 'label', 'text'}:
            raise ValueError('Invalid entity fields')
        start, stop, label = entity['start'], entity['end'], entity['label']
        if type(start) is not int or type(stop) is not int:
            raise ValueError('Offsets must be integers, not booleans')
        if not isinstance(label, str) or label not in entity_types:
            raise ValueError('Unknown entity label')
        if not end <= start < stop <= len(text):
            raise ValueError('Spans must be ordered, non-overlapping and in bounds')
        if entity['text'] != text[start:stop]:
            raise ValueError('Entity text must equal the original Unicode slice')
        tags[start:stop] = ['B-' + label] + ['I-' + label] * (stop - start - 1)
        end = stop
    return obj['entities'], tags


def index_unique(rows, name):
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('id'), str):
            raise ValueError(f'{name}: expected string ID')
        if row['id'] in result:
            raise ValueError(f'{name}: duplicate ID')
        result[row['id']] = row
    return result


def score_rows(inputs, references, responses, prompt_sha256, entity_types=TYPES):
    public = index_unique(inputs, 'inputs')
    gold = index_unique(references, 'references')
    received = index_unique(responses, 'responses')
    if not public or public.keys() != gold.keys():
        raise ValueError('Input/reference IDs must match completely')
    if not received.keys() <= public.keys():
        raise ValueError('Response contains an unknown ID')
    counts = Counter()
    records = []
    for identifier, item in public.items():
        if set(item) != {'id', 'text'} or not isinstance(item['text'], str) or not item['text']:
            raise ValueError('Public input must contain only ID and nonempty text')
        ref = gold[identifier]
        text = item['text']
        if text != ref['text'] or len(text) != len(ref['tags']):
            raise ValueError('Reference text/tag mismatch')
        if any(tag != 'O' and tag not in {prefix + t for prefix in ('B-', 'I-') for t in entity_types}
               for tag in ref['tags']):
            raise ValueError('Unknown reference tag')
        spans = {(e['start'], e['end'], e['label']) for e in ref['entities']}
        if spans != set(bio_to_entities(ref['tags'])):
            raise ValueError('Reference raw spans and BIO tags disagree')
        response = received.get(identifier)
        entities, tags, reason = [], ['O'] * len(text), None
        if response is None:
            status = 'missing'
        else:
            if response.get('request_text_sha256') != digest(text.encode('utf-8')):
                raise ValueError('Response belongs to different input text')
            if response.get('prompt_sha256') != prompt_sha256:
                raise ValueError('Response used a different prompt')
            if response.get('status') == 'error':
                status, reason = 'provider_error', str(response.get('error', 'unspecified'))
            elif response.get('status') == 'ok':
                try:
                    entities, tags = parse_entities(response.get('raw_response'), text, entity_types)
                    status = 'valid'
                except (ValueError, TypeError) as exc:
                    status, reason = 'format_error', str(exc)
            else:
                raise ValueError('Response status must be ok or error')
        counts[status] += 1
        records.append({'id': identifier, 'group_id': ref['group_id'], 'text': text,
                        'gold_tags': ref['tags'], 'predicted_tags': tags,
                        'predicted_entities': entities, 'response_status': status,
                        'failure_reason': reason})
    metrics = entity_metrics([r['gold_tags'] for r in records],
                             [r['predicted_tags'] for r in records], entity_types=entity_types)
    n = len(records)
    result = {'sample_count': n, 'received_count': len(received),
              'response_status_counts': {k: counts[k] for k in ('valid', 'missing', 'provider_error', 'format_error')},
              'valid_response_coverage': counts['valid'] / n,
              'comparison_ready': counts['valid'] == n,
              'metrics': metrics,
              'operational_sentence_exact_match': sum(r['response_status'] == 'valid' and
                  r['gold_tags'] == r['predicted_tags'] for r in records) / n,
              'failure_policy': 'Whole failed response is an empty prediction on the FULL denominator; no repair or filtering. Negative texts can match empty abstentions; operational exact-match additionally requires a valid response.',
              'scope': 'Silver reference agreement only, not clinical accuracy. Incomplete/invalid runs cannot support superiority claims.'}
    return result, records


def read_rows(path):
    return [strict_json(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--responses', type=Path, required=True)
    parser.add_argument('--run-metadata', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Preserve existing output; choose a new directory')
    manifest = strict_json((args.bundle / 'manifest.json').read_text(encoding='utf-8'))
    inputs_path, prompt_path = args.bundle / 'inputs.jsonl', args.bundle / 'system_prompt.txt'
    for path, expected in [(inputs_path, manifest['inputs_sha256']),
                           (prompt_path, manifest['prompt_sha256']),
                           (args.references, manifest['source_test_sha256'])]:
        # The frozen exporter hashes prompt Unicode text with normalized LF.
        data = path.read_text(encoding='utf-8').encode('utf-8') if path == prompt_path else path.read_bytes()
        if digest(data) != expected:
            raise ValueError('Frozen file hash mismatch: ' + str(path))
    metadata = strict_json(args.run_metadata.read_text(encoding='utf-8'))
    for field in ('provider', 'model_id', 'started_at_utc', 'finished_at_utc', 'sampling', 'inference_mode'):
        if field not in metadata or metadata[field] in (None, '', {}):
            raise ValueError('Missing provider run metadata: ' + field)
    if metadata.get('inputs_sha256') != manifest['inputs_sha256'] or metadata.get('prompt_sha256') != manifest['prompt_sha256']:
        raise ValueError('Provider metadata does not match the frozen bundle')
    inputs = read_rows(inputs_path)
    if len(inputs) != manifest['sample_count']:
        raise ValueError('Bundle sample count mismatch')
    result, predictions = score_rows(inputs, read_rows(args.references), read_rows(args.responses), manifest['prompt_sha256'],
                                 manifest.get('entity_types', TYPES))
    result.update(created_at_utc=datetime.now(timezone.utc).isoformat(),
                  provider_metadata=metadata, provider_execution_verified_by_scorer=False,
                  input_sha256=manifest['source_test_sha256'],
                  response_file_sha256=digest(args.responses.read_bytes()),
                  run_metadata_sha256=digest(args.run_metadata.read_bytes()),
                  prompt_sha256=manifest['prompt_sha256'])
    args.output.mkdir(parents=True)
    (args.output / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output / 'predictions.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in predictions), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
