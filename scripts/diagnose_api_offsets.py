"""Quantify offset errors, separately from the frozen primary (unrepaired) score."""
import argparse
from collections import Counter
import json
from pathlib import Path

from yaomingbai.api_benchmark import load_bundle
from yaomingbai.external_eval import TYPES, digest, index_unique, parse_entities, read_rows, score_rows, strict_json


def realign(raw, text, kinds):
    # Change only incorrect offsets when the exact returned text occurs once.
    # An ambiguous/missing string, malformed object or conflict rejects the entire answer.
    obj = strict_json(raw)
    if not isinstance(obj, dict) or set(obj) != {'entities'} or not isinstance(obj['entities'], list):
        raise ValueError('invalid structure')
    for e in obj['entities']:
        if not isinstance(e, dict) or set(e) != {'text', 'label', 'start', 'end'}:
            raise ValueError('invalid entity')
        a, b, literal = e['start'], e['end'], e['text']
        if type(a) != int or type(b) != int or not isinstance(literal, str) or not literal:
            raise ValueError('invalid fields')
        if 0 <= a < b <= len(text) and text[a:b] == literal:
            continue
        offset = text.find(literal)
        if offset < 0 or text.find(literal, offset + 1) != -1:
            raise ValueError('missing or ambiguous literal')
        e.update(start=offset, end=offset + len(literal))
    candidate = json.dumps(obj, ensure_ascii=False)
    parse_entities(candidate, text, kinds)
    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, default=Path('data/benchmarks/round2_silver'))
    parser.add_argument('--references', type=Path, default=Path('data/processed/v1/test.jsonl'))
    args = parser.parse_args()
    manifest, inputs, _ = load_bundle(args.bundle)
    kinds = manifest.get('entity_types', TYPES)
    primary = strict_json((args.run / 'evaluation/metrics.json').read_text(encoding='utf8'))
    responses_path = args.run / 'responses.jsonl'
    if (primary['response_file_sha256'] != digest(responses_path.read_bytes())
            or manifest['source_test_sha256'] != digest(args.references.read_bytes())):
        raise ValueError('Primary evaluation digest mismatch')
    by_id = index_unique(read_rows(responses_path), 'responses')
    if set(by_id) != {r['id'] for r in inputs}:
        raise ValueError('Requires full coverage')
    normalized = []
    corrected = []
    failures = Counter()
    for row in inputs:
        response = dict(by_id[row['id']])
        if response['status'] == 'ok':
            raw = response['raw_response']
            try:
                parse_entities(raw, row['text'], kinds)
            except (ValueError, TypeError) as error:
                failures[str(error)] += 1
                try:
                    response['raw_response'] = realign(raw, row['text'], kinds)
                except (ValueError, TypeError):
                    pass
                else:
                    corrected.append(row['id'])
        normalized.append(response)
    secondary, _ = score_rows(inputs, read_rows(args.references), normalized, manifest['prompt_sha256'], kinds)
    result = dict(method='Secondary diagnostic: unique literal relocation only. No reference used in relocation.',
                  primary_response_sha256=primary['response_file_sha256'], primary_failures=failures,
                  corrected_count=len(corrected), corrected_ids=corrected, diagnostic=secondary)
    dest = args.run / 'offset_diagnostic.json'
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf8')
    print('Re-aligned responses:', len(corrected))


if __name__ == '__main__':
    main()
