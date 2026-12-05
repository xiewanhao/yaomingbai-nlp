"""Stage a small English prescription-label corpus and the optional TAC ADR benchmark."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from http.client import IncompleteRead
import json
from pathlib import Path
import tarfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

FDA = 'https://api.fda.gov/drug/label.json'
TAC = 'https://bionlp.nlm.nih.gov/tac2017adversereactions/'
SEARCH = 'openfda.product_type:"HUMAN PRESCRIPTION DRUG" AND _exists_:dosage_and_administration'
SECTIONS = ('dosage_and_administration', 'contraindications', 'warnings_and_cautions',
            'warnings', 'boxed_warning', 'use_in_specific_populations', 'pediatric_use',
            'geriatric_use', 'pregnancy', 'adverse_reactions', 'information_for_patients')


def fetch(url, path):
    if not path.exists():
        request = Request(url, headers={'User-Agent': 'YaoZhiDao-English-course-research/1.0',
                                        'Accept-Encoding': 'gzip'})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=30) as response:
                    payload = response.read()
                    if response.headers.get('Content-Encoding') == 'gzip':
                        payload = gzip.decompress(payload)
                break
            except (URLError, IncompleteRead, OSError) as error:
                if attempt == 2 or (isinstance(error, HTTPError) and 400 <= error.code < 500 and error.code != 429):
                    raise
                time.sleep(2 ** attempt)
        temporary = path.with_suffix(path.suffix + '.part')
        temporary.write_bytes(payload)
        temporary.replace(path)
    payload = path.read_bytes()
    return payload, {'url': url, 'file': path.name, 'bytes': len(payload),
                     'sha256': sha256(payload).hexdigest()}


def fda_labels(output, pages, page_size):
    raw = output / 'openfda'
    raw.mkdir(parents=True, exist_ok=True)
    labels, requests, totals = {}, [], []
    for page in range(pages):
        url = FDA + '?' + urlencode({'search': SEARCH, 'limit': page_size, 'skip': page * page_size})
        payload, receipt = fetch(url, raw / f'page_{page:03d}_{page_size}.json')
        document = json.loads(payload)
        totals.append(document['meta']['results']['total'])
        requests.append(receipt)
        for record in document['results']:
            if not record.get('set_id') or not record.get('dosage_and_administration'):
                continue
            metadata = record.get('openfda', {})
            ingredient = metadata.get('substance_name') or metadata.get('generic_name') or []
            labels.setdefault(record['set_id'], {
                'set_id': record['set_id'], 'spl_id': record.get('id'), 'version': record.get('version'),
                'effective_time': record.get('effective_time'), 'generic_names': metadata.get('generic_name', []),
                'brand_names': metadata.get('brand_name', []), 'ingredients': ingredient,
                'ingredient_key': '|'.join(sorted({name.casefold().strip() for name in ingredient})) or None,
                'source_url': f'https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={record["set_id"]}',
                'sections': {section: record[section] for section in SECTIONS if record.get(section)},
                'label_quality': 'unannotated',
            })
    if not labels:
        raise ValueError('No usable English labels in the API pages')
    path = output / 'openfda_labels.jsonl'
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        for record in labels.values():
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    return {'raw_requests': requests, 'api_matching_counts': totals, 'distinct_set_ids': len(labels),
            'distinct_known_ingredient_keys': len({r['ingredient_key'] for r in labels.values()} - {None}),
            'unknown_ingredients': sum(r['ingredient_key'] is None for r in labels.values()),
            'documents_with_section': {s: sum(s in r['sections'] for r in labels.values()) for s in SECTIONS},
            'staged_file': path.name, 'staged_sha256': sha256(path.read_bytes()).hexdigest(),
            'sampling': 'First pages of a public API query; availability pilot, not a representative or frozen train/test split.'}


def tac_archive(output, filename):
    raw = output / 'tac2017_adr'
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / filename
    _, receipt = fetch(TAC + filename, path)
    count, mentions = 0, {}
    # Read XMLs within the archive without extracting arbitrary paths.
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            if member.isfile() and member.name.lower().endswith('.xml'):
                with archive.extractfile(member) as document:
                    root = ET.parse(document).getroot()
                count += 1
                for mention in root.iter('Mention'):
                    kind = mention.attrib.get('type', 'unknown')
                    mentions[kind] = mentions.get(kind, 0) + 1
    return dict(receipt, xml_documents=count, mention_counts=mentions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/raw/english_pilot'))
    parser.add_argument('--pages', type=int, default=3)
    parser.add_argument('--page-size', type=int, default=20)
    parser.add_argument('--tac', action='store_true', help='Also stage TAC 2017 training and gold archives')
    args = parser.parse_args()
    if not 1 <= args.pages <= 10 or not 1 <= args.page_size <= 100:
        parser.error('Use 1–10 pages of 1–100 records for this pilot')
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {'utc': datetime.now(timezone.utc).isoformat()}
    with ThreadPoolExecutor(max_workers=3) as pool:
        fda = pool.submit(fda_labels, args.output, args.pages, args.page_size)
        tac = [pool.submit(tac_archive, args.output, name) for name in
               ('train_xml.tar.gz', 'gold_xml.tar.gz')] if args.tac else []
        manifest['openfda'] = fda.result()
        if tac:
            manifest['tac2017_adr'] = [future.result() for future in tac]
    result = json.dumps(manifest, ensure_ascii=False, indent=2)
    (args.output / 'manifest.json').write_text(result + '\n', encoding='utf-8')
    print(result)


if __name__ == '__main__':
    main()
