"""Evaluate pinned images using the existing local reader and image-API contract."""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'reports/random_photos_20261203'))
import run as image_api
from evaluate_chinese_content import saved_entities
from evaluate_chinese_numbers import CHINESE, chinese_number, quantities, values


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
    temp.replace(path)


def evaluate(folder, system, port):
    gold = read(folder/'gold.json')
    if system in image_api.ENDPOINTS:
        image_api.ROOT = folder
        image_api.run(system)
        return
    target = folder/system
    target.mkdir(exist_ok=True)
    base = f'http://127.0.0.1:{port}/api/'
    for row in gold:
        dest = target/(row['id']+'.json')
        if dest.exists():
            continue
        raw = (folder/row['file']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row['sha256']
        response = requests.post(base+'ocr', data=raw, timeout=120)
        response.raise_for_status()
        ocr = response.json()
        data = dict(text='', entities=[])
        if ocr['text'].strip():
            response = requests.post(base+'extract', json={**ocr,'source':'photo','language':'zh'},timeout=120)
            response.raise_for_status()
            data = response.json()
            if system.startswith('v') and system[1:].isdigit():
                assert ('V'+system[1:]+'（') in data['engine']
        write(dest, {**data,'ocr':ocr,'image_sha256':row['sha256']})
        print(system,row['id'],flush=True)


def content_quantities(entities):
    counts = Counter()
    for item in entities or []:
        label, text = item.get('label'), item.get('text','')
        if label not in ('DOSE','FREQ','DURATION'):
            continue
        parts = [text]
        if label == 'DOSE':
            # Preserve ratio semantics across "二分之一", "1/2" and "半".
            text = re.sub(rf'({CHINESE})分之({CHINESE})',lambda m: m[2]+'/'+m[1],text)
            text = re.sub(CHINESE,chinese_number,text) if '/' in text else text
            text = re.sub(r'(?<![\d.])(\d+)[/／]([1-9]\d*)(?![\d.])',
                          lambda m: format(int(m[1])/int(m[2]),'.12g'),text)
            # "一日1片" names a daily dose; the first 一 is not another amount.
            text = re.sub(r'(?:一日|1日|每天|每日|一天)(?:总量|用量|剂量)?\s*(?=[\d半一二两三四五六七八九十])','',text)
            parts = re.split(r'[（(]([^（）()]*?(?:毫克|毫升|克|片|袋|丸|粒|匙|喷|包|瓶盖|mg|ml)[^（）()]*)[）)]',text,flags=re.I)
        for part in parts:
            nums = values(label,part)
            if nums:
                counts[label,nums] += 1
    return counts


def score(folder, systems, content=False):
    rows = []
    normalize = content_quantities if content else quantities
    for r in read(folder/'gold.json'):
        gold = normalize(r['entities'])
        row = dict(id=r['id'], drug=r['drug'], gold=sum(gold.values()))
        for s in systems:
            rep = read(folder/s/(r['id']+'.json'))
            assert rep['image_sha256'] == r['sha256']
            entries = saved_entities(dict(status='ok',raw_response=rep['choices'][0]['message']['content'])) if s in image_api.ENDPOINTS else rep['entities']
            pred = normalize(entries)
            def values(c):
                return [label+' '+'~'.join(map(str,n)) for label,n in c.elements()]
            row[s] = dict(tp=(gold&pred).total(),fp=(pred-gold).total(),fn=(gold-pred).total(),exact=int(entries is not None and gold==pred),
                          missing=values(gold-pred),extra=values(pred-gold))
        rows.append(row)
    totals={s:{k:sum(r[s][k] for r in rows) for k in ('tp','fp','fn','exact')} for s in systems}
    write(folder/('scores-content.json' if content else 'scores-v12.json'),dict(totals=totals,rows=rows))
    print(totals)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('system')
    parser.add_argument('--port',type=int,default=8767)
    parser.add_argument('--compare',nargs='+')
    parser.add_argument('--content',action='store_true')
    args=parser.parse_args()
    if args.system=='score':
        score(args.folder,args.compare,args.content)
    else:
        evaluate(args.folder,args.system,args.port)
