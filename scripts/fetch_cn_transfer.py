"""Stage source snapshots and reproduce the seeded traditional-Chinese audit sample."""
from pathlib import Path
import json
import random
import re
from urllib.request import urlopen
import zipfile

from opencc import OpenCC
from prepare_cn_transfer import RAW, OUT, OLD, normalized, write_rows
from yaomingbai.external_eval import digest, read_rows

PUBLIC = 'https://huggingface.co/datasets/ttxy/cn_ner/resolve/6923878eceadfb3f8756e5a0592bfc3449fe9486'
ASSETS = {
    'mmc.json': (PUBLIC+'/jsons/mmc.json','41c41dd90d44ef55be79e086bf1760ad12bebc7189c7561935a72754bc2b6ee4'),
    'wanchuang.json': (PUBLIC+'/jsons/wanchuang.json','7fb27ce17fb9adfc669bebfbf32f1192e145ca1ff53b157479cf4b4eb6a57171'),
    'README.md': (PUBLIC+'/README.md','4a79f36f35ccd918e7cd51db9dda64c855d206d46bd094dc341287c8aeb5c5b3'),
    'tfda_36.zip': ('https://data.fda.gov.tw/data/opendata/export/36/json','c3b852bcbc34ffc02bbbb0f042a8c31990a67fd56a1673244b3ec6790aec739e')}


def stage():
    RAW.mkdir(parents=True,exist_ok=True)
    for filename,(url,expected) in ASSETS.items():
        p=RAW/filename
        if p.exists():
            if digest(p.read_bytes())!=expected:
                raise ValueError('Local snapshot differs: '+filename)
            continue
        with urlopen(url,timeout=90) as resp:
            data=resp.read()
        if digest(data)!=expected:
            raise ValueError('Publisher updated the snapshot. Original experiment requires '+filename+' SHA256 '+expected)
        p.write_bytes(data)


def sample_tfda():
    with zipfile.ZipFile(RAW/'tfda_36.zip') as z:
        rows=json.loads(z.read('36_5.json').decode('utf-8-sig'))
    cc=OpenCC('t2s')
    seen={normalized(cc.convert(r['text'])) for split in ('train','validation','test')
          for root in (OLD,OUT) for r in read_rows(root/(split+'.jsonl'))}
    rng=random.Random(1128)
    rng.shuffle(rows)
    picked,ingredients,counts=[],set(),[0,0]
    for r in rows:
        ingredient=r['主成分略述']
        if r['註銷日期'] or not r['用法用量'] or not ingredient or ingredient in ingredients:
            continue
        options=[m for m in re.finditer(r'[^。；;\r\n]+[。；;]?',r['用法用量'])
                 if 10<=len(m[0].strip())<=70 and re.search(r'[\u4e00-\u9fff]',m[0])]
        rng.shuffle(options)
        for m in options:
            text=m[0].strip()
            key=normalized(cc.convert(text))
            index=int(bool(re.search('[0-9一二三四六兩半]',text)))
            if counts[index]>=(14,32)[index] or key in seen:
                continue
            seen.add(key)
            ingredients.add(ingredient)
            counts[index]+=1
            picked.append(dict(id=r['許可證字號'],text=text,ingredient=ingredient,
                offset=m.start()+len(m[0])-len(m[0].lstrip()),group_id=ingredient))
            break
        if len(picked)==46:
            break
    write_rows(OUT/'tfda_blind.jsonl',picked)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-tfda',action='store_true',help='Requires prepared Chinese transfer split')
    if parser.parse_args().sample_tfda:
        sample_tfda()
    else:
        stage()
