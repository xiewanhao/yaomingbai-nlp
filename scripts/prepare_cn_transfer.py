"""Freeze independently sourced leaflet passages and split before model inference."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

from prepare_data import family_name, normalized
from yaomingbai.external_eval import digest, read_rows

RAW = Path('data/raw/transfer_cn')
OUT = Path('data/processed/cn_transfer')
OLD = Path('data/processed/v1')


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf8')


def drug_group(text):
    m = re.search(r'【药品名称】\s*([\u4e00-\u9fff]{2,14})\s*(?=【)', text)
    if not m:
        return None
    name = m[1]
    if re.search(r'(.{2,})\1|用药|疾病|综合征', name):
        return None
    return family_name(name)


def main():
    rng = random.Random(551117)
    hashes = {'mmc':'41c41dd90d44ef55be79e086bf1760ad12bebc7189c7561935a72754bc2b6ee4',
              'wanchuang':'7fb27ce17fb9adfc669bebfbf32f1192e145ca1ff53b157479cf4b4eb6a57171'}
    for k,h in hashes.items():
        assert digest((RAW/(k+'.json')).read_bytes()) == h
    oldgroups = {r['family']:r['split'] for r in json.loads((OLD/'document_groups.json').read_text(encoding='utf8'))}
    oldtexts = {normalized(r['text']) for split in ('train','validation','test') for r in read_rows(OLD/(split+'.jsonl'))}
    docs = read_rows(RAW/'wanchuang.json')
    family = [drug_group(r['text']) for r in docs]
    novel = sorted({g for g in family if g and g not in oldgroups})
    rng.shuffle(novel)
    validation = set(novel[::4])
    test = set(novel)-validation
    buckets = defaultdict(list)
    section = re.compile(r'【(用法用量|注意事项|禁忌|规格|贮藏)】([^【]+)')
    for i,(doc,g) in enumerate(zip(docs,family)):
        if not g:
            continue
        split = 'test' if g in test else 'validation' if g in validation else 'train' if oldgroups.get(g)=='train' else None
        if not split:
            continue
        for m in section.finditer(doc['text']):
            for sentence in re.finditer(r'[^。！？；;\n]+[。！？；;]?',m[2]):
                text = sentence[0].strip()
                if not 6 <= len(text) <= 85 or not re.search('[\u4e00-\u9fff]',text):
                    continue
                key = normalized(text)
                if len(key)<4 or key in oldtexts:
                    continue
                offset = m.start(2) + sentence.start() + len(sentence[0])-len(sentence[0].lstrip())
                buckets[split,m[1]].append(dict(id=f'wc-{i}-{offset}',doc_index=i,offset=offset,
                    text=text,field=m[1],group_id=g,split=split))
    selected = []
    seen = set(oldtexts)
    for split, quotas in [('test',(26,14,10,4,2)),('validation',(10,7,4,2,1)),('train',(38,28,16,5,3))]:
        for field,cap in zip(('用法用量','注意事项','禁忌','规格','贮藏'),quotas):
            choices = buckets[split,field]
            rng.shuffle(choices)
            cnt = Counter()
            n = 0
            for row in choices:
                key = normalized(row['text'])
                if key in seen or cnt[row['group_id']]>=2:
                    continue
                cnt[row['group_id']]+=1
                seen.add(key)
                selected.append(row)
                n+=1
                if n==cap:
                    break
    OUT.mkdir(parents=True,exist_ok=True)
    write_rows(OUT/'blind_passages.jsonl',selected)
    (OUT/'source_split.json').write_text(json.dumps(dict(test=sorted(test),validation=sorted(validation),
        hashes=hashes,revision='6923878eceadfb3f8756e5a0592bfc3449fe9486',seed=551117),ensure_ascii=False,indent=2),encoding='utf8')
    print(Counter(r['split'] for r in selected),len(novel),'novel name groups')
    for i,r in enumerate(selected):
        print(i,r['split'],r['field'],r['text'])


if __name__=='__main__':
    main()
