"""Freeze hand-read gold, run two unmodified image pipelines, and audit paired scores."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'reports/random_photos_20261203'))
import run
from evaluate_chinese_numbers import quantities
from evaluate_chinese_content import saved_entities


def read(f):
    return json.loads(f.read_text(encoding='utf8'))


def write(f,v):
    f.write_text(json.dumps(v, ensure_ascii=False, indent=2),encoding='utf8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(p):
    assert not (p/'freeze.json').exists()
    photos = {r['id']:r for r in read(p/'manifest.json')}
    gold=[]
    for line in (p/'manual.txt').read_text(encoding='utf8').splitlines():
        if not line.strip():
            continue
        key,*fields=line.split()
        entities=[dict(label={'d':'DOSE','f':'FREQ','t':'DURATION'}[v[0]],text=v[1:]) for v in fields]
        gold.append(dict(**photos[key],entities=entities))
    assert len(gold)==len({r['drug'] for r in gold})==16
    for other in HERE.glob('batch*/gold.json'):
        if {r['drug'] for r in gold} & {r['drug'] for r in read(other)}:
            raise ValueError('Repeated product')
    write(p/'gold.json',gold)
    code=[ROOT/'scripts/serve_reader.py',*sorted((ROOT/'src/yaomingbai').glob('photo_*.py'))]
    write(p/'freeze.json',dict(gold=digest(p/'gold.json'),code={x.name:digest(x) for x in code},
          prompt=hashlib.sha256(run.PROMPT.encode()).hexdigest(),score=digest(ROOT/'scripts/evaluate_chinese_numbers.py')))


def brief(counts):
    return ['%s %s'%(field,'~'.join(map(str,values))) for (field,values) in counts.elements()]


def score(p):
    assert digest(p/'gold.json')==read(p/'freeze.json')['gold']
    rows=[];totals={}
    for r in read(p/'gold.json'):
        g=quantities(r['entities'])
        assert digest(p/r['file'])==r['sha256']
        item=dict(id=r['id'],drug=r['drug'],gold=brief(g))
        for system in ('local','deepseek'):
            z=read(p/system/(r['id']+'.json'))
            assert z['image_sha256']==r['sha256']
            if system=='local':
                e=z['entities']
            else:
                e=saved_entities(dict(status='ok',raw_response=z['choices'][0]['message']['content']))
            q=quantities(e)
            counts=dict(tp=(g&q).total(),fp=(q-g).total(),fn=(g-q).total(),
                        exact=int(e is not None and q==g),n=1,unreadable=int(e is None))
            totals.setdefault(system,Counter()).update(counts)
            item[system]=dict(**counts,missing=brief(g-q),extra=brief(q-g))
        rows.append(item)
    write(p/'scores.json',dict(totals=totals,rows=rows))
    print(dict(totals))
    for row in rows:
        if not (row['local']['exact'] and row['deepseek']['exact']):
            print(row)


if __name__=='__main__':
    p=HERE/sys.argv[1]
    command=sys.argv[2]
    if command=='freeze':
        freeze(p)
    elif command=='score':
        score(p)
    else:
        assert digest(p/'gold.json')==read(p/'freeze.json')['gold']
        run.ROOT=p
        run.run(command)
