"""Training augmentation, deterministic, with v1 validation and test files preserved."""
from pathlib import Path
import hashlib
import itertools
import json
import random
import shutil

from yaomingbai.english_data import read_jsonl, tags_for, write_jsonl

base = Path('data/processed/english_v1')
out = Path('data/processed/english_v2')
out.mkdir(parents=True)
rng = random.Random(87)
rows = read_jsonl(base/'train.jsonl')
reserved = {r['text'].casefold() for split in ('train','validation','test') for r in read_jsonl(base/f'{split}.jsonl')}

def append(parts):
    text = ''.join(word for _,word in parts)
    if text.casefold() in reserved:
        return
    reserved.add(text.casefold())
    entities = []
    offset = 0
    for label, word in parts:
        if label:
            entities.append(dict(label=label,text=word,start=offset,end=offset+len(word)))
        offset += len(word)
    rows.append(dict(id=f'augment-{len(rows)}',text=text,entities=entities,tags=tags_for(text,entities),
                     group_id='synthetic-training',label_quality='synthetic_template'))

patterns = list(itertools.product(['2 tablets','8 mg','5 to 15 mg','2 puffs','1 drop','0.3 mg/kg','6/9 mg'],
                                  ['by mouth','PO','intravenously','subcutaneously','orally'],
                                  ['BID','every 4 hours','each morning','three times daily','TID','at bedtime'],
                                  ['5 days','two weeks','10 days','3 months']))
rng.shuffle(patterns)
for dose,route,freq,duration in patterns[:350]:
    append([('',rng.choice(['Give ','Administer ','The dose is '])),('DOSE',dose),('', ' '),
            ('ROUTE',route),('',' '),('FREQ',freq),('',rng.choice([' for ',' for at least ',' for up to '])),
            ('DURATION',duration),('','.')])
for n in range(2,33):
    for verb in ('Store the unopened vial','Monitor blood pressure','Check body weight'):
        append([('',f'{verb} daily for {n} days.')])
    append([('',f'Each capsule contains {n} mg of active ingredient.')])
    append([('',f'In patients weighing {n} kg, administer '),('DOSE','2 mg'),('',' '),('FREQ','once daily'),('','.')])
write_jsonl(out/'train.jsonl',rows)
manifest=json.loads((base/'manifest.json').read_text())
for split in ('validation','test'):
    shutil.copyfile(base/f'{split}.jsonl',out/f'{split}.jsonl')
from collections import Counter
manifest['splits']['train'].update(rows=len(rows),groups=len({r['group_id'] for r in rows}),
    entities=dict(Counter(e['label'] for r in rows for e in r['entities'])),
    sha256=hashlib.sha256((out/'train.jsonl').read_bytes()).hexdigest())
manifest['augmentation']='Synthetic spans by construction, seed 87. Added to training only.'
(out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
