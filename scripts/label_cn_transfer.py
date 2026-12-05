"""Materialize the reviewed, pre-inference labels and seed-fixed replay training mix."""
from collections import defaultdict
import json
import random
import re
import shutil
from prepare_cn_transfer import OUT, OLD, write_rows, normalized
from yaomingbai.external_eval import digest, read_rows, bio_to_entities


def main():
    from pathlib import Path
    passage_path = OUT/'blind_passages.jsonl'
    assert digest(passage_path.read_bytes()) == '114ea4dc377b58513b3578d1fbccfaca74fe75b5268a9bc670c7c70fbed24566'
    rows = read_rows(passage_path)
    labels_path = Path('data/curation/cn_transfer_annotations.txt')
    lines = labels_path.read_text(encoding='utf8').splitlines()
    assert len(lines)==len(rows)
    kinds = dict(D='DOSE',F='FREQ',T='DURATION',R='ROUTE',P='POP',M='MODAL',C='COND')
    splits = defaultdict(list)
    for i,(row,line) in enumerate(zip(rows,lines)):
        index,*entries=line.split()
        assert int(index)==i
        text=row['text']
        entities=[]
        for entry in entries:
            word=entry[1:].replace('␣',' ')
            hits=list(re.finditer(re.escape(word),text))
            if not hits:
                raise ValueError((index,word))
            entities.extend(dict(start=m.start(),end=m.end(),text=word,label=kinds[entry[0]]) for m in hits)
        tags=['O']*len(text)
        for e in sorted(entities,key=lambda x:x['start']):
            a,b,t=e['start'],e['end'],e['label']
            assert tags[a:b]==['O']*(b-a),(i,e)
            tags[a:b]=['B-'+t]+['I-'+t]*(b-a-1)
        assert len(bio_to_entities(tags))==len(entities)
        row.update(tags=tags,entities=sorted(entities,key=lambda x:x['start']),label_quality='assistant_reviewed_before_inference',
                   source_dataset='WanChuang/cn_ner',group_id='wc:'+row['group_id'])
        splits[row['split']].append(row)
    for k,v in splits.items():
        write_rows(OUT/('reviewed_'+k+'.jsonl'),v)
    replay = read_rows(OLD/'train.jsonl')
    rng=random.Random(551117)
    replay=rng.sample(replay,512)
    training=replay+[dict(r,id=r['id']+f'-rep{n}') for n in range(3) for r in splits['train']]
    rng.shuffle(training)
    write_rows(OUT/'train.jsonl',training)
    write_rows(OUT/'validation.jsonl',splits['validation'])
    write_rows(OUT/'test.jsonl',splits['test'])
    shutil.copyfile(OLD/'labels.json',OUT/'labels.json')
    print('reviewed', {k:len(v) for k,v in splits.items()}, 'replay',len(replay))


if __name__=='__main__':
    main()
