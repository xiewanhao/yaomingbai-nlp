"""Evaluate Chinese checkpoints on fixed external labels; training never reads MMC."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from prepare_cn_transfer import OUT, RAW, OLD, drug_group, normalized, write_rows
from yaomingbai.external_eval import TYPES, digest, read_rows
from yaomingbai.metrics import bio_to_entities, entity_metrics
from yaomingbai.ner import encode_characters, collate_character_batch
from yaomingbai.predict import NERPredictor


def mapped_native(name, source_label, target, excluded, heldout):
    documents = read_rows(RAW / (name+'.json'))
    records, conflicts = {}, set()
    counts = Counter(raw=len(documents))
    for idx,r in enumerate(documents):
        text = r['text']
        g = drug_group(text) if name == 'wanchuang' else None
        if name == 'wanchuang' and g not in heldout:
            counts['outside_heldout_groups'] += 1
            continue
        if normalized(text) in excluded:
            counts['earlier_exact_text'] += 1
            continue
        assert len(r['labels']) == len(text)
        # Check native labels being projected have no orphan I tags in retained inputs.
        assert all(t!='I-'+source_label or (i and r['labels'][i-1] in ('I-'+source_label,'B-'+source_label))
                   for i,t in enumerate(r['labels']))
        entities=[dict(start=a,end=b,label=target,text=text[a:b]) for a,b,t in bio_to_entities(r['labels']) if t==source_label]
        if text in records:
            counts['duplicate_text'] += 1
            if records[text]['entities'] != entities:
                conflicts.add(text)
        else:
            records[text]=dict(id=f'{name}-{idx}',text=text,entities=entities,group_id=g)
    counts['conflicting_duplicate_groups']=len(conflicts)
    for text in conflicts:
        del records[text]
    return list(records.values()),dict(counts)


def grams(text):
    text = normalized(text)
    return {text[i:i+3] for i in range(len(text)-2)} or {text}


@torch.inference_mode()
def predict(predictor,rows):
    results = {}
    batch = []

    def flush():
        if not batch:
            return
        inputs = collate_character_batch([e for _,e in batch],predictor.tokenizer.pad_token_id)
        inputs={k:v.to(predictor.device) for k,v in inputs.items()}
        with torch.autocast(device_type='cuda',dtype=predictor.amp_dtype):
            paths = predictor.model(**inputs,return_predictions=True).predictions
        for (row,_),path in zip(batch,paths):
            tags=[predictor.model.id2label[n] for n in path]
            assert len(tags)==len(row['text'])
            results[row['id']] = [dict(start=a,end=b,label=t,text=row['text'][a:b]) for a,b,t in bio_to_entities(tags)]
        batch.clear()

    for row in rows:
        enc = encode_characters(row['text'],predictor.tokenizer,max_length=256)
        if enc['truncated']:
            results[row['id']]=predictor.predict(row['text'])['entities']
        else:
            batch.append((row,enc))
            if len(batch)==8:
                flush()
    flush()
    return results


def tags(text, spans, kinds):
    seq=['O']*len(text)
    for s in spans:
        if s['label'] in kinds:
            a,b,t=s['start'],s['end'],s['label']
            assert text[a:b]==s['text'] and all(x=='O' for x in seq[a:b])
            seq[a:b]=['B-'+t]+['I-'+t]*(b-a-1)
    return seq


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    heldout=set(json.loads((OUT/'source_split.json').read_text(encoding='utf8'))['test'])
    reviewed=read_rows(OUT/'test.jsonl')
    base=[r['text'] for s in ('train','validation','test') for r in read_rows(OLD/(s+'.jsonl'))]
    base += [r['text'] for s in ('train','validation') for r in read_rows(OUT/('reviewed_'+s+'.jsonl'))]
    excluded={normalized(t) for t in base}
    assert not (excluded & {normalized(r['text']) for r in reviewed})
    sets=[grams(t) for t in excluded]
    near=set()
    for r in reviewed:
        g=grams(r['text'])
        if any(len(g&h)>=.8*len(g|h) for h in sets if .8*len(g)<=len(h)<=len(g)/.8):
            near.add(r['id'])
    wc,wc_audit=mapped_native('wanchuang','人群','POP',excluded,heldout)
    mmc,mmc_audit=mapped_native('mmc','Amount','DOSE',excluded,heldout)
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    predictor=NERPredictor(args.model,device='cuda',batch_size=8)
    results={}
    for name,rows,kinds in [('reviewed7',reviewed,TYPES),('wanchuang_population',wc,['POP']),('mmc_dosage',mmc,['DOSE'])]:
        preds=predict(predictor,rows)
        def score(items):
            return entity_metrics([tags(r['text'],r['entities'],kinds) for r in items],
                                  [tags(r['text'],preds[r['id']],kinds) for r in items],entity_types=kinds)
        results[name]=score(rows)
        if name=='reviewed7':
            results['reviewed7_below_similarity_0.8']=score([r for r in rows if r['id'] not in near])
        write_rows(args.output/(name+'.jsonl'),[dict(id=r['id'],group_id=r['group_id'],source_text_sha256=digest(r['text'].encode()),
            reference=r['entities'],prediction=[e for e in preds[r['id']] if e['label'] in kinds]) for r in rows])
        print(name,len(rows),results[name]['f1'],flush=True)
    report=dict(results=results,model_sha256=digest((args.model/'model.pt').read_bytes()),model=str(args.model),
        reviews_sha256=digest((OUT/'test.jsonl').read_bytes()),wc_audit=wc_audit,mmc_audit=mmc_audit,
        near_duplicate_review_ids=sorted(near),native_heldout_groups=len({r['group_id'] for r in wc}))
    (args.output/'metrics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')


if __name__=='__main__':
    main()
