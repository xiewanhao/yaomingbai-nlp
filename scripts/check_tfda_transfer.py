"""Blind reference check, exact Unicode offsets and script-normalization ablation."""
from pathlib import Path
import json
import re
import zipfile

from prepare_cn_transfer import RAW, OUT, write_rows
from evaluate_cn_transfer import tags
from yaomingbai.external_eval import TYPES, digest, read_rows
from yaomingbai.metrics import entity_metrics
from yaomingbai.predict import NERPredictor


def main():
    path=OUT/'tfda_blind.jsonl'
    assert digest(path.read_bytes())=='4dbd8b502c26fe2e32f33686b8b4dfc66041c149ad4195e9cc04357c2945eccb'
    rows=read_rows(path)
    archive=RAW/'tfda_36.zip'
    assert digest(archive.read_bytes())=='c3b852bcbc34ffc02bbbb0f042a8c31990a67fd56a1673244b3ec6790aec739e'
    with zipfile.ZipFile(archive) as z:
        source={r['許可證字號']:r for r in json.loads(z.read('36_5.json').decode('utf-8-sig'))}
    ref=Path('data/curation/tfda_transfer_annotations.txt')
    lines=ref.read_text(encoding='utf8').splitlines()
    assert len(rows)==len(lines)==len({r['ingredient'] for r in rows})
    kinds=dict(D='DOSE',F='FREQ',T='DURATION',R='ROUTE',P='POP',M='MODAL',C='COND')
    gold=[]
    for i,(row,line) in enumerate(zip(rows,lines)):
        original=source[row['id']]['用法用量']
        a=row['offset']
        assert original[a:a+len(row['text'])]==row['text']
        idx,*entries=line.split()
        assert i==int(idx)
        spans=[]
        for e in entries:
            word,_,nth=e[1:].replace('␣',' ').partition('#')
            hits=list(re.finditer(re.escape(word),row['text']))
            assert hits,(i,word)
            if nth:
                hits=[hits[int(nth)-1]]
            spans.extend(dict(start=m.start(),end=m.end(),text=word,label=kinds[e[0]]) for m in hits)
        row['entities']=sorted(spans,key=lambda s:s['start'])
        gold.append(tags(row['text'],spans,TYPES))
    write_rows(OUT/'tfda_reviewed.jsonl',rows)
    out=Path('reports/cn_transfer')
    results={}
    for name,model in [('baseline','yaomingbai-ner-v2-silver-dev-b8'),('adapted','yaomingbai-crf-wanchuang-pilot')]:
        for norm in (False,True):
            variant=name+('_t2s' if norm else '')
            predictor=NERPredictor(Path('models')/model/'best',device='cuda',normalize_traditional=norm)
            predictions=[]
            evidence=[]
            for row in rows:
                spans=predictor.predict(row['text'])['entities']
                predictions.append(tags(row['text'],spans,TYPES))
                evidence.append(dict(id=row['id'],reference=row['entities'],prediction=spans))
            results[variant]=entity_metrics(gold,predictions,entity_types=TYPES)
            write_rows(out/f'tfda_{variant}.jsonl',evidence)
            print(variant,results[variant]['f1'],flush=True)
    (out/'tfda_metrics.json').write_text(json.dumps(results,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
