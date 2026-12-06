"""Score readable numeric answers, including clearly attached equivalents in evidence.

Each prediction must state a number. Source text alone cannot create a prediction.
"""
import argparse
from collections import Counter
from pathlib import Path
import re
import unicodedata

from evaluate_photo_numeric import content_quantities, image_api, read, saved_entities, write


FREQUENCY = re.compile(r'^(?:(?:一日|每日|每天|一天|每周|每晚)\s*)?[\d.零一二两三四五六七八九十半~～至到—－-]+次$')
EQUIVALENT = re.compile(r'[（(]([^()（）]{1,50})[)）]')
UNIT = re.compile(r'毫[克升]|微克|毫摩尔|[克片粒袋丸包滴匙喷]|胶囊|瓶盖|(?<![a-z])(?:mmol|μmol|mg|ml|g)(?![a-z])',re.I)


def clean(text):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',text)).lower()


def answers(items, source=None):
    explicit = Counter()
    supported = []
    explicit_contexts = []
    for item in items or []:
        raw = item.get('text','')
        label = item.get('label','')
        if not isinstance(raw,str) or not isinstance(label,str):
            continue
        text = clean(raw)
        if FREQUENCY.fullmatch(text):
            label = 'FREQ'
        elif label not in ('DOSE','FREQ','DURATION') and '用量' in label and UNIT.search(text):
            label = 'DOSE'
        parts = [raw]
        if label=='DOSE':
            groups = list(EQUIVALENT.finditer(text))
            if groups and all(UNIT.search(group[1]) for group in groups):
                parts = [EQUIVALENT.sub('',text)]+[group[1] for group in groups]
        found = content_quantities([dict(label=label,text=value) for value in parts])
        explicit.update(found)
        if source is None:
            own_evidence = clean(item.get('evidence') or '')
        else:
            own_evidence = str(item['start'])
        for key in found.elements():
            explicit_contexts.append((key,own_evidence))
        if label!='DOSE' or len(found)!=1 or '(' in text or not text:
            continue
        if source is None:
            evidence = clean(item.get('evidence') or '')
        else:
            evidence = clean(source[item['start']:item['end']+55])
        # Only accept an equivalent that immediately follows the stated dose.
        loc = re.search(r'(?<![\d.])'+re.escape(text)+r'(?=\()', evidence)
        if not loc:
            continue
        equivalent = EQUIVALENT.match(evidence,loc.end())
        if equivalent and UNIT.search(equivalent[1]):
            extras=content_quantities([dict(label='DOSE',text=equivalent[1])])
            if source is not None:
                span = re.match(r'\s*[（(]\s*(?:约|约为|相当于)?\s*',source[item['end']:])
                if not span:
                    continue
                own_evidence = str(item['end']+span.end())
            supported.extend((key,own_evidence) for key in extras.elements())
    for key,context in supported:
        match = next((i for i,(other,quote) in enumerate(explicit_contexts) if key==other and
                      (quote==context or (source is None and quote and context and (quote in context or context in quote)))),None)
        if match is None:
            explicit[key]+=1
        else:
            explicit_contexts.pop(match)
    return explicit


def main(folder,systems,distinct=False):
    rows = []
    for row in read(folder/'gold.json'):
        target=content_quantities(row['entities'])
        if distinct:
            target=Counter(set(target))
        record={'id':row['id'],'n':target.total()}
        for system in systems:
            result=read(folder/system/(row['id']+'.json'))
            if result.get('image_sha256')!=row['sha256']:
                raise ValueError('Image hash mismatch: '+row['id'])
            if system in image_api.ENDPOINTS:
                entries=saved_entities(dict(status='ok',raw_response=result['choices'][0]['message']['content']))
                prediction=answers(entries)
            else:
                entries=result['entities']
                prediction=answers(entries,result['text'])
            if distinct:
                prediction=Counter(set(prediction))
            record[system]=dict(tp=(prediction&target).total(),fp=(prediction-target).total(),
                                fn=(target-prediction).total(),exact=int(entries is not None and prediction==target))
        rows.append(record)
    totals={s:{k:sum(r[s][k] for r in rows) for k in ('tp','fp','fn','exact')} for s in systems}
    write(folder/('scores-distinct.json' if distinct else 'scores-answer.json'),dict(totals=totals,rows=rows))
    print(totals)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('systems',nargs='+')
    parser.add_argument('--distinct',action='store_true',help='Count repeated identical numbers per image and field only once.')
    args=parser.parse_args()
    main(args.folder,args.systems,args.distinct)
