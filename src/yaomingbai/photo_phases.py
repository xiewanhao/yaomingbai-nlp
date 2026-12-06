"""Quantity boundaries in weight-based regimens, treatment phases and preparation notes."""
import re

from .photo_ner import RANGE
from .photo_regimen import UNIT


WEIGHT = re.compile(rf'(?:剂量|用量|给药)?按体重\s*({RANGE}\s*{UNIT}\s*[/／]\s*(?:kg|公斤|千克))',re.I)
INTERVAL = re.compile(rf'(每(?:隔)?\s*{RANGE}\s*小时)\s*(?:给药|口服|服用)?\s*({RANGE}\s*{UNIT})(?:\s*[（(]\s*({RANGE}\s*{UNIT})\s*[）)])?',re.I)
PHASE = re.compile(rf'(?:最初|起始|开始的|初始阶段)\s*({RANGE}\s*(?:天|日|周))')
HEADING = re.compile(r'[【\[]\s*([^】\]\n]{1,12})\s*[】\]]|(?:^|\n)\s*(冲泡方法|冲调方法|配制方法|用量说明)\s*(?=\n)')


def phase_entities(text, entities):
    headings = [(m.end(),re.sub(r'\s+','',m[1] or m[2])) for m in HEADING.finditer(text)]
    result = []
    for entity in entities:
        a = entity['start']
        if entity['label']=='DOSE':
            before = [(pos,title) for pos,title in headings if pos<=a]
            if before:
                pos,title = before[-1]
                if title in ('规格','包装','成份','成分','冲泡方法','冲调方法','配制方法') and not re.search(
                        r'每次|一次|每日|一日|用法用量|服用方法',text[pos:a]):
                    continue
        result.append(entity)
    # Permit real line wraps inside a pattern, while retaining offsets on source characters.
    offsets=[i for i,c in enumerate(text) if c!='\n']
    flat=''.join(text[i] for i in offsets)
    for pattern,labels in ((WEIGHT,('DOSE',)),(INTERVAL,('FREQ','DOSE','DOSE')),(PHASE,('DURATION',))):
        for match in pattern.finditer(flat):
            for i,label in enumerate(labels,1):
                if not match[i]:
                    continue
                a,b=offsets[match.start(i)],offsets[match.end(i)-1]+1
                if b-a>len(match[i])+2:
                    continue
                overlap=[e for e in result if e['start']<b and a<e['end']]
                if any(e['label'] not in ('DOSE','FREQ','DURATION') for e in overlap):
                    continue
                result=[e for e in result if e not in overlap]
                result.append(dict(start=a,end=b,text=text[a:b],label=label))
    return sorted(result,key=lambda e:e['start'])
