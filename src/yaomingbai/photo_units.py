"""Extract explicitly printed numeric equivalents and bounds in administration clauses."""
import re

from .photo_ner import NUMBER, RANGE


UNIT = r'(?:mmol|μmol|mg|ml|g|毫克|毫升|克|毫摩尔|微摩尔|袋|包|丸|粒|片|支)(?:\s*[/／]\s*(?:kg|千克|公斤|天|日)){0,2}'
AMOUNT = rf'(?:{NUMBER}\s*{UNIT}\s*[-~～至到]\s*{NUMBER}\s*{UNIT}|{RANGE}\s*{UNIT})'
ADMIN = re.compile(rf'(?:每次|一次|起始剂量|常规剂量|维持剂量|单次剂量|最大日剂量|最大剂量|日剂量)(?:不应超过|不得超过|不超过|为|约为|约)?\s*({AMOUNT})',re.I)
CAP = re.compile(rf'(?:不应超过|不得超过|不超过)\s*({AMOUNT})',re.I)
PAIR = re.compile(rf'({AMOUNT})\s*[（(]\s*({AMOUNT})\s*[）)]',re.I)
MEAL = re.compile(r'(?:早|午|晚)餐时[一1]次(?=服用|口服)')


def read_volume_unit(word):
    if not re.search(r'剂量|每次|一次|每日|用量|最大',word):
        return word
    return re.sub(r'(?<=\d)m[1I](?=$|\s|[-~～至到，,。;；)）])','ml',word,flags=re.I)


def unit_entities(text, entities):
    positions = [i for i,c in enumerate(text) if c!='\n']
    flat = ''.join(text[i] for i in positions)
    result = []
    for item in entities:
        a,b = item['start'],item['end']
        if item['label']=='DURATION' and re.match(r'\s*(?:可|即可|才可)?(?:取得|达到|出现)(?:临床)?(?:效果|疗效)',text[b:b+20]):
            continue
        line = text[text.rfind('\n',0,a)+1:text.find('\n',b) if '\n' in text[b:] else len(text)]
        if item['label']=='DOSE' and re.fullmatch(rf'\s*{AMOUNT}用量\s*',line,re.I):
            continue
        result.append(item)

    def insert(a,b,label):
        a,b = positions[a],positions[b-1]+1
        overlaps = [e for e in result if e['start']<b and a<e['end']]
        if any(e['label'] not in ('FREQ','DOSE','DURATION') for e in overlaps):
            return
        for e in overlaps:
            result.remove(e)
        result.append(dict(start=a,end=b,text=text[a:b],label=label))

    for m in ADMIN.finditer(flat):
        insert(*m.span(1),'DOSE')
    for m in CAP.finditer(flat):
        clause = re.split('[。；;【】]',flat[max(0,m.start()-80):m.start()])[-1]
        if re.search('剂量|用量|服药|给药|服用|最大|mg|mmol|毫克|\\dg',clause,re.I):
            insert(*m.span(1),'DOSE')
    for m in PAIR.finditer(flat):
        a,b=positions[m.start(1)],positions[m.end(1)-1]+1
        if any(e['label']=='DOSE' and e['start']<b and a<e['end'] for e in result):
            insert(*m.span(1),'DOSE')
            insert(*m.span(2),'DOSE')
    for m in MEAL.finditer(flat):
        insert(*m.span(),'FREQ')
    return sorted(result,key=lambda e:e['start'])


def exclude_study_observations(text, entities):
    observations = [m.span() for m in re.finditer(
        r'在[^。；;【】]{0,32}(?:推荐|试验|研究)?剂量下[，,][^。；;【】]{0,90}(?:未见|观察到|安慰剂)',text)]
    return [e for e in entities if not (e['label'] in ('DOSE','FREQ','DURATION') and
            any(a<=e['start'] and e['end']<=b for a,b in observations))]
