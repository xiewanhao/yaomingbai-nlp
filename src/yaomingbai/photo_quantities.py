"""Read numeric administration fields from OCR boxes and their printed headings."""
import re
from .photo_ner import FREQUENCY, RANGE
from .photo_regimen import UNIT


HEADER = re.compile(r'(?:每次|一次|单次|次|每日|一日|每天|单日|日|服用)?(?:用量|剂量)(?:[（(][^）)]+[）)])?$')
CELL = re.compile(rf'{RANGE}\s*(?:{UNIT}(?:[/／]次)?)?$', re.I)
SECTION = re.compile(r'(?:【|\[|^|\n)\s*(规\s*格|成\s*[份分]|包\s*装|用法用量|注意事项)\s*[]】:：]')
DAILY = re.compile(rf'\s*{RANGE}{UNIT}', re.I)
WEAR_TIME = re.compile(rf'(?:每贴(?:贴敷|敷|数)?|每次(?:贴敷|敷用|贴用))\s*({RANGE}\s*(?:个?小时|分钟))')
COURSE_LIMIT = re.compile(rf'(?:连续|持续)(?:使用|治疗|服用|用药)?(?:时间)?(?:不得超过|不宜超过|不超过|最多)({RANGE}(?:天|日|周|个月))')
REPEAT_COURSE = re.compile(rf'(?:可再用|重复|再服)({RANGE}个?疗程)')


def dose_tables(blocks):
    """Identify printed tables by a dose heading, a peer heading, and aligned cells."""
    for i, head in enumerate(blocks):
        label = head['text'].strip()
        if not HEADER.fullmatch(label):
            continue
        x, top, right, bottom = head['box']
        height = bottom - top
        if height <= 0:
            continue
        def on_header(b):
            return abs((b['box'][1]+b['box'][3]-top-bottom)/2) < 1.25*height
        peers = [b for b in blocks if on_header(b) and
                 re.fullmatch(r'(?:年龄|年齡|体重|次数|频次|给药次数)(?:[（(][^）)]+[）)])?', b['text'].strip())]
        if not peers:
            continue
        cx = (x+right)/2
        tolerance = min([abs(cx-(b['box'][0]+b['box'][2])/2)*0.43 for b in peers]+[(right-x)*0.8])
        def aligned(b):
            return abs((b['box'][0]+b['box'][2])/2-cx) <= tolerance
        unit = re.search(rf'[（(]({UNIT})[）)]', label, re.I)
        if not unit:
            for b in blocks[i+1:]:
                beside = (right-height*.5 <= b['box'][0] <= right+height*.5 and on_header(b))
                if (aligned(b) or beside) and abs(b['box'][1]-bottom) < height:
                    unit = re.fullmatch(rf'[（(]?({UNIT})[）)]?', b['text'].strip(), re.I)
                    if unit:
                        break
        if not unit:
            continue
        cells = []
        last_y = bottom
        for b in sorted(blocks, key=lambda b:b['box'][1]):
            if b['box'][1] < bottom-height*.25 or not aligned(b):
                continue
            if b['box'][1]-last_y > 3*height:
                break
            if CELL.fullmatch(b['text'].strip()):
                cells.append(b)
                last_y = b['box'][3]
            elif cells:
                break
        if len(cells) >= 2:
            freq = next((b for b in peers if b['text'] in ('次数','频次','给药次数')), None)
            yield cells, unit[1], freq, height


def order_table_notes(blocks):
    """Keep wrapped frequency notes contiguous instead of mixing in other columns."""
    ordered = list(blocks)
    for cells, _, freq, height in dose_tables(blocks):
        if freq is None:
            continue
        fx = (freq['box'][0]+freq['box'][2])/2
        notes = [b for b in blocks if cells[0]['box'][1]-height*.5 <= b['box'][1] <= cells[-1]['box'][3]
                 and b['box'][0]-height*.4 <= fx <= b['box'][2]+height*.4
                 and not CELL.fullmatch(b['text'])]
        if len(notes)<2:
            continue
        last = max(ordered.index(b) for b in notes+cells)
        ordered = ([b for b in ordered[:last+1] if b not in notes]
                   + sorted(notes,key=lambda b:b['box'][1]) + ordered[last+1:])
    return ordered


def refine_quantities(text, lines, entities):
    result = []
    # Product fronts often show only a net weight or count beside the manufacturer.
    front_only = bool(re.search(r'药业|制药|药厂|不展示包装',text)) and not re.search(
        r'用法|用量|剂量|口服[，。,:：]|外用[，。,:：]|一次|每次|一日|每日|每晚|每隔|涂于|滴入|分次',text)
    for entity in entities:
        a,b = entity['start'],entity['end']
        if entity['label'] in ('DOSE','FREQ','DURATION'):
            wear = WEAR_TIME.fullmatch(entity['text'])
            if wear:
                result.append(dict(label='DURATION', start=a+wear.start(1), end=a+wear.end(1),text=wear[1]))
                continue
        if entity['label']=='DURATION' and re.match(
                r'(?:后)?[，,、\s]*(?:症状)?(?:未见|未有|未|无)(?:明显)?(?:缓解|改善|好转)',text[b:b+30]):
            continue
        if entity['label']=='DOSE':
            if re.fullmatch(rf'\s*{RANGE}\s*(?:克|毫升|毫克|g|m[lL]|mg)\s*[/／]\s*(?:袋|支|瓶|盒)\s*',
                    entity['text']) and not re.search(r'每次|一次|日剂量|每公斤',text[max(0,a-12):a]):
                continue
            if front_only and re.fullmatch(rf'\s*{RANGE}\s*{UNIT}\s*',
                    text[text.rfind('\n',0,a)+1:text.find('\n',b) if '\n' in text[b:] else len(text)],re.I):
                continue
            # Restrict heading context to the current OCR line, plus a split heading.
            left = text.rfind('\n',0,a)+1
            prefix = text[left:a]
            prior = text[:max(0,left-1)].rsplit('\n',1)[-1]
            if re.fullmatch(r'[【\[]?\s*(?:规|成|包)\s*',prior):
                prefix = prior+prefix
            headings = list(SECTION.finditer(prefix))
            if headings and re.sub(r'\s','',headings[-1][1]) in ('规格','成份','成分','包装'):
                if not re.search(r'服用|每次|一次|给药|每公斤',prefix[headings[-1].end():]):
                    continue
        if entity['label']=='FREQ' and entity['text'] in ('一日','每日','每天') and DAILY.match(text[b:b+32]):
            continue
        result.append(entity)
    def replace(a,b,label,**fields):
        conflicts = [e for e in result if e['start']<b and a<e['end']]
        if any(e['start']<a or e['end']>b or e['label']!=label for e in conflicts):
            return
        for e in conflicts:
            result.remove(e)
        result.append(dict(start=a,end=b,text=text[a:b],label=label,**fields))
    blocks = [dict(line,text=text[line['start']:line['end']]) for line in lines]
    for cells, unit, _, _ in dose_tables(blocks):
        for cell in cells:
            a,b=cell['start'],cell['end']
            # A sequence tagger may join numeric age/weight cells to the dose
            # across OCR newlines. The printed column establishes the boundary.
            result = [e for e in result if not (e['label']=='DOSE' and e['start']<a
                      and a<e['end']<=b and re.fullmatch(r'[\d.\s~～—－-]+',text[e['start']:a]))]
            replace(a,b,'DOSE',**({'table_unit':unit} if re.fullmatch(RANGE,cell['text'].strip()) else {}))
    # Retain source offsets across wrapped lines when the entire frequency is printed.
    offsets = [i for i,c in enumerate(text) if c!='\n']
    flat = ''.join(text[i] for i in offsets)
    for pattern in (COURSE_LIMIT, REPEAT_COURSE):
        for m in pattern.finditer(flat):
            a,b=offsets[m.start(1)],offsets[m.end(1)-1]+1
            if b-a<=len(m[1])+1:
                replace(a,b,'DURATION')
    for m in FREQUENCY.finditer(flat):
        a,b = offsets[m.start()],offsets[m.end()-1]+1
        if '\n' in text[a:b] and b-a <= len(m[0])+3 and '次' in m[0]:
            replace(a,b,'FREQ')
    return sorted(result,key=lambda e:e['start'])
