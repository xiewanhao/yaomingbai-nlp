"""Read numeric administration fields from OCR boxes and their printed headings."""
import re
from .photo_ner import FREQUENCY, RANGE
from .photo_regimen import UNIT


HEADER = re.compile(r'(?:每次|一次|单次|次|每日|一日|每天|单日|日|服用)?(?:用药量|用量|剂量)(?:[（(][^）)]+[）)])?$')
CELL = re.compile(rf'{RANGE}\s*(?:{UNIT}(?:[/／]次)?)?$', re.I)
SECTION = re.compile(r'(?:【|\[|^|\n)\s*(规\s*格|成\s*[份分]|包\s*装|用法用量|注意事项)\s*[]】:：]')
DAILY = re.compile(rf'\s*{RANGE}{UNIT}', re.I)
DAILY_AMOUNT = re.compile(rf'(?:每日|一日|每天)(?:总用量|总剂量|总量|用量|剂量)?(?:为)?\s*({RANGE}\s*{UNIT})(?![/／])', re.I)
WEAR_TIME = re.compile(rf'(?:每贴(?:贴敷|敷|数)?|每次(?:贴敷|敷用|贴用))\s*({RANGE}\s*(?:个?小时|分钟))')
COURSE_LIMIT = re.compile(rf'(?:连续|持续)(?:使用|治疗|服用|用药)?(?:时间)?(?:一般)?(?:不得超过|不宜超过|不超过|最多)({RANGE}(?:天|日|周|个月))')
REPEAT_COURSE = re.compile(rf'(?:可再用|重复|再服)({RANGE}个?疗程)')
DOSE_PAREN = re.compile(rf'(?:一次|每次)\s*{RANGE}\s*(?:{UNIT}|包)\s*[（(]([^（）()。]{{1,40}})[）)]',re.I)
ALT_AMOUNT = re.compile(rf'({RANGE}\s*(?:小药匙|药匙|毫升|毫克|微克|公斤|克|片|袋|粒|丸|包|滴|喷|mg|ml))',re.I)
DOSE_RATIO = re.compile(r'(?:预防剂量|用量|剂量)(?:是|为|相当于)(?:通常|成人|常用|治疗)?(?:剂量|用量|量)的\s*(\d+[/／]\d+)')


def dose_tables(blocks):
    """Identify printed tables by a dose heading, a peer heading, and aligned cells."""
    for i, head in enumerate(blocks):
        label = re.sub(r'\s+', '', head['text'])
        # A narrow scanned column can lose the opening bracket and the final 量.
        label = re.sub(rf'^((?:一日|每日|一次|每次)用)({UNIT})[）)]$',r'\1量（\2）',label,flags=re.I)
        if not HEADER.fullmatch(label):
            continue
        x, top, right, bottom = head['box']
        height = bottom - top
        if height <= 0:
            continue
        def on_header(b):
            return abs((b['box'][1]+b['box'][3]-top-bottom)/2) < 1.25*height
        peers = [b for b in blocks if on_header(b) and
                 re.fullmatch(r'(?:年龄|年齡|体重|(?:一日|每日|给药)?次数|频次)(?:[（(][^）)]+[）)])?', b['text'].strip())]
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
        if not unit and len(cells)>=2:
            units = [re.fullmatch(rf'{RANGE}\s*({UNIT})',b['text'].strip(),re.I) for b in cells]
            if all(units) and len({m[1].lower() for m in units})==1:
                unit = units[0]
        if cells and unit:
            freq = next((b for b in peers if re.fullmatch(r'(?:一日|每日|给药)?次数|频次',b['text'])), None)
            yield cells, unit[1], freq, height


def missing_dose_boxes(blocks):
    """Locate empty cells between two read doses using a neighbouring numeric column."""
    for cells, _, _, height in dose_tables(blocks):
        # A faint dose at the end of a table can be absent from the detector.
        # Use two independently printed neighbouring columns to locate its row.
        last = cells[-1]['box']
        center = (last[0]+last[2])/2
        row_y = (last[1]+last[3])/2
        for peer in sorted(blocks,key=lambda b:b['box'][1]):
            px,py,pr,pb = peer['box']
            cy = (py+pb)/2
            if not .60*height < cy-row_y < 2.1*height or not 0 < center-pr <= .24:
                continue
            if not re.fullmatch(RANGE,peer['text'].strip()):
                continue
            row = [b for b in blocks if abs((b['box'][1]+b['box'][3])/2-cy)<height*.45]
            if any(b['box'][0]<=center<=b['box'][2] for b in row):
                continue
            if not any(b['box'][2]<px and re.fullmatch(RANGE,b['text'].strip()) for b in row):
                continue
            half = max((last[2]-last[0])*.9,height*.9)
            yield [max(0,center-half),max(0,py),min(1,center+half),min(1,pb)]
            row_y = cy
        for above, below in zip(cells, cells[1:]):
            x1,y1,x2,y2 = above['box']
            bx,by,br,bb = below['box']
            cy = (y1+y2+by+bb)/4
            cx = (x1+x2+bx+br)/4
            if not 1.5*height < (by+bb-y1-y2)/2 < 2.75*height:
                continue
            row = [b for b in blocks if abs((b['box'][1]+b['box'][3])/2-cy)<height*.42]
            if any(b['box'][0] <= cx <= b['box'][2] for b in row):
                continue
            if not any(re.fullmatch(RANGE,b['text'].strip()) and 0<cx-b['box'][2]<.18 for b in row):
                continue
            halfwidth = max(x2-x1,br-bx)*.9
            yield [cx-halfwidth,cy-height*.33,cx+halfwidth,cy+height*.33]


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


def reading_columns(blocks):
    """Read continuous two-column paragraphs separately; keep full-width bands in place."""
    barcode = [b for b in blocks if re.fullmatch(r'\d{6,}', b['text']) and
               b['box'][3]-b['box'][1] > 2*(b['box'][2]-b['box'][0])]
    rows = [b for b in blocks if b not in barcode]
    if not rows:
        return barcode
    left = min(b['box'][0] for b in rows)
    right = max(b['box'][2] for b in rows)
    def paragraphs(gutter, side):
        return [b for b in rows if len(b['text']) >= 6 and
                (b['box'][2]<=gutter if side=='left' else b['box'][0]>=gutter) and
                b['box'][2]-b['box'][0] > .12*(right-left)]
    def balance(gutter):
        return min(len(paragraphs(gutter,'left')),len(paragraphs(gutter,'right'))) - sum(
            b['box'][0]<gutter<b['box'][2] for b in rows)
    gutter = max((left+(right-left)*i/100 for i in range(43,58)), key=balance)
    if balance(gutter)<4:
        return rows+barcode
    result, band = [], []
    def flush():
        if band:
            result.extend(sorted(band,key=lambda b:b['box'][0]>=gutter))
            band.clear()
    for b in rows:
        if b['box'][0] < gutter < b['box'][2]:
            flush()
            result.append(b)
        else:
            band.append(b)
    flush()
    return result+barcode


def daily_amounts(text, entities):
    result = list(entities)
    for match in DAILY_AMOUNT.finditer(text):
        a,b = match.span(1)
        overlaps = [e for e in result if e['start'] < b and a < e['end']]
        if any(e['label'] != 'DOSE' or e['start'] < a or e['end'] > b for e in overlaps):
            continue
        result = [e for e in result if e not in overlaps]
        result.append(dict(start=a,end=b,label='DOSE',text=text[a:b]))
    return sorted(result, key=lambda e:e['start'])


def refine_quantities(text, lines, entities):
    result = []
    # Product fronts often show only a net weight or count beside the manufacturer.
    front_only = bool(re.search(r'药业|制药|药厂|不展示包装',text)) and not re.search(
        r'用法|用量|剂量|口服[，。,:：]|外用[，。,:：]|一次|每次|一日|每日|每晚|每隔|涂于|滴入|分次',text)
    for entity in entities:
        a,b = entity['start'],entity['end']
        if entity['label']=='DURATION' and (text[max(0,a-4):a].endswith('按摩') or
                re.search(r'(?:批准文号|国药准字)[^。\n]{0,16}$',text[max(0,a-28):a])):
            continue
        if entity['label']=='DURATION' and re.search(r'(?:有效期|保质期)[】\]：:\s]*(?:为)?\s*$',text[max(0,a-12):a]):
            continue
        if entity['label'] in ('DOSE','FREQ','DURATION'):
            wear = WEAR_TIME.fullmatch(entity['text'])
            if wear:
                result.append(dict(label='DURATION', start=a+wear.start(1), end=a+wear.end(1),text=wear[1]))
                continue
        if entity['label']=='DURATION' and re.match(
                r'(?:后)?[，,、\s]*(?:如)?(?:症状)?(?:未见|未有|未|无)(?:明显)?(?:缓解|改善|好转)',text[b:b+30]):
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
    for cells, unit, freq, height in dose_tables(blocks):
        for cell in cells:
            a,b=cell['start'],cell['end']
            result = [e for e in result if not (e['label'] in ('DOSE','FREQ') and
                      e['start']<b and a<e['end'] and (e['start']<a or e['end']>b))]
        if freq:
            for block in blocks:
                if not cells[0]['box'][1]-height <= block['box'][1] <= cells[-1]['box'][3]:
                    continue
                if not re.fullmatch(rf'(?:一日|每日|日)?{RANGE}次',block['text']):
                    continue
                if abs(sum(block['box'][::2])/2-sum(freq['box'][::2])/2)<max(height,freq['box'][2]-freq['box'][0]):
                    replace(block['start'],block['end'],'FREQ')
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
    for m in re.finditer(rf'(?:涂抹|涂搽|涂擦|涂茶|涂上)(薄?{RANGE}层)|(?:粒胶囊|片药片)加({RANGE}(?:袋|包|粒))',flat):
        group = m.lastindex
        a,b = offsets[m.start(group)], offsets[m.end(group)-1]+1
        if b-a <= len(m[group])+1:
            replace(a,b,'DOSE')
    for m in DOSE_PAREN.finditer(flat):
        for alt in ALT_AMOUNT.finditer(m[1]):
            a=offsets[m.start(1)+alt.start()]
            b=offsets[m.start(1)+alt.end()-1]+1
            if b-a<=len(alt[0])+1:
                replace(a,b,'DOSE')
    for m in DOSE_RATIO.finditer(flat):
        a,b=offsets[m.start(1)],offsets[m.end(1)-1]+1
        if b-a<=len(m[1])+1:
            replace(a,b,'DOSE')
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
