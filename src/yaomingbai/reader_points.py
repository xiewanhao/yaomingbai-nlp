"""Build reader-facing, source-backed statements without changing NER predictions."""
import re

INDICATION = {'功能主治', '主治功能', '适应症', '适应证', '功能与主治', '作用与用途',
              'indications', 'indications and usage', 'uses'}
CONTRA = {'禁忌', '禁忌症', '禁忌证', 'contraindications', 'do not use'}
CAUTION = {'注意事项', '警告', '用药注意', 'warnings', 'precautions', 'warnings and precautions'}
SPECIAL = {'儿童用药', '老年用药', '老年患者用药', '孕妇及哺乳期妇女用药', '孕妇及哺乳期女性用药',
           '特殊人群用药', 'pediatric use', 'geriatric use', 'pregnancy', 'lactation'}
OTHER = {'药品名称', '成份', '成分', '性状', '规格', '用法用量', '不良反应', '药物相互作用',
         '贮藏', '包装', '有效期', '执行标准', '批准文号', '生产企业', '药理毒理', '药代动力学',
         'adverse reactions', 'drug interactions', 'dosage and administration', 'directions',
         'active ingredient', 'inactive ingredients', 'other information'}
_HEADINGS = '|'.join(map(re.escape, sorted(INDICATION | CONTRA | CAUTION | SPECIAL | OTHER, key=len, reverse=True)))
HEADER = re.compile(r'【([^【】]{1,32})】|\[([^\[\]\n]{1,32})\]|(?<![^\s。；;])(' + _HEADINGS +
                    r')(?=[ \t]*(?:[:：]|\r?$))[ \t]*[:：]?', re.I | re.M)
BREAK = re.compile(r'[。；;！？!?]+|(?<!\d)\.(?=\s|$)')
# OCR can drop the dot between the ordinal and a sentence. Only remove a bare
# number before a recognizable clause opening, never before a unit or age.
_CLAUSE_START = (r'忌|[总忌]烟|不宜|不得|不适用|禁止|请|如有|如果|如正|如与|应在|'
                 r'服药|服用|使用本品|本品|发热|体温|风寒|高血压|儿童|孕妇|哺乳期|'
                 r'老年|运动员|过敏体质|对本品|严格按|打开|避免|注意')
_ORDINAL = r'(?:\d{1,2}|[一二三四五六七八九十]{1,3})'
_EXPLICIT = (r'(?:[（(]' + _ORDINAL + r'[)）]|' + _ORDINAL +
             r'(?:[、](?![ \t]*\d)|[.．](?![ \t]*\d)|[)）]))')
_ITEM_START = r'(?<![^\n。；;！？!?])[ \t：:]*'
LIST_MARKER = re.compile(_ITEM_START + r'(?:' + _EXPLICIT +
                         r'|[①-⑳]|\d{1,2}[ \t]*(?=' + _CLAUSE_START + r'))[ \t]*'
                         r'|(?<=[ \t，,])' + _EXPLICIT + r'[ \t]*(?=' + _CLAUSE_START + r')')
ACTION = re.compile(r'慎用|禁用|忌用|忌服|忌食|忌烟|禁忌|禁止|不(?:适用|宜|得|能|可|建议)|避免|'
                    r'指导下|监护下|遵医嘱|咨询|就医|就诊|停药|须|应当|不得超过|请勿|'
                    r'\b(?:do not|must not|avoid|contraindicated|not recommended|consult|supervis\w*|caution)\b', re.I)
PROHIBITION = re.compile(r'禁用|忌用|忌服|禁止|忌[烟酒食口服]|不宜|不得|不可|不适用|请勿|避免|'
                         r'\b(?:do not|must not|avoid|contraindicated)\b', re.I)
PERSON = re.compile(r'患者|病人|儿童|小儿|婴幼儿|孕妇|妊娠|哺乳期|老年|年老|运动员|过敏者|体质者|'
                    r'严重者|感冒者|感者|人群|\b(?:patients?|children|infants?|elderly|pregnant|athletes?)\b', re.I)
STORAGE = re.compile(r'(?:放在|置于|放置|置放|放于).*?(?:儿童|小儿).*?(?:接触|触及)|keep out of reach', re.I)
USAGE = {'DOSE', 'FREQ', 'ROUTE', 'DURATION'}


def sections(text):
    start, title = 0, ''
    for hit in HEADER.finditer(text):
        yield title, start, hit.start()
        raw = next(v for v in hit.groups() if v).strip()
        title = raw.lower() if raw.isascii() else ''.join(raw.split())
        start = hit.end()
    yield title, start, len(text)


def sentences(text, start, end, section):
    # Use offsets into the unmodified OCR text so a click still locates the
    # same characters even when the display omits a printed list number.
    body = text[start:end]
    separators = list(BREAK.finditer(body))
    if section in CAUTION | SPECIAL | CONTRA or not section:
        separators.extend(LIST_MARKER.finditer(body))
    base = start
    for match in sorted(separators, key=lambda m: m.start()):
        if start < base + match.start():
            yield start, base + match.start()
        start = max(start, base + match.end())
    if start < end:
        yield start, end


def clauses(text, start, end):
    """Split only after a complete action, when the next clause has its own subject."""
    origin = start
    for mark in re.finditer(r'[,，]|\n', text[origin:end]):
        pivot = origin + mark.start()
        left = text[start:pivot]
        right = text[pivot+1:end]
        next_action = ACTION.search(right)
        if not next_action:
            continue
        separate_line = (mark[0] == '\n' and
                         not left.rstrip().endswith(('、', '，', ',', '及', '和', '或', '与', '：', ':')) and
                         PERSON.match(right.lstrip()))
        last_phrase = re.split(r'[,，\n]', left)[-1]
        if PERSON.search(right[:next_action.start()]) and (ACTION.search(last_phrase) or separate_line):
            yield start, pivot
            start = pivot + 1
    yield start, end


def reader_points(text, entities):
    points = [dict(e) for e in entities if e['label'] in USAGE]
    cues = [e for e in entities if e['label'] in ('POP', 'MODAL', 'COND')]
    seen = set()

    def add(kind, start, end, section):
        piece = text[start:end]
        start += len(piece) - len(piece.lstrip(' \t\r\n：:，,'))
        end -= len(piece) - len(piece.rstrip())
        if end <= start:
            return
        raw = text[start:end]
        key = kind, section, re.sub(r'\s+', '', raw)
        if key not in seen:
            seen.add(key)
            points.append(dict(label=kind, text=raw, start=start, end=end, section=section))

    for section, a, b in sections(text):
        if section in INDICATION:
            # Keep disease, diagnostic qualifiers and their symptom list together.
            body = text[a:b]
            # Remove a separate introductory effect sentence only when the next
            # complete sentence begins with a positive indication.
            purpose = re.search(r'[。]\s*(?=适用于|用于|主治)', body)
            add('INDICATION', a + (purpose.end() if purpose else 0), b, section)
            continue
        if section and section not in CONTRA | CAUTION | SPECIAL | {'用法用量','directions','dosage and administration','药物相互作用','drug interactions'}:
            continue
        for s, e in sentences(text, a, b, section):
            for x, y in clauses(text, s, e):
                value = text[x:y].strip()
                if not value:
                    continue
                if not section and '请仔细阅读说明书' in value:
                    continue
                tags = {item['label'] for item in cues if x <= item['start'] and item['end'] <= y}
                has_action = bool(ACTION.search(value)) or 'MODAL' in tags
                if section in SPECIAL or (has_action and not STORAGE.search(value) and
                                           ('POP' in tags or PERSON.search(value))):
                    add('SPECIAL', x, y, section)
                elif section in CONTRA:
                    add('CONTRA', x, y, section)
                elif PROHIBITION.search(value) and not STORAGE.search(value):
                    add('RESTRICTION', x, y, section)
                elif section in CAUTION or has_action or 'COND' in tags:
                    add('NOTE', x, y, section)
                elif not section and re.match(r'^(?:适用于|用于治疗|indicated for\b)', value, re.I):
                    add('INDICATION', x, y, section)
    return sorted(points, key=lambda p: (p['start'], p['end']))
