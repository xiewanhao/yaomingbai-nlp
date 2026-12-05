"""English text-bound spans and conservative clause-local regimen links."""
import re

from .english_data import COUNT, NUM, PATTERNS

VALUE = rf'(?:{COUNT}|{NUM})'
UNIT = r'(?:micrograms?|milligrams?|mcg|µg|mg|mL|g|units?|tablets?|capsules?|puffs?|drops?)'
QUALIFIER = r'(?:\s*(?:/|per\s+)\s*(?:kg|m2|day)\b)*'
AMOUNT = rf'(?:{NUM}|{COUNT})\s*{UNIT}\b{QUALIFIER}'
RANGE = r'\s*(?:to|[-–/])\s*'
DOSE = re.compile(rf'(?<![\w.])(?:{AMOUNT}{RANGE}{AMOUNT}|{VALUE}{RANGE}{AMOUNT}|{AMOUNT})', re.I)
ROUTE = re.compile(PATTERNS['ROUTE'].pattern + r'|\b(?:PO|IV|IM|SC|subcutaneously|sublingually|rectally|inhale|swallow|into the affected eye)\b', re.I)
FREQ = re.compile(rf'\b(?:every {COUNT}(?:\s*(?:to|[-–])\s*{COUNT})?\s+(?:hours?|days?|weeks?)|'
                  r'BID|TID|QID|q\d+h|each (?:morning|evening|night)|with each meal|as needed|twice-daily)\b|' + PATTERNS['FREQ'].pattern, re.I)
CONTEXT = {
    'COND': re.compile(r'\b(?:if|unless|when)\s+[^,;.!?]{2,90}?(?=[,;.!?]|$)', re.I),
    'POP': re.compile(r'\b(?:pediatric patients|elderly patients|adults|children|neonates|pregnant (?:women|patients)|patients with (?:severe |moderate |mild )?(?:renal|hepatic) impairment)\b', re.I),
    'MODAL': re.compile(r'\b(?:do not exceed|do not|must not|should not|not recommended|contraindicated|avoid|withhold|discontinue|only if)\b', re.I),
}
ACTION = re.compile(r'\b(?:take|give|apply|swallow|inhale|administ\w*|dos(?:e|ed|age)|receiv\w*|treat\w*|increas\w*|reduc\w*|start\w*|inject\w*)\b', re.I)
NONADMIN = re.compile(r'\b(?:monitor\w*|check|recheck|store|storage|shelf life|stable|reconstitut\w*|follow.up|withhold|washout|contains?|concentration|dilute|supplied|strength)\b', re.I)
# Keep decimals intact. Split explicit changes of action including coordinated negative instructions.
BREAK = re.compile(r'[;!?\n]|\.(?=\s+[A-Z]|$)|\bthen\b|\b(?:and|but)\s+(?=(?:do not|monitor|store|take|give|increase|reduce|administer)\b)', re.I)


def make_span(text, start, end, label):
    return dict(start=start, end=end, text=text[start:end], label=label)


def clause_offsets(text):
    start = 0
    for match in BREAK.finditer(text):
        prefix = text[start:match.start()].strip()
        if match.group().lower() == 'then' and re.fullmatch(r'(?:if|when|unless)\b[^,;.!?]+,?', prefix, re.I):
            continue
        yield start, match.start()
        start = match.end()
    yield start, len(text)


CONCENTRATION_SUFFIX = re.compile(r'\s*/\s*(?:mL|dL|L|min|g|tablet|capsule)\b', re.I)


def enrich(text, learned):
    entities, cues, regimens = [], [], []
    for start, stop in clause_offsets(text):
        clause = text[start:stop]
        local = []
        for kind, regex in (('DOSE', DOSE), ('FREQ', FREQ), ('ROUTE', ROUTE), ('DURATION', PATTERNS['DURATION'])):
            for m in regex.finditer(clause):
                a,b = m.span(1 if kind == 'DURATION' else 0)
                prior = clause[:a]
                events = sorted((v.start(), allowed) for pattern, allowed in ((ACTION,True),(NONADMIN,False)) for v in pattern.finditer(prior))
                inactive = bool(events and not events[-1][1])
                if inactive or (kind == 'DOSE' and CONCENTRATION_SUFFIX.match(clause[b:])):
                    continue
                local.append(make_span(text,start+a,start+b,kind))
        # Use neural spans outside explicit grammar when supported by surrounding action.
        for item in learned:
            if not start <= item['start'] < item['end'] <= stop or NONADMIN.search(clause):
                continue
            if item['label']=='DOSE' and (not DOSE.fullmatch(item['text']) or not ACTION.search(clause)
                                         or CONCENTRATION_SUFFIX.match(text[item['end']:stop])):
                continue
            if not any(item['start'] < e['end'] and item['end'] > e['start'] for e in local):
                local.append(item)
        local.sort(key=lambda e:e['start'])
        context = [make_span(text,start+m.start(),start+m.end(),kind) for kind,pattern in CONTEXT.items() for m in pattern.finditer(clause)]
        entities.extend(local)
        cues.extend(context)
        if local or context:
            # A table or alternatives can contain multiple competing doses. Preserve evidence without pairing them.
            ambiguous = sum(e['label']=='DOSE' for e in local)>1 or bool(re.search(r'\bor\b|\btable\s+\d',clause,re.I))
            regimens.append(dict(start=start,end=stop,text=clause,context=context,
                                 status='needs_review' if ambiguous else 'clause_local',
                                 members=[] if ambiguous else local))
    return dict(text=text, entities=entities, context=cues, regimens=regimens)
