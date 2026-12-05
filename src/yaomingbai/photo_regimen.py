"""Resolve administration roles and their qualifiers in the original OCR coordinates."""
import re
from .photo_ner import NUMBER, RANGE

UNIT=r"(?:微克|毫克|毫升|克|片|粒|袋|丸|滴|贴|支|匙|喷|格|揿|胶囊|mL|ml|mg|g)"
CLOCK=r"(?:早餐|午饭|晚饭|三餐|饭|餐|睡|临睡|晨起|运动|手术|化疗|乘车(?:[（(]船[、，]机[）)])?)"
TIME=rf"(?:{RANGE}(?:个)?(?:小时|分钟|天)|半小时|一刻钟)"
PUNCT=r"[^。，,；;【】\[\]!?！？]"
PATTERNS=(
    ("POP",rf"(?:妊娠(?:期)?(?:前|头)?{RANGE}(?:个)?(?:月|周)(?:后|内)?|(?<=慎用，){NUMBER}个月以上)"),
    ("POP",rf"(?:便秘[、，]|大便|排便){PUNCT}{{0,12}}者(?=[，,。:：]|慎用|禁用)"),
    ("POP",r"(?:对[\w、和或及]{1,30}(?:过敏|有过敏史)[的之]?(?:患者|病人|者))"),
    ("POP",r"(?:[儿兒][量童]|婴幼儿|婴儿)(?=(?:必须|须)在成人)"),
    ("COND",r"(?:根据|视|依据)(?:大便|排便|病情|症状|耐受|疗效)(?:的)?(?:情况|状况|程度|轻重|改善情况)"),
    ("COND",r"(?:在)?(?:服药|治疗|用药|使用本品)(?:期间|过程中)(?=[，,。应请勿忌避禁])"),
    ("DURATION",rf"{RANGE}个疗程"),
    ("FREQ",rf"(?:每日|每天|一日|一天)(?:分|服|服用|使用|用药){RANGE}次"),
    ("FREQ",rf"{CLOCK}[前后]{TIME}(?:至{TIME})?"),
    ("FREQ",rf"(?:{CLOCK})[前后](?=还是|及睡前|或空腹|[？?]|[+＋])"),
    ("FREQ",rf"(?:再过)?{RANGE}(?:个)?小时后(?=再服|口服|再用|重复)"),
    ("DOSE",rf"(?:再服|服|以|吞服|冲服|嚼服|元素)(?P<value>{RANGE}{UNIT})(?!装)"),
    ("MODAL",r"(?:禁止|不得|不可|不能|切勿|严禁|不宜)(?:内服|口服|吞服|服用|使用)"),
    ("MODAL",r"(?:必须|须)在成人(?:的)?(?:监)?护下"),
    ("MODAL",r"只能(?=外用|局部使用)"),
)
COMPILED=[(label,re.compile(expr)) for label,expr in PATTERNS]


def regimen_entities(text,entities):
    offsets=[i for i,c in enumerate(text) if c!="\n"]
    flat="".join(text[i] for i in offsets)
    result=[]
    for e in entities:
        a,b=e["start"],e["end"]
        value=e["text"].replace("\n","")
        prefix=text[max(0,a-20):a].replace("\n","")
        suffix=text[b:b+20].replace("\n","")
        # Count drug administrations only, and discard units without a printed quantity.
        if e["label"]=="DOSE" and re.fullmatch(UNIT,value):continue
        if e["label"]=="FREQ" and re.search(r"大便|排便|通畅",prefix) and re.match(r"(?:为宜|者)",suffix):continue
        if e["label"]=="MODAL" and value=="仅供参考" and re.search(r"建议|消费者|反馈",prefix):continue
        if e["label"]=="FREQ" and "还是" in value:continue
        if e["label"] in ("ROUTE","MODAL") and prefix.endswith(("[","【")) and suffix.startswith(("]","】")):continue
        result.append(e)
    for label,pattern in COMPILED:
        for match in pattern.finditer(flat):
            left,right=match.span("value" if "value" in pattern.groupindex else 0)
            a,b=offsets[left],offsets[right-1]+1
            if b-a>right-left+1:continue
            overlaps=[e for e in result if e["start"]<b and a<e["end"]]
            if any(e["start"]<a or e["end"]>b for e in overlaps):continue
            if label=="DOSE" and any(e["label"]!="DOSE" for e in overlaps):continue
            result=[e for e in result if e not in overlaps]
            result.append(dict(start=a,end=b,label=label,text=text[a:b]))
    return sorted(result,key=lambda e:e["start"])
