"""Resolve OCR-distorted cues using nearby administration verbs and section context."""
import re
from .photo_ner import NUMBER,RANGE

PREP=re.compile(r"^(?:请)?[\u3400-\u9fff]{0,5}阅读(?:盒内|本|使用)?说[明朗]书")
RETAIL=re.compile(r"查询|防伪|验证码|扫码|客户|积分|快递|客服电话")
AGE=rf"(?:{RANGE}岁(?:以上|以下|以内)|周岁以内)"
PATTERNS=(
    ("POP",rf"{AGE}(?=[：:，,]?(?:一次|每次|酌减))"),
    ("MODAL",r"(?<=[儿童])(?:的|耐|酌)减(?=[。；，,;])"),
    ("DOSE",r"(?<=服用)减半|(?<=用量)减半"),
    ("FREQ",r"早晚(?=口服|服用|各服)"),
    ("ROUTE",r"涂于患处(?:及|和|与)(?:周围|周边|邻近)皮肤"),
    ("POP",r"(?:乳期妇[女文]|哺乳期妇[女文])(?=[、，,]|应在|慎用)"),
    ("POP",r"(?:痰湿|脾虚|阴虚|体虚|房肿块|月经量)[\u3400-\u9fff]{0,8}者(?=和孕妇|慎用|禁服|禁用)"),
    ("COND",r"(?:感冒发热|感冒|发热|腹泻)(?=不宜服用|禁止服用|慎用)"),
    ("COND",r"使用本品时(?=[，,]若)"),
    ("COND",rf"(?:用药|服药|使用本品){RANGE}(?:天|日|周)(?:后)?(?:症状)?(?:无缓解|未缓解|加重)(?=[，,。应])"),
    ("DOSE",rf"(?:基础期|改善期|巩固期|增强期)(?P<value>{NUMBER}(?:瓶|盒|袋))(?=\s*[（(])"),
    ("DURATION",rf"(?:基础期|改善期|巩固期|增强期){NUMBER}(?:瓶|盒|袋)\s*[（(](?P<value>{RANGE}(?:天|日|周))[）)]"),
)
RULES=[(label,re.compile(p)) for label,p in PATTERNS]
GROUP=re.compile(r"(?:有[\u3400-\u9fff]{2,8}病史者|小儿|儿童|孕妇|哺乳期妇女|年老体[弱虚]者)")


def noise_entities(text,entities):
    result=[]
    for e in entities:
        a,b=e["start"],e["end"];value=e["text"].replace("\n","")
        suffix=text[b:b+22].replace("\n","")
        if e["label"]=="COND" and (RETAIL.search(value) or value=="使用前" and PREP.match(suffix)):continue
        if e["label"]=="MODAL" and re.search(r"需耐心|以调免|以避免",value):continue
        if e["label"]=="POP" and value=="儿童" and re.match(r"不.{0,3}(?:触|及)",suffix):continue
        if e["label"]=="FREQ" and re.search(r"小跑|慢跑|快步走|快走",value):continue
        if e["label"]=="DOSE" and re.search(r"[-~～]号$",value):continue
        if e["label"]=="MODAL" and re.match(r"请停止使\n(?!用)",e["text"]):
            end=a+len("请停止使");e=dict(e,text=text[a:end],end=end)
        if e["label"]=="POP" and re.search(r"(?:者|妇女)[、，,及]",e["text"]):
            matches=list(GROUP.finditer(e["text"]))
            rest=GROUP.sub("",e["text"])
            if len(matches)>1 and re.fullmatch(r"[、，,及和与]+",rest):
                result.extend(dict(label="POP",start=a+m.start(),end=a+m.end(),text=m.group()) for m in matches)
                continue
        result.append(e)
    offsets=[i for i,c in enumerate(text) if c!="\n"]
    flat="".join(text[i] for i in offsets)
    for label,pattern in RULES:
        for m in pattern.finditer(flat):
            l,r=m.span("value" if "value" in pattern.groupindex else 0)
            a,b=offsets[l],offsets[r-1]+1
            if b-a>r-l+1:continue
            conflicts=[e for e in result if e["start"]<b and a<e["end"]]
            if any(e["start"]<a or e["end"]>b for e in conflicts):continue
            result=[e for e in result if e not in conflicts]
            result.append(dict(label=label,start=a,end=b,text=text[a:b]))
    return sorted(result,key=lambda e:e["start"])
