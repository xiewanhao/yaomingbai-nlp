"""Field-sensitive Chinese leaflet rules, applied after the photo sequence models."""
import re
from .photo_ner import NUMBER,RANGE
from .photo_regimen import UNIT

FRACTION=rf"(?:{NUMBER}分之{NUMBER}|{NUMBER})"
MEASURE=rf"(?:{RANGE}(?:瓶盖|汤匙|量匙|滴管)|{FRACTION}瓶盖丸?(?:至{FRACTION}瓶盖丸?)?)"
CONDITION=r"[\u3400-\u9fff、]{0,18}(?:感冒|叮咬|感染|皮炎|皲裂|湿疹|病|癣)(?:等)?"
METHOD=r"(?:涂于|贴于|滴入|撒于|敷于)(?:头部患处|鼻下|患处|患耳|伤口|创面|眼睑内)"
RULES=(
    ("DOSE", rf"(?:[（(]|约)(?P<value>{MEASURE})(?=[）)])"),
    ("DOSE", rf"(?:含[\u3400-\u9fff]{{2,10}}|不得超过|不超过|约)(?P<value>{RANGE}(?:毫克|毫升|片|袋|粒|丸))(?=[，,；;。)）])"),
    ("DOSE", rf"(?<=约)(?:喷|揿){NUMBER}次"),
    ("DOSE", rf"(?<=患者用){RANGE}%"),
    ("FREQ",rf"(?:至少|间隔)?{RANGE}小时后(?=[、，,]?(?:再|重复))"),
    ("FREQ",rf"(?:出发|出行|起飞|乘车|餐|入睡)前{RANGE}(?:分钟|小时)"),
    ("FREQ",r"(?:1日|每日|每天|一日)(?=(?:用量)?(?:不得|不能|不可)超过)"),
    ("FREQ",r"(?:每天|一日|每日)早晚各服用(?=\d)"),
    ("ROUTE",rf"{METHOD}|(?:温开水|温水|凉开水|开水)(?:或(?:牛奶|果汁|温水))冲服|直接服用"),
    ("DURATION",rf"(?:按摩|至少)(?P<value>{RANGE}(?:分钟|周|个月))"),
    ("MODAL",r"(?:应|请)?采取(?:适当的|有效的)?避孕措施|严格按(?:照)?用法用量(?:使用|服用)|(?:不宜|不可|禁止)(?:长期|大量)(?:大量|长期)?(?:使用|服用)|用完即(?:抛|弃)|请摇匀|向(?:医生|医师|药师)咨询"),
    ("COND",r"(?:在第[二三四五六\d]+次(?:使用|服用)本品之前|(?:第?一次|首次)(?:使用|服用)本品前|(?:使用|服用)(?:本品)?(?:前|时)(?=应|请)|每次(?:涂施药液|用药|滴药|使用)后|如有必要)"),
    ("COND",rf"(?:预防|治疗)[\u3400-\u9fff]{{2,10}}病(?=应在|时每)"),
    ("COND",rf"(?:[。；;】]|^)(?P<value>{CONDITION})(?=[，,]?(?:每日|每天|涂于|贴于|疗程|至少)|的疗程)"),
    ("POP",r"(?:使用部位|用药部位)[\u3400-\u9fff]{2,12}者(?=请勿|不宜使用)|(?:维生素[A-Za-z]过多症|月经量多)者|(?:年老体弱|老年)(?=[、，,])|[哺罐]乳期(?:妇女|患者)|(?:女性|男性)患者(?=用[\d本])"),
    ("POP",r"(?:【禁忌】|[。；;])(?P<value>[\u3400-\u9fff、及和]{2,34}(?:肿瘤|疾病|过敏|功能亢进)(?:患者|病人|者))(?=禁用|慎用)"),
)
RULES=[(label,re.compile(pattern)) for label,pattern in RULES]


def scoped_entities(text,entities):
    result=[]
    for e in entities:
        a,b=e["start"],e["end"];val=e["text"].replace("\n","")
        left=text[max(a-25,0):a].replace("\n","");right=text[b:b+22].replace("\n","")
        if e["label"]=="POP" and val=="儿童" and re.match(r"保险盖|易取处|不易触及",right):continue
        if e["label"]=="DURATION" and re.search(r"充电时间|使用时间[：:]约?|浸泡约?$",left):continue
        if e["label"]=="DOSE" and re.search(r"(?:白糖|红糖|冰糖|糖|核桃仁|枣)约?$",left):continue
        if e["label"]=="COND" and ("洗手或脚" in val or ("\n" in e["text"] and "如果接在" in val)):continue
        if e["label"]=="COND" and val.startswith("如有必要") and val!="如有必要":continue
        if e["label"]=="POP" and re.fullmatch(r"老年、[哺罐]乳期患者",val):continue
        if e["label"]=="ROUTE" and val=="口服" and text[b:b+1] in ("","\n"):
            stem=text[text.rfind("\n",0,a)+1:a]
            if re.fullmatch(r"[\u3400-\u9fff]{2,8}",stem) and stem+"口服液" in text:continue
        result.append(e)
    offsets=[i for i,c in enumerate(text) if c!="\n"]
    flat="".join(text[i] for i in offsets)
    for label,pattern in RULES:
        for m in pattern.finditer(flat):
            l,r=m.span("value" if "value" in pattern.groupindex else 0)
            a,b=offsets[l],offsets[r-1]+1
            if b-a>r-l+1:continue
            group=[e for e in result if e["start"]<b and a<e["end"]]
            if any(e["start"]<a or e["end"]>b for e in group):continue
            if label=="DOSE" and re.search(r"规格|成份|含量",text[max(0,a-24):a]) and not re.search(r"用量|每次|一次",text[max(0,a-40):a]):continue
            result=[e for e in result if e not in group]
            result.append(dict(start=a,end=b,label=label,text=text[a:b]))
    return sorted(result,key=lambda e:e["start"])
