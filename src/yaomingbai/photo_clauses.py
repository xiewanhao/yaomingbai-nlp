"""Generate explicit administration contexts from printed Chinese clauses."""
import re
from .photo_ner import NUMBER,RANGE

TRIGGER = re.compile(
    r"(?:如果|若|如(?=未|有|发生|出现|使用|服用|症状)|当(?=患者|出现|症状))"
    r"[^。；;，,：:【】\n]{2,30}?(?=[。；;，,]|请|可[在于]|应[去停]|则|需[要立])"
    r"|(?:(?:铝箔袋|包装|药袋|药瓶|产品|本品|单支|单瓶)(?:启封|开启|开封|破损)(?:后|时))"
    r"|(?:(?:第一|首)次(?:使用|服用)(?:本品|该药)?前)"
    r"|(?:治疗[^。；;，,：:【】\n]{1,20}(?:、[^。；;，,：:【】\n]{1,12})?时)"
    r"|(?:皮肤(?:破损|破溃|有破损)处)(?=禁用|慎用)"
    r"|(?:无(?:过敏|不良)反应)(?=[，,](?:可|才))"
    r"|治疗[^。；;，,：:【】]{2,18}疾病(?=应持续|时)"
)
RESTRICTION = re.compile(
    r"(?:请|应|须)(?:立即|及时)?(?:咨询(?:医师|药师|医生)(?:或药师)?|去医院就诊|停止(?:用药|服用|使用)|停药)"
    r"|(?:请勿|切勿|避免)(?:接触|接近)(?:眼睛|眼部|口腔)(?:和其他粘膜|、口腔等黏膜处)?"
    r"|(?:不应|不得|切勿)(?:长期|大面积|过量)(?:或(?:长期|大面积|过量))*(?:服用|使用)(?:此类药物|本品)?"
    rf"|(?:应|请)在{RANGE}(?:个)?(?:小时|天|月)内(?:使用完|用完|使用)"
    r"|应持续至[^。；;，,\n]{2,16}(?:消退|好转|消失)"
    r"|须足量足疗程用药|切忌入口"
)
METHOD = re.compile(
    r"(?:温黄酒或温开水|温开水|温水|黄酒)送服|局部外用|外用贴脐|(?:涂抹|涂擦|涂搽|浸泡|涂|贴于)(?:患处|局部|脐部)"
)
FREQ=re.compile(rf"(?:第{NUMBER}(?:天|周)|连续)(?:使用|用药|服用){RANGE}次"
                rf"|{RANGE}天后再(?:用药|浸泡|服用){NUMBER}次"
                rf"|(?:用药|服药){NUMBER}次(?=，观察)|(?:每日|每天)(?={NUMBER}贴)")
POP=re.compile(r"(?:妇女经期|孕期|妊娠)(?=[及和、，]|禁用)|老年(?=[、，](?:哺乳|孕妇))"
               r"|(?:有|患有)[^；;。,\n【】]{2,42}?(?:者|患者)(?=慎用|应在医师指导下)"
               r"|(?:易感|易患)[\u3400-\u9fff]{1,8}者")
QUANTITY=re.compile(rf"(?:每日|每天)(?P<value>{NUMBER}贴)")
EQUIVALENT=re.compile(rf"(?:勺|袋|片|丸|粒|匙|滴|包)[（(](?P<value>{RANGE}\s*(?:毫升|毫克|克|片|袋))[）)]")


def clause_entities(text,entities):
    result=[e for e in entities if not (
        (e["label"]=="FREQ" and re.fullmatch(rf"(?:每日|每天){NUMBER}贴|每测{NUMBER}次",e["text"])) or
        (e["label"]=="DOSE" and re.fullmatch(r"\d+(?:A|起)",e["text"])) or
        (e["label"]=="ROUTE" and re.search(r"(?:禁止|勿)\s*$",text[max(0,e["start"]-4):e["start"]]))
    )]
    indices=[i for i,ch in enumerate(text) if ch!="\n"]
    compact="".join(text[i] for i in indices)
    for label,pattern in (("COND",TRIGGER),("MODAL",RESTRICTION),("ROUTE",METHOD),
                          ("FREQ",FREQ),("POP",POP),("DOSE",QUANTITY),("DOSE",EQUIVALENT),
                          ("DOSE",re.compile(r"(?<=取)(?:适量|少量)"))):
        for match in pattern.finditer(compact):
            left,right=match.span("value" if "value" in pattern.groupindex else 0)
            a,b=indices[left],indices[right-1]+1
            if b-a-(right-left)>1:continue
            value=text[a:b]
            if re.search(r"客户|生产企业|详情|咨询电话",value):continue
            overlaps=[e for e in result if e["start"]<b and a<e["end"]]
            if any(e["start"]<a or e["end"]>b or (e["label"]!=label and label!="MODAL") for e in overlaps):
                continue
            result=[e for e in result if e not in overlaps]
            result.append(dict(label=label,text=value,start=a,end=b))
    return sorted(result,key=lambda e:e["start"])
