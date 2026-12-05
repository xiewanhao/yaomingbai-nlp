"""Conservative span refinement for Chinese OCR. Never restore missing numbers."""
import re
from .photo_examples import apply_examples

NUMBER = r"(?:\d+(?:[/／.．]\d+)?|[一二两三四五六七八九十半]+)"
RANGE = rf"{NUMBER}(?:[ \t]*[-－～~—至到][ \t]*{NUMBER})?"
TIME = r"(?:早晨|清晨|早上|晚上|睡前|晨起|临睡前)"
FREQUENCY = re.compile(
    rf"(?:(?:每隔|间隔|隔){RANGE}(?:个)?小时(?:可)?(?:重复用药|重复使用|重复服用|再服|再用|服用)|{RANGE}小时重复(?:用药|使用|服用)){NUMBER}次"
    rf"|(?:{NUMBER}小时(?:内)?|每天|一日|每日|一昼夜内)(?:用药|服药|使用)?(?:不得超过|最多(?:使用)?|至多|不超过){NUMBER}次"
    rf"|(?:每日|每天|一日)?(?:早[、和与]?晚|{TIME}[、和与]{TIME})各{NUMBER}次"
    rf"|(?:饭|餐)[前后]{RANGE}(?:分钟|小时)(?=服|用|口服)"
    rf"|(?:一日|一天|每日|每天|每晚|每晨){RANGE}次"
)
EXTRA = (
    ("FREQ", FREQUENCY),
    ("ROUTE", re.compile(r"(?:温开水|开水|温水)冲服|(?:鼻腔喷入|喷鼻|咀嚼)(?=[，,。；;、\s]|后服|服用|$)")),
    ("ROUTE", re.compile(r"(?:滴入|滴于|涂入|涂于|点入)(?:患眼|眼内|眼[睑脸]内|结膜囊内)|(?:涂抹|涂擦|涂于)患处|(?:点眼|滴眼|滴鼻|滴耳|外用)(?=[。；，,：:])")),
    ("DOSE", re.compile(rf"(?:每次|一次|每日|每天|一日)(?:每侧|一侧|每孔)?(?P<value>{RANGE}(?:毫升|汤匙|茶匙|毫克|微克|[克喷揿滴片袋粒包丸支匙]))")),
    ("FREQ", re.compile(rf"(?:每日|一日|每天)(?={RANGE}(?:毫升|汤匙|茶匙|[喷揿滴片袋粒包丸支匙]))")),
    ("MODAL", re.compile(r"(?<=小儿)酌减|(?<=儿童)酌减")),
    ("MODAL", re.compile(r"(?:应|须|必须)?在(?:医师|药师|医生)指导下(?:服用|使用)|(?:须|必须)在成人的?监护下|不宜(?:合用|同用)")),
    ("POP", re.compile(r"(?:婴幼儿|幼儿|中老年人?)(?!园)|(?:\d+岁(?:以上|以下))(?=[及或和](?:成人|儿童|老年))")),
    ("POP", re.compile(r"对[^，。；;【】\n]{1,36}?过敏的[^，。；;【】\n]{0,12}?(?:患者|病人)(?=禁用|慎用)")),
    ("COND", re.compile(r"(?:本品与|与本品)[^，。；;【】\n]{2,60}?(?:合用|同用)时")),
    ("COND", re.compile(r"(?:(?:本品|药品|药物)?性状(?:发生)?(?:改变|变化|异常)时|必要时|有需要时|包装破损后|(?:病情|症状)加重，且持续时间超过\d+小时)")),
    ("DOSE", re.compile(r"(?<=[取用])适量")),
    ("DOSE", re.compile(rf"(?<![\d/])\d+[/／]\d+(?:袋|片|包|粒)(?=[，。；,])")),
    ("FREQ", re.compile(r"(?:睡前|饭后|饭前|餐后|餐前)(?=服用|使用|口服|用药)")),
    ("POP", re.compile(r"运动员(?=慎用|禁用|禁服)|(?:大便|脾胃)[^，。；;【】\n]{1,7}者(?=应予慎用|慎用)")),
    ("POP", re.compile(rf"(?:{NUMBER}岁至{NUMBER}岁|{RANGE}岁(?:以内|以上|以下)?|周岁以[上下])(?=(?:儿童|小儿)?(?:一次|每次|用量|剂量))")),
    ("MODAL", re.compile(r"(?:请勿吞[咽哈](?:本品)?|勿口服|(?:应|立即|应立即)停止(?:使用|服用|用药)|忌食[^。；;\n【】]{1,22}?(?:食物|食品))")),
    ("MODAL", re.compile(r"遵医[嘱瞩]|尚不明确|尚未明确|尚不清楚")),
    ("DURATION", re.compile(rf"(?P<value>{RANGE}(?:周|天|个月|月|日))(?:为|算作|作)?(?:一|1)(?:个)?疗程")),
    ("COND", re.compile(r"(?:单支|单瓶|每支|药瓶)?(?:开启|开封)后(?=限|应|须|仅)|每次性交时")),
    ("MODAL", re.compile(r"(?:限|仅限)一次性使用|仅用于体外检测|必须使用全新的(?:避孕套|针头)|(?:必须)?在成人(?:的)?监护下(?=使用)")),
    ("POP", re.compile(r"(?:闭角型|开角型|急性|慢性)青光眼患者")),
    ("MODAL", re.compile(r"遵医嘱|(?:应|必须|须)?在(?:医师|医生|药师)指[导静]下(?:服用|饮用|使用)|(?<=用量)请咨询(?:医师或药师|医生或药师)")),
    ("DOSE", re.compile(rf"(?:^|[。；，,：:】\n])次(?P<value>{RANGE}(?:毫升|克|[喷滴片袋粒包丸]))(?=[，,。;；])")),
    ("POP", re.compile(r"(?:【禁忌】|\n【禁忌症】)(?:\d+[.、])?(?P<value>[^。；;：:\n【】]{2,48}?(?:疾病患者|过敏者))(?=禁用|禁服)")),
)
# Contraindication lists often start with a numbered item and end with an action.
# Keep the coordinated group together, including disease names separated by 、.
PATIENT_LIST = re.compile(
    r"(?:^|\n|[。；;】]|[0-9]{1,2}[.、：:])"
    r"(?P<value>[\u3400-\u9fff、，]{2,62}?(?:综合征|证|病|炎|疡|核|虚寒|不全|障碍|损害|过敏)"
    r"[\u3400-\u9fff、，]{0,38}?(?:患者|病人|患儿|息者|泻者|弱者))"
    r"(?=(?:应在|须在|慎用|禁用|禁服|忌服))"
)


def refine_photo(text, entities, examples_path=None):
    # Only match printed characters. Rejoin line wraps for grammar matching and
    # map every match back to the original inclusive/exclusive character range.
    offsets = [i for i,char in enumerate(text) if char != "\n"]
    continuous = "".join(text[i] for i in offsets)
    result = []
    if examples_path:
        entities = apply_examples(text,entities,examples_path)
    for entity in entities:
        start,end = entity["start"],entity["end"]
        suffix = text[end:end+16].replace("\n","")
        if entity["label"]=="ROUTE" and re.fullmatch(r"口服|滴眼|外用|吸入",entity["text"]) and re.match(r"液|制剂|溶液|混悬液|气雾剂|固体药用",suffix):
            continue
        if entity["label"]=="POP" and re.fullmatch(r"\d*小儿",entity["text"]) and re.match(r"[\u3400-\u9fff]{1,8}(?:片|颗粒|口服液|散|糖浆|胶囊)",text[end:end+14]):
            continue
        if entity["label"]=="FREQ" and re.search(r"岁(?:以上|以下|以内)?(?:一次|每次)",entity["text"]):
            continue
        if entity["label"]=="ROUTE" and re.fullmatch(r"用(?:温开水|开水|温水)冲服",entity["text"]):
            entity=dict(entity,start=start+1,text=text[start+1:end])
        if entity["label"]=="MODAL":
            if entity["text"] in ("停药","停用") and suffix.startswith("后"):
                continue
            if entity["text"].startswith("遵医嘱") and "购买" in text[start:end+15]:
                end=start+3
                entity=dict(entity,end=end,text=text[start:end])
            elif "指导下" in entity["text"] and "购买" in text[start:end+8]:
                continue
        if entity["label"]=="COND" and (re.search(r"联系.{0,3}企业|生产企业联系",entity["text"]) or
                                         re.match(r"(?:可能)?会发生.{1,20}相互作用",entity["text"])):
            continue
        if entity["label"] == "POP" and entity["text"] == "儿童" and re.match(r"(?:容易|不易|不能|可)?(?:接触|触及|触摸)",suffix):
            continue
        if entity["label"] == "MODAL" and re.match(r"\s*\d+(?:[.．]\d+)?\s*(?:℃|°C|摄氏度)",suffix):
            continue
        if entity["label"] == "DOSE" and re.fullmatch(r"[\d.．\-~～]+\s*(?:[境镜竟请]|毫分)",entity["text"]):
            continue
        if entity["label"]=="DOSE" and re.search(r"(?:瓶装，?每支|(?:每盒|每瓶|每袋|每支)装|净含量[:：]?)\s*$",text[max(0,start-22):start]):
            continue
        result.append(entity)
    for label, pattern in (*EXTRA,("POP",PATIENT_LIST)):
        # Keep clause anchors including line breaks when selecting a patient list.
        original = pattern is PATIENT_LIST
        for match in pattern.finditer(text if original else continuous):
            a,b = match.span("value" if "value" in pattern.groupindex else 0)
            start,end = (a,b) if original else (offsets[a],offsets[b-1]+1)
            if end-start-(b-a)>1:
                continue
            overlaps = [e for e in result if e["start"] < end and start < e["end"]]
            if original and any(e["label"] != "POP" for e in overlaps):
                continue
            if original and re.search(r"孕妇|以及|或(?:仅|有)|老年患者[、，]",text[start:end]):
                continue
            # Preserve a longer neural span or one crossing the grammar boundary.
            if any(e["start"] < start or end < e["end"] for e in overlaps):
                continue
            result = [e for e in result if e not in overlaps]
            result.append(dict(start=start,end=end,label=label,text=text[start:end]))
    return sorted(result, key=lambda e:e["start"])
