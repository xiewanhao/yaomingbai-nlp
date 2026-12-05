"""Auditable, precision-first weak labels for Chinese drug instructions.

These heuristic spans are *silver* supervision, not human annotations. Offsets
index the original string and are end-exclusive. DOSE and DURATION cover the
numeric value with its unit; FREQ includes the time/count expression; POP,
COND, ROUTE and MODAL cover the corresponding surface expression. Missing
labels are expected, especially for tables, implicit conditions and long
coordinated patient groups. No text is normalized or rewritten here.
"""
from __future__ import annotations

import re

LABELS = ("DOSE", "FREQ", "ROUTE", "DURATION", "POP", "COND", "MODAL")
_N = r"(?:\d+(?:\.\d+)?|[一二三四五六七八九十百两半]+)"
_R = rf"{_N}(?:\s*[～~—–－\-至到]\s*{_N})?"
_PUNCT = "。；;，,\n！？!?"
_DOSE = re.compile(rf"(?<![\d.]){_R}\s*(?:万单位|国际单位|微克|毫克|毫升|克|片|粒|袋|丸|滴|支|揿|喷|包|IU|μg|µg|ug|mg|mL|ml|g|L)(?![A-Za-z])(?:\s*[/／]\s*(?:kg|公斤|千克)(?:体重)?)?", re.I)
_DURATION_VALUE = rf"{_R}\s*(?:小时|个月|天|日|周|星期|月)(?:或{_N}\s*(?:小时|个月|天|日|周|星期|月))?"
_FREQ = re.compile(
    rf"(?:一日|每日|每天|日服|一昼夜|每晚|每晨|每早|每周|每月)\s*{_R}\s*次"
    rf"|每(?:隔)?\s*{_R}\s*(?:小时|天|日|周)(?:(?:服用|用药|给药|使用|口服)\s*)?{_N}?\s*次"
    rf"|分\s*{_R}\s*次(?=\s*(?:服用|口服|给药|使用|用药))"
)
_ROUTE = re.compile("静脉滴注|静脉注射|肌肉注射|肌内注射|皮下注射|皮内注射|舌下含服|直肠给药|阴道给药|鼻腔给药|雾化吸入|口服|外用|静滴|静注|肌注|含服|滴眼|滴耳|滴鼻|吸入|舌下")
_MODAL = re.compile(
    r"(?:尚未|尚不|仍不|尚)\s*(?:明确|清楚|确定)|尚缺乏(?:详细的)?(?:研究资料|资料)"
    r"|(?:应当|应|必须|需)(?:立即)?(?:停药|停用)|(?:立即)?(?:停药|停用)"
    r"|禁止使用|禁止服用|禁止用于|禁止|禁用|禁服|忌用|忌服|慎用|慎服"
    r"|不推荐(?:使用|用于|服用)?|不建议(?:使用|用于|服用)?|不得超过|不应超过|不得|不应|不宜|不能使用|不可使用"
    r"|勿超过|不超过|必须在医师指导下|应在医师指导下|遵医嘱"
)
_POP_PATTERNS = (
    # Keep allergy targets and organ dysfunction together with the patient.
    ("pop.allergy", r"对[^。；;，,\n：:]{1,55}?过敏(?:的患者|的病人|者)"),
    ("pop.organ", r"(?:严重|重度|中度|轻度|伴有)?(?:肝肾|肝、肾|心肝肾|肝|肾|心)功能(?:不全|障碍|损害|减退)(?:的)?(?:患者|病人|者)"),
    ("pop.disease", r"(?:严重|活动性|伴有)?(?:糖尿病|高血压|胃溃疡|消化性溃疡|心力衰竭|心衰|血友病|哮喘|青光眼|前列腺肥大|癫痫)(?:的)?(?:患者|病人|患儿|者)"),
    ("pop.allergic_constitution", r"过敏体质(?:的)?(?:患者|病人|者)"),
    ("pop.age", rf"{_R}\s*(?:岁|个月)(?:以下|以上|以内|及以下|及以上)?(?:的)?(?:儿童|小儿|婴儿|婴幼儿|患者|病人|老年人|老年患者)"),
    ("pop.pregnancy", r"(?:妊娠期|哺乳期|怀孕期间|妊娠期间)(?:的)?(?:妇女|女性|患者)?|孕妇|孕产妇|育龄妇女"),
    ("pop.basic", r"老年患者|老年人|年老体弱者|新生儿|婴幼儿|婴儿|儿童|小儿|青少年|成人|成年人"),
)


def _clause(text: str, start: int, end: int) -> tuple[str, str]:
    left = start
    while left and text[left - 1] not in _PUNCT:
        left -= 1
    right = end
    while right < len(text) and text[right] not in _PUNCT:
        right += 1
    return text[left:start], text[end:right]


def annotate(text: str, field: str = "dosage") -> list[dict]:
    """Return sorted nonoverlapping rule spans on an unchanged source string.

    ``field`` is the source section name. Explicit dose anchors work in all
    fields; bare route+amount shorthand is enabled only for ``dosage``.
    All outputs include ``rule_id`` and a heuristic ``confidence`` (not a
    calibrated probability). POP wins over a nested conditional phrase.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(field, str):
        raise TypeError("field must be a string")
    candidates: list[tuple[int, dict]] = []

    def add(start, end, label, rule_id, confidence, priority):
        if start < end:
            candidates.append((priority, {"start": start, "end": end, "label": label,
                                          "text": text[start:end], "rule_id": rule_id,
                                          "confidence": confidence}))

    for rule_id, pattern in _POP_PATTERNS:
        for m in re.finditer(pattern, text):
            _, after = _clause(text, m.start(), m.end())
            if m.group() in ("成人", "成年人") and re.match(r"(?:的)?(?:监护|陪同)", after):
                continue
            if m.group() in ("儿童", "小儿") and re.match(r"(?:不能接触|接触不到|拿不到|接触的地方)", after):
                continue
            add(m.start(), m.end(), "POP", rule_id, .96, 100)

    for m in _MODAL.finditer(text):
        add(m.start(), m.end(), "MODAL", "modal.explicit", .98, 95)

    for m in re.finditer(
        r"如果|若(?!干)|(?<![应适相恰妥正得不])当(?=发生|出现|患者|病人|儿童|成人|症状|本品|药物|血|肝|肾|服用|用药|体温|剂量|每日|一天|一日)"
        r"|如(?=发生|出现|正在|有|需|与|服药|用药)", text
    ):
        start = m.start()
        end = start + len(m.group())
        while end < len(text) and text[end] not in _PUNCT + "（(" and end - start < 85:
            end += 1
        body = text[m.end():end]
        action = re.search(
            r"则|应当|应立即|应(?=及时|考虑|停|使|服|给|采|予|就|咨询|到|去|减|增|避免|慎|禁|在|密切|监测|检查|告知|注意)"
            r"|必须|需要|请|建议|须|可能(?:会)?|宜", body
        )
        if action:
            end = m.end() + action.start()
        # An explicit conditional marker must have a substantive trigger.
        while end > m.end() and text[end - 1].isspace():
            end -= 1
        if end - m.end() >= 2:
            add(start, end, "COND", "cond.explicit_trigger", .90, 90)

    duration_prefix = re.compile(
        rf"(?:疗程(?:为|是|：|:)?|连续(?:用药|使用|服用|治疗|给药)?|用药|服药|服用|治疗|使用本品|给药)"
        rf"(?:至少|不得超过|不能超过|不超过|最长|可持续|持续|约|共|为|应|\s)*"
        rf"(?P<value>{_DURATION_VALUE})"
    )
    for m in duration_prefix.finditer(text):
        before, after = _clause(text, m.start(), m.end())
        if re.search(r"有效期|贮藏|储存|停药后|停用后", before):
            continue
        if re.match(r"(?:后)?(?:症状)?(?:无|未|仍|不)(?:改善|缓解|减轻|消失)", after.strip()):
            continue
        if "滴注时间" in before or "注射时间" in before:
            continue
        add(m.start("value"), m.end("value"), "DURATION", "duration.treatment_anchor", .95, 85)
    for m in re.finditer(rf"(?P<value>{_DURATION_VALUE})(?:为|作为|是)(?:一|1|一个)?(?:个)?疗程", text):
        add(m.start("value"), m.end("value"), "DURATION", "duration.course_suffix", .97, 85)

    for m in _FREQ.finditer(text):
        before, after = _clause(text, m.start(), m.end())
        if re.search(r"检查|检测|监测|复查|测定|随访|停药|停用|换药|更换|清洗|消毒", before + after):
            continue
        add(m.start(), m.end(), "FREQ", "freq.administration", .96, 80)

    dose_anchor = re.compile(
        r"(?:每次|一次|单次|首次|首剂|初量|初始剂量|负荷剂量|维持剂量|起始剂量|日剂量|一日总量|每日总量|剂量|用量)"
        r"(?:可取|推荐为|通常为|不宜超过|不得超过|不超过|最大为|可增至|每日|每小时|每天|每晚|为|是|：|:|约|可|取|用|\s){0,15}$"
    )
    for m in _DOSE.finditer(text):
        before, after = _clause(text, m.start(), m.end())
        if re.match(r"\s*[/／]\s*(?:m[lL]|升|毫升|克|g|kg|公斤|分|分钟)", after):
            continue
        if re.search(r"每(?:片|粒|支|袋|丸|毫升|ml|mL)含|含量|规格|浓度|配制|配置|溶于|溶解|稀释|加入|加至|加到", before, re.I):
            continue
        if re.match(r"[^。；;，,]{0,10}(?:生理盐水|葡萄糖|注射用水|稀释|溶解|配制|配置|浓度)", after):
            continue
        anchored = bool(dose_anchor.search(before))
        route_shorthand = field == "dosage" and bool(re.search(r"(?:口服|含服|滴眼|滴耳|滴鼻|肌注|静注)\s*$", before))
        if anchored or route_shorthand:
            add(m.start(), m.end(), "DOSE", "dose.explicit_amount_anchor" if anchored else "dose.route_shorthand", .96 if anchored else .92, 75)

    for m in _ROUTE.finditer(text):
        before, after = _clause(text, m.start(), m.end())
        # Drug names/forms and adverse-event descriptions are not instructions.
        if re.match(r"(?:液|制剂|片|胶囊|混悬液|溶液|散|剂|法)", after):
            continue
        if field != "dosage" and not re.search(r"(?:应|宜|须|需|可|不得|禁止|不宜|不应)\s*$", before):
            continue
        add(m.start(), m.end(), "ROUTE", "route.explicit", .95, 70)

    # Longest complete patient group wins over its shorter nested aliases;
    # restrictions are kept independent from the object they qualify.
    selected: list[dict] = []
    for _, item in sorted(candidates, key=lambda x: (-x[0], -(x[1]["end"] - x[1]["start"]), x[1]["start"], x[1]["rule_id"])):
        if not any(item["start"] < old["end"] and old["start"] < item["end"] for old in selected):
            selected.append(item)
    return sorted(selected, key=lambda x: (x["start"], x["end"]))
