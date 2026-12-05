from yaomingbai.photo_ner import refine_photo
from yaomingbai.photo_layout import join_positions,layout_entities
from yaomingbai.photo_regimen import regimen_entities


def span(text, word, label):
    start = text.index(word)
    return dict(text=word, start=start, end=start+len(word), label=label)


def test_wrapped_repeat_and_cap_keep_original_offsets():
    text = "每隔6小时重复使用1\n次，24小时内不超过三次。"
    assert refine_photo(text,[span(text,"不超过","MODAL")]) == [
        span(text,"每隔6小时重复使用1\n次","FREQ"),span(text,"24小时内不超过三次","FREQ")]


def test_ocr_noise_and_storage_do_not_turn_into_doses_or_restrictions():
    text = "包装规格：每盒12片。贮藏：不超过25℃。请放在儿童不能接触的地方。用量1.5境。"
    raw = [span(text,"不超过","MODAL"),span(text,"儿童","POP"),span(text,"1.5境","DOSE")]
    assert refine_photo(text,raw) == []


def test_retail_guidance_and_clinical_guidance_are_distinct():
    text = "遵医嘱药师指导下购买和使用。应在医师指导下服用。"
    assert refine_photo(text,[span(text,"遵医嘱药师指导下","MODAL")]) == [
        span(text,"遵医嘱","MODAL"),span(text,"应在医师指导下服用","MODAL")]


def test_layout_keeps_original_positions_and_separates_columns():
    text="一次1.5毫\n升，一日2次。"
    lines=[dict(start=0,end=6,box=[0,.1,.8,.15]),dict(start=7,end=len(text),box=[0,.16,.8,.21])]
    assert join_positions(text,lines)=={6}
    class Predictor:
        def predict(self,value):
            return {"entities":[span(value,"1.5毫升","DOSE")]}
    assert layout_entities(text,lines,Predictor(),[])==[span(text,"1.5毫\n升","DOSE")]
    lines[1]["box"]=[.85,.16,1,.21]
    assert join_positions(text,lines)==set()


def test_course_and_dosage_roles_survive_wraps_and_negation():
    text="外用，不能口服。再服一\n片。建议2～3个疗程。"
    found=regimen_entities(text,[span(text,"口服","ROUTE")])
    assert found==[span(text,"不能口服","MODAL"),span(text,"一\n片","DOSE"),
                   span(text,"2～3个疗程","DURATION")]


def test_symptom_frequency_is_not_administration_frequency():
    text="大便一日2次者，从少量开始。每次毫升，一日1次。"
    found=regimen_entities(text,[span(text,"一日2次","FREQ"),span(text,"毫升","DOSE"),span(text,"一日1次","FREQ")])
    assert found==[span(text,"大便一日2次者","POP"),span(text,"一日1次","FREQ")]
