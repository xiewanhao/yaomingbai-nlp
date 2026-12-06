from yaomingbai.reader_points import reader_points


def group(text):
    entries = reader_points(text, [])
    assert all(text[e['start']:e['end']] == e['text'] for e in entries)
    return {k: [e['text'] for e in entries if e['label'] == k]
            for k in ('INDICATION', 'SPECIAL', 'CONTRA', 'RESTRICTION', 'NOTE')}


def test_different_restrictions_and_indications_stay_in_their_clauses():
    text = ('【功能主治】清热。用于某证，症见发热、恶寒。\n【用法用量】口服。'
            '【不良反应】尚不明确。【禁忌】尚不明确。【注意事项】\n'
            '1.高血压、心脏病患者慎用，有肝病、糖尿病、肾病等慢性病严重者应在医师指导下服用。\n'
            '2.对本品过敏者禁用，过敏体质者慎用。\n'
            '3.本品性状发生改变时禁止使用。\n4.请将本品放在儿童不能接触的地方。')
    groups = group(text)
    assert groups['INDICATION'] == ['用于某证，症见发热、恶寒。']
    assert groups['SPECIAL'] == ['高血压、心脏病患者慎用', '有肝病、糖尿病、肾病等慢性病严重者应在医师指导下服用',
                                 '对本品过敏者禁用', '过敏体质者慎用']
    assert groups['CONTRA'] == ['尚不明确']
    assert groups['RESTRICTION'] == ['本品性状发生改变时禁止使用']
    assert groups['NOTE'] == ['请将本品放在儿童不能接触的地方']


def test_preserve_negation_shared_scope_and_missing_symptom_section():
    assert group('【适应症】不适用于发热患者。【规格】每瓶一盒')['INDICATION'] == ['不适用于发热患者。']
    groups = group('【注意事项】儿童、孕妇及\n哺乳期妇女应在医师指导下服用。\n'
                   '运动员慎用\n儿童必须在成人监护下使用。服药3天症状无缓解，应去医院就诊。')
    assert groups['SPECIAL'] == ['儿童、孕妇及\n哺乳期妇女应在医师指导下服用', '运动员慎用', '儿童必须在成人监护下使用']
    assert groups['NOTE'] == ['服药3天症状无缓解，应去医院就诊']
    assert not groups['INDICATION']


def test_independent_plain_headers_and_storage_in_english():
    groups = group('Indications and Usage:\nFor relief of pain.\nWarnings:\n'
                   'Keep out of reach of children.\nPregnant patients should consult a physician.')
    assert groups['INDICATION'] == ['For relief of pain.']
    assert groups['SPECIAL'] == ['Pregnant patients should consult a physician']
    assert groups['NOTE'] == ['Keep out of reach of children']


def test_do_not_borrow_a_restriction_from_another_population():
    groups = group('【注意事项】儿童\n运动员慎用。儿童，孕妇，哺乳期妇女应在医师指导下服用。')
    assert groups['SPECIAL'] == ['运动员慎用', '儿童，孕妇，哺乳期妇女应在医师指导下服用']


def test_official_contra_statement_and_precautions_have_distinct_scopes():
    for status in ('无', '尚不明确', '尚未发现'):
        result = group(f'禁忌：{status}。注意事项：不宜在服药期间同时服用滋补性中药。')
        assert result['CONTRA'] == [status]
        assert result['RESTRICTION'] == ['不宜在服药期间同时服用滋补性中药']
    assert group('【禁忌】严禁与酒精同服。')['CONTRA'] == ['严禁与酒精同服']
    assert group('【注意事项】忌酒。')['CONTRA'] == []


def test_ocr_glued_ordinals_trim_only_the_number_and_preserve_evidence_offsets():
    result = group('【注意事项】1总烟、酒及辛辣食物，\n2不宜同时服用滋补性中药。\n'
                   '6发热体温超过38.5℃的患者，应去医院就诊。\n１０运动员慎用。')
    assert result['NOTE'] == ['总烟、酒及辛辣食物，']
    assert result['RESTRICTION'] == ['不宜同时服用滋补性中药']
    assert result['SPECIAL'] == ['发热体温超过38.5℃的患者，应去医院就诊', '运动员慎用']


def test_printed_number_styles_and_real_leading_quantities():
    result = group('【注意事项】（1）忌酒。②运动员慎用。三、请咨询医师。 4.服药3天应就诊。\n'
                   '2岁以下儿童禁用。1型糖尿病患者慎用。0.5毫克为上限。38.5℃以上就诊。')
    assert result['RESTRICTION'] == ['忌酒']
    assert result['SPECIAL'] == ['运动员慎用', '2岁以下儿童禁用', '1型糖尿病患者慎用']
    assert result['NOTE'] == ['请咨询医师', '服药3天应就诊', '0.5毫克为上限', '38.5℃以上就诊']
