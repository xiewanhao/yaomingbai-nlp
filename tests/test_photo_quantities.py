from yaomingbai.photo_quantities import dose_tables, order_table_notes, refine_quantities


def test_vertical_barcode_stays_out_of_wrapped_amount():
    from yaomingbai.photo_quantities import reading_columns
    blocks = [
        dict(text='儿童每日',box=[.10,.30,.40,.35]),
        dict(text='123456789',box=[.7,.30,.73,.62]),
        dict(text='0.25片',box=[.10,.36,.40,.40]),
    ]
    assert reading_columns(blocks)==[blocks[0],blocks[2],blocks[1]]


def test_weight_units_and_timed_doses_keep_their_source_spans():
    from yaomingbai.photo_phases import phase_entities
    text='最初4天，一日剂量按体重8mg/kg。此后每\n12小时0.4g（2袋）。'
    found=phase_entities(text,[])
    assert [(e['label'],e['text']) for e in found]==[
        ('DURATION','4天'),('DOSE','8mg/kg'),('FREQ','每\n12小时'),('DOSE','0.4g'),('DOSE','2袋')]
    assert all(text[e['start']:e['end']]==e['text'] for e in found)


def test_standalone_strength_heading_does_not_remove_following_dose():
    from yaomingbai.photo_phases import phase_entities
    text='【规格】\n0.4克\n【用法用量】\n一次2片。'
    raw=[dict(start=text.index(v),end=text.index(v)+len(v),label='DOSE',text=v) for v in ('0.4克','2片')]
    assert phase_entities(text,raw)==raw[1:]


def test_caps_and_equivalents_keep_per_weight_denominators():
    from yaomingbai.photo_units import unit_entities
    text='最大日剂量不超过0.2g/kg/天（2mmol/kg/天）。规格18mmol/瓶。'
    found=unit_entities(text,[])
    assert [(e['text'],e['label']) for e in found]==[('0.2g/kg/天','DOSE'),('2mmol/kg/天','DOSE')]
    assert all(text[e['start']:e['end']]==e['text'] for e in found)


def test_millilitre_ocr_repair_requires_a_printed_dose_cue():
    from yaomingbai.photo_units import read_volume_unit
    assert read_volume_unit('每次2m1～4m1。')=='每次2ml～4ml。'
    assert read_volume_unit('批号B2m1')=='批号B2m1'


def test_numeric_observation_is_separate_from_prescribed_amount():
    from yaomingbai.photo_units import exclude_study_observations
    text='口服一次2片。在每天15毫克的推荐剂量下，本品未见明显的镇静作用。'
    raw=[dict(start=text.index(v),end=text.index(v)+len(v),text=v,label='DOSE') for v in ('2片','15毫克')]
    assert exclude_study_observations(text,raw)==raw[:1]


def test_table_doses_require_aligned_headers_and_printed_units():
    def block(word, x, y):
        return dict(text=word, box=[x,y,x+.08,y+.03])
    blocks = [block('体重',.1,.1),block('一次用量',.3,.1),block('次数',.5,.1),
              block('（毫升）',.3,.14),block('12',.1,.19),block('3',.3,.19),
              block('每隔6小时',.5,.19),block('18',.1,.24),block('6',.3,.24),
              block('服用1次',.5,.24)]
    cells, unit, _, _ = next(dose_tables(blocks))
    assert [b['text'] for b in cells] == ['3','6'] and unit == '毫升'
    assert [b['text'] for b in order_table_notes(blocks)[-2:]] == ['每隔6小时','服用1次']
    assert list(dose_tables([b for b in blocks if b['text']!='（毫升）'])) == []


def test_strength_and_daily_total_in_adjacent_sections():
    text = '【规\n格】每支8克。【用法用量】一日2克，分2次。'
    raw = [dict(text=v, label=k, start=text.index(v), end=text.index(v)+len(v))
           for v,k in [('8克','DOSE'),('一日','FREQ'),('2克','DOSE'),('分2次','FREQ')]]
    assert refine_quantities(text,[],raw) == raw[2:]


def test_column_cells_with_units_override_cross_column_numeric_span():
    words = ['年龄(岁)', '一次用量（毫升）', '1-2', '3 毫升', '3-4', '6毫升']
    positions = [(.1,.1),(.4,.1),(.1,.15),(.4,.15),(.1,.20),(.4,.20)]
    text = '\n'.join(words)
    lines = []
    start = 0
    for word,(x,y) in zip(words,positions):
        lines.append(dict(start=start,end=start+len(word),box=[x,y,x+.15,y+.03]))
        start += len(word)+1
    a,b = lines[2]['start'],lines[3]['end']
    raw = [dict(label='DOSE',text=text[a:b],start=a,end=b)]
    found = refine_quantities(text,lines,raw)
    assert [e['text'] for e in found] == ['3 毫升','6毫升']
    assert all('table_unit' not in e for e in found)


def test_patch_wear_time_is_duration_with_offsets_on_the_number():
    text = '外用，每贴敷8小时。'
    raw = [dict(label='FREQ', text=text[3:-1], start=3, end=len(text)-1)]
    assert refine_quantities(text, [], raw) == [
        dict(label='DURATION', text='8小时', start=6, end=9)
    ]


def test_distinguishes_explicit_course_cap_from_review_deadline():
    text = '连续使用不超过5天。3天后症状未缓解应复诊。'
    start = text.index('3天')
    raw = [dict(label='DURATION', text='3天', start=start, end=start+2)]
    assert [e['text'] for e in refine_quantities(text, [], raw)] == ['5天']


def test_daily_total_keeps_amount_separate_from_frequency():
    from yaomingbai.photo_quantities import daily_amounts
    text = '儿童每日总量为2.5毫升，分2次。'
    assert daily_amounts(text, []) == [
        dict(label='DOSE', text='2.5毫升', start=7, end=12)
    ]


def test_dose_equivalents_require_administration_context():
    text = '每片含钙（以钙计：300毫克）。一次2片（以钙计：600毫克）。'
    assert [(e['label'],e['text']) for e in refine_quantities(text,[],[])] == [('DOSE','600毫克')]


def test_explicit_fraction_and_cap():
    text = '预防剂量为治疗量的1/5。连续使用一般不超过2周。'
    assert [(e['label'],e['text']) for e in refine_quantities(text,[],[])] == [
        ('DOSE','1/5'),('DURATION','2周')
    ]
