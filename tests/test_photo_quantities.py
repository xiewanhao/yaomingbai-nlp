from yaomingbai.photo_quantities import dose_tables, order_table_notes, refine_quantities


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
