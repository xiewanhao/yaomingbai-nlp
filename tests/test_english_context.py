from yaomingbai.english_context import enrich


def test_conditional_then_and_subsequent_stage():
    text = 'If symptoms recur, then take 2 tablets by mouth BID; then take 1 tablet each morning.'
    first, second = enrich(text, [])['regimens']
    assert [x['text'] for x in first['context']] == ['If symptoms recur']
    assert [x['text'] for x in first['members']] == ['2 tablets', 'by mouth', 'BID']
    assert [x['text'] for x in second['members']] == ['1 tablet', 'each morning']
    for clause in [first, second]:
        for span in clause['members'] + clause['context']:
            assert span['text'] == text[span['start']:span['end']]
            assert clause['start'] <= span['start'] < span['end'] <= clause['end']


def test_concentration_does_not_reenter_from_model_and_monitoring_is_separate():
    text = 'Administer 2 mL of the 10 mg/mL solution; monitor daily for 3 days.'
    start = text.index('10 mg')
    learned = [dict(start=start, end=start+5, label='DOSE', text='10 mg')]
    assert [e['text'] for e in enrich(text, learned)['entities']] == ['2 mL']


def test_context_and_ambiguous_alternatives():
    text = 'In adults, do not exceed 2 tablets; give 1 tablet or 3 tablets.'
    first, second = enrich(text, [])['regimens']
    assert {(e['label'], e['text']) for e in first['context']} == {('POP', 'adults'), ('MODAL', 'do not exceed')}
    assert second['status'] == 'needs_review' and second['members'] == []


def test_duration_and_route():
    text = 'Administer 1 drop into the affected eye each morning for up to 5 days.'
    assert [(e['label'], e['text']) for e in enrich(text, [])['entities']] == [
        ('DOSE', '1 drop'), ('ROUTE', 'into the affected eye'), ('FREQ', 'each morning'), ('DURATION', '5 days')]
