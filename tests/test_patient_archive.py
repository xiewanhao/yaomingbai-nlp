from uuid import uuid4

import pytest

from yaomingbai import patient_store as store
from yaomingbai.medication_plan import dashboard, profile


def medicine(name, ingredient, text):
    return dict(id=str(uuid4()),revision=0,name=name,ingredients=[ingredient],text=text,
                active=True,confirmed=True,times=['08:30'],meal='餐后半小时',dose='按已确认医嘱')


def test_account_ownership_password_and_revocation(tmp_path):
    db=tmp_path/'archive.db'
    store.initialize(db)
    def register(name):
        res=store.authenticate(db,{'name':name,'password':'sample-pass-123'},True,'test')
        return store.owner_for(db,res['token']),res['token']
    a,token=register('patient1');b,_=register('patient2')
    m=medicine('甲药','成分甲','说明书')
    store.save(db,a,m)
    assert store.records(db,b)==[]
    m['revision']=1
    with pytest.raises(store.ApiProblem):
        store.save(db,b,m,delete=True)
    assert store.records(db,a)[0]['name']=='甲药'
    m.update(active=False)
    store.save(db,a,m)
    with pytest.raises(store.ApiProblem):store.save(db,a,m)
    m['revision']=2;store.save(db,a,m,delete=True)
    assert not store.records(db,a)
    with pytest.raises(store.ApiProblem):
        store.authenticate(db,{'name':'patient1','password':'bad-password'},False,'test')
    store.logout(db,token)
    with pytest.raises(store.ApiProblem):store.owner_for(db,token)


def test_schedule_and_interactions_follow_active_state():
    a=medicine('甲片','成分甲','【药物相互作用】不得与成分乙同时服用。')
    b=medicine('乙片','成分乙','【成份】成分乙。')
    p=dashboard([a,b])
    assert any(x['kind']=='stop' for x in p['alerts'])
    assert set(p['held'])=={'甲片','乙片'} and p['schedule']==[]
    b['active']=False
    p=dashboard([a,b])
    assert not p['held'] and len(p['schedule'])==1
    assert dashboard([a])['alerts']==[]


def test_overlap_diet_severity_and_meal_template():
    a=medicine('甲药','扑热息痛','【注意事项】禁止饮酒。避免浓茶。饮食宜清淡。避免驾驶。')
    b=medicine('乙药','对乙酰氨基酚','【注意事项】建议饮用浓茶。')
    d=dashboard([a,b])
    assert any('成分重复' in x['title'] for x in d['alerts'])
    assert not any(x['kind']=='stop' for x in d['alerts'])
    assert d['advice']['ban'][0]['examples']==['啤酒、白酒']
    assert any('浓茶' in r['quote'] for r in d['advice']['verify'])
    assert not any('浓茶' in r['quote'] for r in d['advice']['recommend'])
    assert d['advice']['life'][0]['drug']=='甲药'
    q=profile('【成份】每片含成分甲0.5克，辅料为淀粉。【用法用量】每日三次，饭后半小时服用。')
    assert q['ingredients']==['成分甲']
    assert q['template']=={'indices':[0,1,2],'direction':1,'minutes':30}
    assert profile('【用法用量】必要时每日三次，饭后半小时服用。')['template'] is None


@pytest.mark.parametrize('name,password',[('lettersonly','example123'),('123456','example123'),
    ('中文123','example123'),('abc123','passwordonly'),('abc123','12345678')])
def test_new_accounts_require_letters_and_digits(tmp_path,name,password):
    db=tmp_path/'archive.db'
    store.initialize(db)
    with pytest.raises(store.ApiProblem,match='英文字母和数字'):
        store.authenticate(db,dict(name=name,password=password),True,'test')


def test_existing_legacy_account_can_still_sign_in(tmp_path):
    db=tmp_path/'archive.db'
    store.initialize(db)
    salt=b'old-account-salt'
    with store.connection(db) as con:
        con.execute('INSERT INTO users(name,salt,digest) VALUES(?,?,?)',
                    ('旧用户',salt,store.password_key('oldpassword',salt)))
    data=store.authenticate(db,dict(name='旧用户',password='oldpassword'),False,'test')
    assert store.owner_for(db,data['token'])==1
