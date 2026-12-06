"""Summarize confirmed regimens and quote leaflet evidence for review."""
from collections import defaultdict
from itertools import combinations
import re
from .reader_points import sections

# Examples illustrate a named food group, not new drug-specific restrictions.
FOODS = {
    '辛辣': ('辛辣|辣椒|辣酱','辣椒、辣酱'),
    '生冷': ('生冷|冰饮','冰饮'),
    '油腻': ('油腻|油炸','油炸食品'),
    '酒精饮品': ('饮酒|喝酒|酒精|啤酒|白酒|红酒|[、忌禁戒及]酒','啤酒、白酒'),
    '葡萄柚': ('葡萄柚|西柚','葡萄柚、西柚汁'),
    '乳制品': ('牛奶|奶制品|乳制品|酸奶',''),
    '咖啡': ('咖啡',''), '茶': ('浓茶|茶水|绿茶',''),
    '含盐食品': ('高盐|腌制|咸菜',''), '高脂食物': ('高脂|肥肉',''),
    '清淡饮食': ('清淡',''), '易消化食物': ('易消化',''),
    '粥': ('米粥|小米粥|白粥',''), '鸡蛋': ('鸡蛋|蛋羹',''),
    '蔬菜': ('蔬菜|青菜',''), '水果': ('水果',''), '水': ('饮水|喝水|温水|白开水',''),
    '豆制品': ('豆制品|豆浆|豆腐',''), '海鲜': ('海鲜|海产品',''),
}
BAN = re.compile(r'严禁|禁止|不得|切勿|不能|不可|忌(?:食|口|酒|烟|饮|用|吃|辛辣|生冷|油腻)')
AVOID = re.compile(r'不宜|不建议|避免|少(?:食|吃|喝|饮)|限制|尽量不')
POSITIVE = re.compile(r'宜(?:食|吃|饮)|建议|推荐|可食|可吃|多(?:吃|食|饮|喝)|饮食宜|应(?:多|以)|宜清淡')
LIFE = re.compile(r'吸烟|戒烟|忌烟|驾驶|驾车|操作机械|高空作业|休息|熬夜|剧烈运动|防晒')
DIET = re.compile(r'饮食|食物|食品|食用|禁食|禁饮|忌食|宜食|进食|饮用')
FOOD_SECTIONS={'注意事项','警告','禁忌','禁忌症','禁忌证','用法用量','药物相互作用','饮食禁忌','饮食','生活建议',
               'warnings','precautions','contraindications','drug interactions','directions'}
INTERACT_SECTIONS={'药物相互作用','药物互相作用','相互作用','禁忌','禁忌症','禁忌证','注意事项','drug interactions','warnings','contraindications'}
COMBINATION = re.compile(r'合用|联用|同用|同服|并用|一起服用|同时(?:使用|服用|用药)|相互作用|coadminist|concomitant|take with',re.I)
# Only uncomplicated explicit prohibitions earn a pair-specific prohibition label.
STRICT_PAIR=re.compile(r'(?:禁止|严禁|不得|禁忌|不可|不能)(?:同时)?(?:与|和)?{drug}(?:同时)?(?:合用|联用|同用|同服|并用|服用|使用)|'
                       r'(?:与|和){drug}(?:禁止|严禁|不得|禁忌|不可|不能)(?:同时)?(?:合用|联用|同用|同服|并用|服用|使用)')
ALIASES={'扑热息痛':'对乙酰氨基酚','acetaminophen':'对乙酰氨基酚','paracetamol':'对乙酰氨基酚'}
# FDA OTC internal analgesic labeling guide, Table 2 (21 CFR 201.326).
# A class mention triggers review; it does not establish a patient-specific prohibition.
NSAIDS={'布洛芬','阿司匹林','萘普生钠','酮洛芬','ibuprofen','aspirin','naproxen sodium','ketoprofen'}
def canonical(s):
    s=s.strip().casefold()
    return ALIASES.get(s,s)


def leaflet_lines(text):
    for section,a,b in sections(text):
        body=re.sub(r'\n(?=[ \t]*\d{1,2}[、.．](?!\d))','。',text[a:b])
        body=re.sub(r'(?<=[\u3400-\u9fff，、])\s*\n\s*(?=[\u3400-\u9fff])','',body)
        for item in re.split(r'[。;；！？!\n]+',body):
            line=re.sub(r'^\s*(?:\d{1,2}[、.．](?!\d))\s*','',item).strip(' \t:：')
            if line:
                yield section,line


def profile(text):
    groups=defaultdict(list)
    for title,a,b in sections(text):
        groups[title].append(text[a:b].strip(' \r\n：:'))
    name=re.search(r'通用名称\s*[:：]\s*([^\n【。]{2,80})',text)
    title=re.search(r'(?m)^\s*([^\s【】]{2,42})说明书\s*$',text)
    ing=' '.join(groups['成份']+groups['成分']+groups['主要成份']+groups['active ingredient'])
    ing=re.split(r'辅料|非活性成分|inactive ingredient',ing,flags=re.I)[0]
    ing=re.sub(r'^(?:本品(?:的)?(?:主要)?(?:成分|成份)?(?:为|是|有)|主要成分为)\s*','',ing)
    ingredients=[]
    for piece in re.split(r'[、，,；;\n]+',ing):
        piece=re.sub(r'^(?:本品为复方制剂[。.]?\s*)?(?:其组[分份]为|每(?:片|粒|袋|毫升|支)含(?:有)?|主要成份为)\s*[:：]?\s*','',piece.strip())
        piece=re.sub(r'\s*\d+(?:\.\d+)?\s*(?:毫克|微克|克|毫升|mg|mcg|µg|ml|g)\s*[。.]?$','',piece,flags=re.I)
        if '复方制剂' not in piece:
            ingredients.append(piece.strip(' 。.：:'))
    directions=' '.join(groups['用法用量']+groups['directions']+groups['dosage and administration'])
    meal=re.findall(r'(?:早|午|晚)?(?:餐|饭)(?:前|后|时)(?:\s*(?:半|[一二三\d]+)\s*(?:分钟|小时))?|随餐|空腹|睡前',directions)
    distinct_meals=list(dict.fromkeys(meal))
    template=None
    daily=re.findall(r'(?:一日|每日|每天)\s*([123一二三两])\s*次',directions)
    if len(daily)==1 and len(distinct_meals)==1 and not re.search(r'必要时|按需|每隔|每\d|每周|每月|儿童|小儿|成人|或|调整|首剂|递增|递减|疗程|隔日',directions):
        n={'1':1,'一':1,'2':2,'二':2,'两':2,'3':3,'三':3}[daily[0]]
        cue=distinct_meals[0]
        direction=-1 if '前' in cue else 1 if '后' in cue else 0
        named=[i for i,word in enumerate(('早','午','晚')) if word in cue]
        if (n==3 or (n==1 and named)) and re.search('饭|餐',cue):
            gap=re.search(r'(\d+)\s*(分钟|小时)',cue)
            minutes=int(gap[1])*(60 if gap[2]=='小时' else 1) if gap else 30 if '半小时' in cue else None
            template={'indices':list(range(3)) if n==3 and not named else named,'direction':direction,'minutes':minutes}
    return {'name':name[1].strip() if name else title[1] if title else '',
            'ingredients':[s for s in ingredients if 1<len(s)<=80][:100],
            'directions':directions,'meal':distinct_meals[0] if len(distinct_meals)==1 else '',
            'template':template}


def classify_diet(line):
    if re.search(r'无需|不必|不需要|尚不明确|不受|没有限制|并非',line):return 'verify'
    if BAN.search(line):return 'ban'
    if AVOID.search(line):return 'avoid'
    if POSITIVE.search(line):return 'recommend'
    return 'verify'


def dashboard(medicines):
    active=[m for m in medicines if m['active']]
    advice=defaultdict(list)
    restrictions=set()
    positive=[]
    alerts=[]
    held=set()
    schedules=[]
    lines={m['id']:list(leaflet_lines(m['text'])) for m in medicines}
    for m in active:
        for section,line in lines[m['id']]:
            if section and section not in FOOD_SECTIONS:continue
            # Keep qualifiers and the entire quote. Mixed instructions remain together for review.
            foods=[food for food,(pat,_) in FOODS.items() if re.search(pat,line)]
            evidence={'drug':m['name'],'quote':line,'section':section or '原文'}
            if foods or DIET.search(line):
                category=classify_diet(line)
                if ((BAN.search(line) or AVOID.search(line)) and
                     POSITIVE.search(re.sub('不建议','',line))) or re.search(r'如果|若|除非|患者|仅限|必要时',line):
                    category='verify'
                if category!='recommend': restrictions.update(foods)
                examples=list(dict.fromkeys(FOODS[f][1] for f in foods if FOODS[f][1]))
                entry=dict(evidence,foods=foods,examples=examples if category in ('ban','avoid') else [])
                if category=='recommend':positive.append(entry)
                else:advice[category].append(entry)
            if LIFE.search(line):
                advice['life'].append(evidence)
        if not m['ingredients']:
            alerts.append({'kind':'review','title':m['name']+'的活性成分待补充','detail':'补全并核对成分后，再检查与其他药品的重合。'})
    for a,b in combinations(medicines,2):
        shared=sorted({canonical(i) for i in a['ingredients']} & {canonical(i) for i in b['ingredients']})
        both_active=a['active'] and b['active']
        pair=a['name']+' ＋ '+b['name']+('' if both_active else '（含仅存档药品）')
        if shared:
            alerts.append({'kind':'review','title':'活性成分重复 · '+pair,'detail':'共同成分：'+'、'.join(shared)+'。请药师核对是否重复用药。'})
        for m,other in ((a,b),(b,a)):
            names={other['name'],*other['ingredients']}
            aliases={alias for alias,standard in ALIASES.items() if standard in {canonical(n) for n in names}}
            names.update(aliases|{canonical(n) for n in names})
            for section,line in lines[m['id']]:
                if section not in INTERACT_SECTIONS or not COMBINATION.search(line):continue
                hits=[n for n in names if len(n)>1 and n.casefold() in line.casefold()]
                if not hits:
                    class_members=NSAIDS & {canonical(i) for i in other['ingredients']}
                    if class_members and re.search(r'非甾体(?:类)?(?:抗炎药|消炎药)|NSAIDs?',line,re.I):
                        alerts.append({'kind':'review','title':'药物类别联用待核对 · '+pair,
                                       'detail':other['name']+'含'+'、'.join(sorted(class_members))+'。'+m['name']+'【'+section+'】'+line})
                    continue
                named='(?:'+'|'.join(map(re.escape,hits))+')'
                strong=bool(re.search(STRICT_PAIR.pattern.format(drug=named),line,re.I)) and not re.search(r'除非|必要时|若|如果|无需|并非|不必|尚无|未见',line)
                alerts.append({'kind':'stop' if strong else 'review','title':('说明书明确禁止联用 · ' if strong else '联用原文待核对 · ')+pair,
                               'detail':m['name']+'【'+section+'】'+line})
                if strong and both_active:held.update((a['id'],b['id']))
    if len(active)>1:
        for m in active:
            for section,line in lines[m['id']]:
                if section in INTERACT_SECTIONS and COMBINATION.search(line):
                    evidence={'drug':m['name'],'section':section,'quote':line}
                    advice['interaction_text'].append(evidence)
    for entry in positive:
        conflicts=restrictions.intersection(entry['foods'])
        if conflicts or ('水果' in entry['foods'] and '葡萄柚' in restrictions) or ('葡萄柚' in entry['foods'] and '水果' in restrictions):
            advice['verify'].append(entry)
        else:advice['recommend'].append(entry)
    for m in active:
        if m['id'] not in held:
            schedules.extend({'time':t,'name':m['name'],'meal':m['meal'],'dose':m['dose']} for t in m['times'])
    # Suggest preparation examples only for a narrow, compatible set of explicit restrictions.
    ideas=[]
    if active and (restrictions & {'辛辣','油腻'} or any('清淡饮食' in e['foods'] for e in advice['recommend'])):
        if (restrictions <= {'辛辣','油腻','生冷','酒精饮品','清淡饮食'} and
            not advice['verify'] and not any(re.search(r'限(?:水|钾|钠|磷)|禁食|禁饮|低蛋白|过敏史',m['text']) for m in active)):
            ideas=['普通饮食的搭配举例（已知过敏、限糖、限钾等请以个人饮食医嘱为准）：',
                   '早餐可选温热的米粥配蒸蛋；午餐可选米饭配不加辣椒的清蒸蔬菜；晚餐可选清汤面配熟蔬菜。做法少油，不用烈酒调味。']
    return {'alerts':alerts,'schedule':sorted(schedules,key=lambda s:s['time']),
            'held':[m['name'] for m in active if m['id'] in held],
            'pending':[m['name'] for m in active if not m['times'] and m['id'] not in held],
            'advice':advice,'ideas':ideas,'active_count':len(active)}
