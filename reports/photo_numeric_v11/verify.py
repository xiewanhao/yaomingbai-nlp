"""Replay the frozen photos through the running reader and compare to saved V10 outputs."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys
import requests

p = Path(__file__).resolve().parent
project = p.parents[1]
sys.path.insert(0,str(project/'scripts'))
from evaluate_chinese_numbers import quantities


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')


def predict(raw):
    url = 'http://127.0.0.1:8765'
    response = requests.post(url+'/api/ocr',data=raw,timeout=120)
    response.raise_for_status()
    ocr = response.json()
    response = requests.post(url+'/api/extract',json=dict(**ocr,source='photo',language='zh'),timeout=120)
    response.raise_for_status()
    return dict(**response.json(),ocr=ocr)


if __name__ == '__main__':
    first = p.parent/'random_photos_20261203'
    groups = [(first,first/'local','回归'),(first/'batch2',first/'batch2/local','回归'),
              (p,p/'holdout_old','新药品照片'),(p/'tables',p/'tables/old','定向剂量表')]
    rows = []
    totals = {}
    for folder, baseline, split in groups:
        for r in read(folder/'gold.json'):
            raw = (folder/r['file']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==r['sha256']
            dest = p/'final'/split
            dest.mkdir(parents=True,exist_ok=True)
            new = predict(raw)
            assert new['engine'].endswith('（数值抽取增强）')
            write(dest/(r['id']+'.json'),dict(**new,image_sha256=r['sha256']))
            old = read(baseline/(r['id']+'.json'))
            assert old['image_sha256']==r['sha256']
            g = quantities(r['entities'])
            row = dict(id=r['id'],drug=r['drug'],source=r['page'],url=r['url'],split=split)
            for name,z in [('原 V10',old),('增强版',new)]:
                for e in z['entities']:
                    assert z['text'][e['start']:e['end']]==e['text']
                q = quantities(z['entities'])
                counts = dict(tp=(g&q).total(),fp=(q-g).total(),fn=(g-q).total(),exact=int(q==g),images=1)
                totals.setdefault((split,name),Counter()).update(counts)
                row[name]=counts
            rows.append(row)
    lines=['# 药明白照片数值抽取增强评测','',
           '沿用中文 BERT-CRF V10 权重、原图和原有数值评分器。两版均从照片进入 OCR。按照片和类别逐项核对完整数值，范围需命中两端，忽略单位和字符位置。','',
           '| 样本 | 版本 | 命中 / 参考 | 正确 / 输出 | 数值 F1 | 整图全对 |',
           '|---|---|---:|---:|---:|---:|']
    for (split,name),c in totals.items():
        t,f,n=c['tp'],c['fp'],c['fn']
        lines.append(f"| {split} | {name} | {t}/{t+n}（{t/(t+n):.2%}） | {t}/{t+f}（{t/(t+f):.2%}） | {2*t/(2*t+f+n):.2%} | {c['exact']}/{c['images']} |")
    lines+=['','回归组 33 张用于诊断和改进。新药品组从同一零售图库此前随机打乱的后续候选选出 14 种药品；其中 1 种关键小字无法可靠标注，推理前排除。13 张计分图中 7 张有数值，6 张无数值。定向组包含两张实拍包装和一张商品用法图，均为布洛芬相关产品；该组用于二次修订表头、单位和跨列冲突规则，单独计分。三组均使用实物图像或原始商品图，没有将药名或参考答案提供给抽取器。','',
            '| 样本 | 药品及图片 | 原版命中 / 多报 / 漏报 | 增强版命中 / 多报 / 漏报 |','|---|---|---:|---:|']
    for row in rows:
        vals=[' / '.join(str(row[k][v]) for v in ('tp','fp','fn')) for k in ('原 V10','增强版')]
        lines.append(f"| {row['split']} | [{row['drug']}]({row['url']}) | {vals[0]} | {vals[1]} |")
    (p/'对照评测.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(p/'audit.json',rows)
    print('\n'.join(lines[:12]))
