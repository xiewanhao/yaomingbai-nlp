"""Run the frozen image list through one of the three image-to-entity pipelines."""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import requests


ROOT = Path(__file__).resolve().parent
PROMPT = """只根据这一张图片中可见的中文用法用量，抽取用药数字。不按药名补全。DOSE 是每次或每日总用量，FREQ 是给药频次，DURATION 是明确建议的疗程。复诊期限、规格、包装支数、成分含量不算。不同人群有不同剂量时分别返回。范围保留两端。不要把一次、一日等引导词当成独立用量。每个实体返回 label、text（该数字及单位）、evidence（含人群或限定语的图中文字）。没有可见目标数字时返回空列表。只输出 JSON 对象 {"entities": [...]}。"""
ENDPOINTS = {
    'deepseek': ('https://api.deepseek.com/chat/completions', 'deepseek-flash', 'DEEPSEEK_API_KEY'),
    'doubao': ('https://ark.cn-beijing.volces.com/api/v3/chat/completions', 'doubao-seed-2-1-lite-260915', 'ARK_API_KEY'),
}


def run(system):
    samples = json.loads((ROOT/'gold.json').read_text(encoding='utf8'))
    output = ROOT/system
    output.mkdir(exist_ok=True)
    for sample in samples:
        key = sample['id']
        dest = output/(key+'.json')
        if dest.exists():
            continue
        file = ROOT/sample['file']
        raw = file.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sample['sha256']
        if system == 'local':
            response = requests.post('http://127.0.0.1:8765/api/ocr', data=raw, timeout=120)
            response.raise_for_status()
            ocr = response.json()
            if ocr['text'].strip():
                response = requests.post('http://127.0.0.1:8765/api/extract',
                    json={**ocr,'language':'zh','source':'photo'}, timeout=120)
                response.raise_for_status()
                result = response.json()
            else:
                result = {'entities':[], 'text':''}
            result['ocr'] = ocr
        else:
            url, model, variable = ENDPOINTS[system]
            uri = 'data:image/'+file.suffix[1:]+';base64,'+base64.b64encode(raw).decode()
            payload = dict(model=model, thinking={'type':'disabled'}, max_tokens=1200,
                messages=[{'role':'user','content':[{'type':'text','text':PROMPT},
                {'type':'image_url','image_url':{'url':uri}}]}])
            for attempt in range(3):
                response = requests.post(url, headers={'Authorization':'Bearer '+os.environ[variable]},
                    json=payload, timeout=120, allow_redirects=False)
                if response.status_code != 429 and response.status_code < 500:
                    break
                time.sleep(2**attempt)
            if response.status_code != 200:
                raise RuntimeError(f'{system} {key}: HTTP {response.status_code}: {response.text[:500]}')
            result = response.json()
            if not result.get('choices'):
                raise ValueError(f'{system} {key}: missing choices')
        result['image_sha256'] = sample['sha256']
        temp = dest.with_suffix('.tmp')
        temp.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
        temp.replace(dest)
        print(system,key,flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
