"""Serve the local leaflet reader. Run with the project's virtual environment."""
import io
import json
import re
import sys
import traceback
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
ASSETS = {'/': ('index.html', 'text/html; charset=utf-8'),
          '/style.css': ('style.css', 'text/css'), '/reader.js': ('reader.js', 'text/javascript'),
          '/leaflet.jpg': ('leaflet.jpg', 'image/jpeg'),
          '/scanner.webp': ('scanner.webp', 'image/webp')}
LIMIT = 12 * 1024 * 1024
PHOTO_VERSION = 11
PHOTO_MODEL = ROOT / 'models' / f'yaomingbai-cn-photo-v{PHOTO_VERSION}' / 'best'
ENGLISH_VERSION = 2 if (ROOT / 'models/yaozhidao-english-v2/best/model.safetensors').is_file() else 5
ENGLISH_MODEL = ROOT / 'models' / f'yaozhidao-english-v{ENGLISH_VERSION}' / 'best'
lock = Lock()


@lru_cache(maxsize=1)
def ocr_engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1)


def recognize(raw):
    try:
        with Image.open(io.BytesIO(raw), formats=('PNG', 'JPEG', 'WEBP')) as source:
            if source.width * source.height > 32_000_000:
                raise ValueError('图片过大，请裁剪到需要识别的段落。')
            image = ImageOps.exif_transpose(source).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('请上传可读取的 JPG、PNG 或 WebP 图片。') from exc
    image.thumbnail((3200, 3200))
    lines, _ = ocr_engine()(image)
    blocks = []
    for points, text, _ in lines or []:
        xs, ys = zip(*points)
        blocks.append({'text': text,
                       'box': [min(xs) / image.width, min(ys) / image.height,
                               max(xs) / image.width, max(ys) / image.height]})
    from yaomingbai.photo_quantities import order_table_notes
    ordered = order_table_notes(blocks)
    text = '\n'.join(block['text'] for block in ordered)
    offset = 0
    for block in ordered:
        length = len(block.pop('text'))
        block.update(start=offset, end=offset+length)
        offset += length+1
    return {'text': text, 'lines': ordered}


@lru_cache(maxsize=3)
def model_for(lang):
    import torch
    torch.set_num_threads(4)
    if lang in ('zh','zh-photo'):
        from yaomingbai.predict import NERPredictor
        path = PHOTO_MODEL if lang=='zh-photo' else ROOT/'models/yaomingbai-ner-v2-silver-dev-b8/best'
        return NERPredictor(path)
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    path = ENGLISH_MODEL
    return AutoTokenizer.from_pretrained(path, local_files_only=True), AutoModelForTokenClassification.from_pretrained(path, local_files_only=True)


def verified_photo_lines(text,lines):
    if not isinstance(lines,list) or len(lines)>len(text)+1:return []
    previous=-1
    for line in lines:
        if not isinstance(line,dict):return []
        a,b,box=(line.get(k) for k in ("start","end","box"))
        if type(a) is not int or type(b) is not int or not previous<=a<b<=len(text):return []
        if not isinstance(box,list) or len(box)!=4 or not all(type(v) in (int,float) and 0<=v<=1 for v in box):return []
        if box[0]>box[2] or box[1]>box[3]:return []
        previous=b
    return lines


def analyze(data):
    if not isinstance(data, dict):
        raise ValueError('请输入原文。')
    text, lang = data.get('text'), data.get('language', 'auto')
    if not isinstance(text, str) or not text.strip() or len(text) > 12000:
        raise ValueError('请输入 1 至 12000 字的原文。')
    if lang not in ('zh', 'en', 'auto'):
        raise ValueError('请选择中文或英文。')
    if lang == 'auto':
        lang = 'zh' if len(re.findall(r'[\u3400-\u9fff]', text)) * 4 > len(re.findall('[A-Za-z]', text)) else 'en'
    if lang == 'zh':
        photo = data.get('source') == 'photo'
        predictor = model_for('zh-photo' if photo else lang)
        entities = predictor.predict(text)['entities']
        if photo:
            photo_lines = verified_photo_lines(text,data.get("lines"))
            from yaomingbai.photo_ner import refine_photo
            if PHOTO_VERSION>=7:
                from yaomingbai.photo_layout import layout_entities
                entities=layout_entities(text,photo_lines,predictor,entities)
            references = PHOTO_MODEL / 'photo_examples.json'
            entities = refine_photo(text,entities,references if references.exists() else None)
            if PHOTO_VERSION>=7:
                from yaomingbai.photo_clauses import clause_entities
                entities=clause_entities(text,entities)
            if PHOTO_VERSION>=8:
                from yaomingbai.photo_regimen import regimen_entities
                entities=regimen_entities(text,entities)
            if PHOTO_VERSION>=9:
                from yaomingbai.photo_scopes import scoped_entities
                entities=scoped_entities(text,entities)
            if PHOTO_VERSION>=10:
                from yaomingbai.photo_noise import noise_entities
                entities=noise_entities(text,entities)
            from yaomingbai.photo_quantities import refine_quantities
            entities=refine_quantities(text,photo_lines,entities)
        engine = f'中文 BERT-CRF · 照片 V{PHOTO_VERSION}（数值抽取增强）' if photo else '中文 BERT-CRF'
    else:
        from yaomingbai.english_ner import extract
        from yaomingbai.english_context import enrich
        found = enrich(text, extract(text, *model_for(lang)))
        entities = found['entities'] + found['context']
        engine = f'英文 BERT V{ENGLISH_VERSION} + 上下文规则'
    return {'text': text, 'entities': sorted(entities, key=lambda item: item['start']),
            'language': lang, 'engine': engine}


class Reader(BaseHTTPRequestHandler):
    def respond(self, status, data, mime='application/json; charset=utf-8'):
        body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        asset = ASSETS.get(urlsplit(self.path).path)
        if asset:
            name, mime = asset
            self.respond(200, (ROOT / 'web' / name).read_bytes(), mime)
        else:
            self.respond(404, {'error': '没有这个页面。'})

    def do_POST(self):
        if self.path not in ('/api/ocr', '/api/extract'):
            return self.respond(404, {'error': '没有这个接口。'})
        port = self.server.server_port
        hosts = (f'127.0.0.1:{port}', f'localhost:{port}')
        if self.headers.get('Host') not in hosts or self.headers.get('Origin') not in (None, *(f'http://{host}' for host in hosts)):
            return self.respond(403, {'error': '请从本机工作台提交。'})
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= LIMIT:
                return self.respond(413, {'error': '文件为空或超过 12 MB。'})
            raw = self.rfile.read(length)
            with lock:
                result = recognize(raw) if self.path == '/api/ocr' else analyze(json.loads(raw))
        except ValueError as exc:
            return self.respond(400, {'error': str(exc)})
        except Exception:
            traceback.print_exc()
            return self.respond(500, {'error': '识别服务运行失败，请检查本地模型和启动日志。'})
        self.respond(200, result)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    server = ThreadingHTTPServer(('127.0.0.1', parser.parse_args().port), Reader)
    print(f'http://127.0.0.1:{server.server_port}', flush=True)
    server.serve_forever()
