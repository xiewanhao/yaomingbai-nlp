"""Serve the local leaflet reader. Run with the project's virtual environment."""
import io
import json
import os
import re
import sys
import ssl
import traceback
from time import perf_counter
from ipaddress import IPv4Address
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
OCR_CUDA_RUNTIME = Path(sys.prefix) / 'ocr-cuda'
OCR_USE_GPU = os.environ.get('YAOMINGBAI_OCR_DEVICE', 'auto').lower() != 'cpu'
if OCR_USE_GPU and (OCR_CUDA_RUNTIME / 'onnxruntime').is_dir():
    sys.path.insert(0, str(OCR_CUDA_RUNTIME))
sys.path.insert(0, str(ROOT / 'src'))
from yaomingbai import patient_store
from yaomingbai.medication_plan import dashboard, profile
ASSETS = {'/': ('index.html', 'text/html; charset=utf-8'),
          '/style.css': ('style.css', 'text/css'), '/reader.js': ('reader.js', 'text/javascript'),
          '/leaflet.jpg': ('leaflet.jpg', 'image/jpeg'),
          '/scanner.webp': ('scanner.webp', 'image/webp'),
          '/clinical.css': ('clinical.css', 'text/css; charset=utf-8'),
          '/clinical.js': ('clinical.js', 'text/javascript; charset=utf-8'),
          '/clinical-still.webp': ('clinical-still.webp', 'image/webp'),
          '/archive.js': ('archive.js', 'text/javascript; charset=utf-8'),
          '/archive.css': ('archive.css', 'text/css; charset=utf-8')}
LIMIT = 12 * 1024 * 1024
OCR_RECHECK = ROOT/'models/base/rapidocr-v5/ch_PP-OCRv5_rec_server.onnx'


def default_photo_version(models, second_ocr_available):
    # Versions 14 and 17 add OCR processing to their underlying NER checkpoint.
    candidates = [(17, 15), (14, 13)] if second_ocr_available else []
    for version, weights in candidates + [(13, 13), (12, 12), (11, 11)]:
        if (models / f'yaomingbai-cn-photo-v{weights}' / 'best/model.pt').is_file():
            return version, weights
    return 11, 11


PHOTO_VERSION, PHOTO_WEIGHTS = default_photo_version(ROOT / 'models', OCR_RECHECK.is_file())
PHOTO_MODEL = ROOT / 'models' / f'yaomingbai-cn-photo-v{PHOTO_WEIGHTS}' / 'best'
ENGLISH_VERSION = 2 if (ROOT / 'models/yaozhidao-english-v2/best/model.safetensors').is_file() else 5
ENGLISH_MODEL = ROOT / 'models' / f'yaozhidao-english-v{ENGLISH_VERSION}' / 'best'
ocr_lock = Lock()
extract_lock = Lock()


def enable_ocr_gpu(sessions):
    import onnxruntime as ort
    if not OCR_USE_GPU or 'CUDAExecutionProvider' not in ort.get_available_providers():
        return
    try:
        import torch  # Loads the CUDA/cuDNN libraries used by the OCR runtime.
        if not torch.cuda.is_available():
            return
        for session in sessions:
            # Text lines vary in width. Avoid exhaustive convolution tuning for each shape.
            session.set_providers([('CUDAExecutionProvider', {
                'cudnn_conv_algo_search': 'HEURISTIC', 'use_tf32': '0',
                'arena_extend_strategy': 'kSameAsRequested',
            }), 'CPUExecutionProvider'])
        print('OCR providers:', *(s.get_providers()[0] for s in sessions), file=sys.stderr, flush=True)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f'OCR GPU initialization failed: {exc}', file=sys.stderr, flush=True)
        for session in sessions:
            session.set_providers(['CPUExecutionProvider'])


@lru_cache(maxsize=1)
def ocr_engine():
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1)
    enable_ocr_gpu([engine.text_det.infer.session, engine.text_cls.infer.session,
                    engine.text_rec.session.session])
    return engine


@lru_cache(maxsize=1)
def second_reader():
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR(rec_model_path=str(OCR_RECHECK), intra_op_num_threads=4, inter_op_num_threads=1)
    enable_ocr_gpu([engine.text_rec.session.session])
    return engine


def recheck_regimen(panel, lines):
    """Re-read uncertain administration lines before sequence tagging."""
    output = []
    remaining = 0
    for points, word, confidence in lines:
        if re.search(r'用法|用量|剂量|一次|每次|一日|每日|服用方法',word):
            remaining = 4
        elif re.search(r'不良反应|注意事项|生产企业',word):
            remaining = 0
        if remaining and confidence < .965:
            xs, ys = zip(*points)
            pad = max(1, round((max(ys)-min(ys))*.09))
            box = (max(0,int(min(xs))-pad),max(0,int(min(ys))-pad),
                   min(panel.width,int(max(xs))+pad+1),min(panel.height,int(max(ys))+pad+1))
            if box[2]>box[0] and box[3]>box[1]:
                candidate,_ = second_reader()(panel.crop(box),use_det=False,use_cls=False)
                if candidate and candidate[0][1] >= max(.84,confidence-.015):
                    word,confidence = candidate[0]
        output.append((points,word,confidence))
        remaining = max(0,remaining-1)
    return output


def recheck_numeric_box(image, block):
    """Re-read only visibly clipped ranges or zero equivalents using the original pixels."""
    word = block['text']
    word = re.sub(r'(?<=\d)一(?=\d+(?:\.\d+)?\s*(?:片|粒|丸|袋|次|克|毫升|小时|天))','～',word)
    block['text'] = word
    if not re.search(r'^\s*[~～至－-]\s*\d|[（(]\s*0\s*(?:毫克|毫升|mg|ml|g)\s*[）)]',word,re.I):
        return
    left,top,right,bottom = block['box']
    w,h = image.size
    left = max(0,left-.1*(right-left))
    rect = (int(left*w),max(0,int(top*h)-1),min(w,int(right*w)+2),min(h,int(bottom*h)+1))
    if rect[2]<=rect[0] or rect[3]<=rect[1]:
        return
    crop = ImageOps.autocontrast(image.crop(rect).convert('L'),cutoff=1).convert('RGB')
    readings = []
    for engine in (ocr_engine(),second_reader()):
        candidate,_ = engine(crop,use_det=False,use_cls=False)
        if not candidate or candidate[0][1]<.83:
            return
        readings.append(candidate[0])
    def numbers(s):
        return re.findall(r'半|\d+(?:\.\d+)?',s)
    proposed = max(readings,key=lambda reading:reading[1])[0]
    if numbers(readings[0][0])==numbers(readings[1][0]) and len(numbers(proposed))>=len(numbers(word)):
        block['text']=proposed
        block['box']=[rect[0]/w,rect[1]/h,rect[2]/w,rect[3]/h]


def recheck_leaflet_statements(image, blocks):
    """Re-read small print in indications and warnings; preserve numeric and negative cues."""
    import math
    from yaomingbai.reader_points import CAUTION, CONTRA, INDICATION, SPECIAL
    active = False
    checked = 0
    for block in blocks:
        text = block['text']
        header = re.search(r'【([^】]{1,24})】', text)
        if header:
            active = header[1].strip() in (INDICATION | SPECIAL | CONTRA | CAUTION)
        if not active or len(text.strip()) < 5 or checked >= 40:
            continue
        left, top, right, bottom = (v * n for v, n in zip(block['box'], image.size * 2))
        if not 2 < bottom - top < 22 or right <= left:
            continue
        rect = (max(0, int(left)-1), max(0, int(top)-1),
                min(image.width, math.ceil(right)+1), min(image.height, math.ceil(bottom)+1))
        crop = image.crop(rect)
        checked += 1
        readings = []
        for view in (crop, ImageOps.autocontrast(crop.convert('L'), cutoff=1).convert('RGB')):
            view = view.resize((view.width*4, view.height*4), Image.Resampling.LANCZOS)
            candidates, _ = second_reader()(view, use_det=False, use_cls=False)
            if candidates:
                readings.append(candidates[0])
        normalize = lambda word: ''.join(ch.lower() for ch in word if ch.isalnum())
        critical = lambda word: re.findall(r'\d+(?:\.\d+)?|不|未|无|禁|忌|慎|勿', word)
        if readings and any(normalize(r[0]) != normalize(text) for r in readings):
            block['review_text'] = True
        if (len(readings) == 2 and min(r[1] for r in readings) >= .90 and
                normalize(readings[0][0]) == normalize(readings[1][0]) and
                critical(text) == critical(readings[0][0]) and
                (not header or header[0] in readings[0][0])):
            block['text'] = max(readings, key=lambda r: r[1])[0]


def detect_photo(raw):
    try:
        with Image.open(io.BytesIO(raw), formats=('PNG', 'JPEG', 'WEBP')) as source:
            if source.width * source.height > 32_000_000:
                raise ValueError('图片过大，请裁剪到需要识别的段落。')
            image = ImageOps.exif_transpose(source).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('请上传可读取的 JPG、PNG 或 WebP 图片。') from exc
    image.thumbnail((3200, 3200))
    # Product galleries often center a narrow printed panel in a large white frame.
    # Enlarge that panel for detection, then map its boxes back to the uploaded photo.
    ink = image.convert('L').point(lambda value: 255 if value < 237 else 0).getbbox()
    left,top,right,bottom = 0,0,image.width,image.height
    if ink and (ink[2]-ink[0])*(ink[3]-ink[1]) > image.width*image.height*.025:
        pad = max(8,round(max(image.size)*.016))
        left,top = max(0,ink[0]-pad), max(0,ink[1]-pad)
        right,bottom = min(image.width,ink[2]+pad), min(image.height,ink[3]+pad)
    panel = image.crop((left,top,right,bottom))
    scale = max(1.,min(2.,1400/max(panel.size)))
    if scale > 1.05:
        panel = panel.resize((round(panel.width*scale),round(panel.height*scale)),Image.Resampling.LANCZOS)
    lines, _ = ocr_engine()(panel)
    if PHOTO_VERSION >= 14 and lines:
        lines = recheck_regimen(panel, lines)
    blocks = []
    for points, text, _ in lines or []:
        if PHOTO_VERSION >= 16:
            from yaomingbai.photo_units import read_volume_unit
            text = read_volume_unit(text)
        xs, ys = zip(*points)
        sx,sy = (right-left)/panel.width,(bottom-top)/panel.height
        blocks.append({'text': text,
                       'box': [(left+min(xs)*sx)/image.width,(top+min(ys)*sy)/image.height,
                               (left+max(xs)*sx)/image.width,(top+max(ys)*sy)/image.height]})
    from yaomingbai.photo_quantities import missing_dose_boxes, order_table_notes, reading_columns
    if PHOTO_VERSION >= 17:
        for block in blocks:
            recheck_numeric_box(image,block)
    for box in list(missing_dose_boxes(blocks)):
        pixels = tuple(round(v*n) for v,n in zip(box,(image.width,image.height)*2))
        if pixels[2]<=pixels[0] or pixels[3]<=pixels[1]:
            continue
        crop = image.crop(pixels).resize((144,48),Image.Resampling.BICUBIC)
        words,_ = ocr_engine()(crop,use_det=False,use_cls=False)
        if words and words[0][1]>=.80 and re.fullmatch(r'\d+(?:\.\d+)?',words[0][0]):
            entry = dict(text=words[0][0],box=box)
            position = next((i for i,b in enumerate(blocks) if b['box'][1]>box[3]),len(blocks))
            blocks.insert(position,entry)
    ordered = order_table_notes(reading_columns(blocks) if PHOTO_VERSION >= 14 else blocks)
    return image, ordered


def transcribe(ordered):
    text = '\n'.join(block['text'] for block in ordered)
    offset = 0
    lines = []
    for block in ordered:
        length = len(block['text'])
        line = {k:v for k,v in block.items() if k!='text'}
        line.update(start=offset, end=offset+length)
        lines.append(line)
        offset += length+1
    return {'text': text, 'lines': lines}


def recognize(raw):
    image, ordered = detect_photo(raw)
    if PHOTO_VERSION >= 17:
        recheck_leaflet_statements(image, ordered)
    return transcribe(ordered)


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
        from yaomingbai.photo_quantities import daily_amounts
        entities = daily_amounts(text, entities)
        if photo and PHOTO_VERSION >= 15:
            from yaomingbai.photo_phases import phase_entities
            entities = phase_entities(text, entities)
        if photo and PHOTO_VERSION >= 16:
            from yaomingbai.photo_units import unit_entities
            entities = unit_entities(text, entities)
        if photo and PHOTO_VERSION >= 17:
            from yaomingbai.photo_units import exclude_study_observations
            entities = exclude_study_observations(text, entities)
        engine = f'中文 BERT-CRF · 照片 V{PHOTO_VERSION}（数值抽取增强）' if photo else '中文 BERT-CRF'
    else:
        from yaomingbai.english_ner import extract
        from yaomingbai.english_context import enrich
        found = enrich(text, extract(text, *model_for(lang)))
        entities = found['entities'] + found['context']
        engine = f'英文 BERT V{ENGLISH_VERSION} + 上下文规则'
    from yaomingbai.reader_points import reader_points
    return {'text': text, 'entities': sorted(entities, key=lambda item: item['start']),
            'points': reader_points(text, entities),
            'language': lang, 'engine': engine}


def timed_stage(name, lock, work, notify=None):
    start = perf_counter()
    if notify:
        notify({'stage': name, 'state': 'waiting'})
    with lock:
        ready = perf_counter()
        if notify:
            notify({'stage': name, 'state': 'running'})
        value = work()
    seconds = perf_counter() - ready
    wait = ready - start
    print(f'{name}: queue={wait:.2f}s work={seconds:.2f}s', file=sys.stderr, flush=True)
    return value, {'queue':round(wait,3), 'work':round(seconds,3)}


class Reader(BaseHTTPRequestHandler):
    def stream_photo(self, raw):
        self.send_response(200)
        self.send_header('Content-Type','application/x-ndjson; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Connection','close')
        self.end_headers()
        self.close_connection=True

        def emit(event):
            self.wfile.write((json.dumps(event,ensure_ascii=False)+'\n').encode())
            self.wfile.flush()

        try:
            (image,blocks),_ = timed_stage('ocr',ocr_lock,lambda:detect_photo(raw),emit)
            first=transcribe(blocks)
            if not first['text'].strip():
                emit({'state':'empty'})
                return
            def extract(ocr):
                return analyze({**ocr,'language':'auto','source':'photo'})
            draft,_ = timed_stage('extract',extract_lock,lambda:extract(first),emit)
            if PHOTO_VERSION < 17:
                emit({'state':'final','ocr':first,'result':draft})
                return
            emit({'state':'preview','ocr':first,'result':draft})
            timed_stage('review',ocr_lock,lambda:recheck_leaflet_statements(image,blocks),emit)
            final=transcribe(blocks)
            if final['text'] != first['text']:
                draft,_ = timed_stage('extract',extract_lock,lambda:extract(final),emit)
            emit({'state':'final','ocr':final,'result':draft})
        except (ConnectionError,TimeoutError):
            return
        except Exception as exc:
            if not isinstance(exc,ValueError):
                traceback.print_exc()
            try:
                emit({'state':'error','error':str(exc) if isinstance(exc,ValueError) else '识别未完成，请重新上传。'})
            except ConnectionError:
                pass

    def respond(self, status, data, mime='application/json; charset=utf-8'):
        body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if getattr(self.server, 'https_port', None):
            self.send_response(302)
            self.send_header('Location', f'https://{self.server.server_address[0]}:{self.server.https_port}/')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            return
        path = urlsplit(self.path).path
        demo_origin = getattr(self.server, 'demo_origin', None)
        if path in ('/preview', '/preview/') or (demo_origin and path == '/'):
            shell = (ROOT / 'web/index.html').read_text(encoding='utf-8')
            if demo_origin:
                shell = shell.replace('查看自己的用药计划和药品说明书。',
                                      '课程展示专用。请注册演示账号，上传教学样张或公开说明书。')
                shell = shell.replace('本机运行</span>', '课程演示</span>').replace(
                    'OCR 与实体识别模型均在本机运行，图片和文字不会上传到云端',
                    '图片通过加密连接发送给课程演示主机进行识别')
                shell = shell.replace('使用本机 RapidOCR', '使用 RapidOCR')
            head = '<link rel="stylesheet" href="/clinical.css"><script defer src="/clinical.js"></script>'
            return self.respond(200, shell.replace('</head>', head + '</head>').encode('utf-8'),
                                'text/html; charset=utf-8')
        asset = ASSETS.get(path)
        if asset:
            name, mime = asset
            self.respond(200, (ROOT / 'web' / name).read_bytes(), mime)
        else:
            self.respond(404, {'error': '没有这个页面。'})

    def do_POST(self):
        paths = ('ocr','read-photo','extract','login','register','logout','archive','save','delete','profile')
        if self.path not in {'/api/'+p for p in paths}:
            return self.respond(404, {'error': '没有这个接口。'})
        port = self.server.server_port
        address = self.server.server_address[0]
        hosts = {f'{address}:{port}'}
        if address == '127.0.0.1':
            hosts.add(f'localhost:{port}')
        host = self.headers.get('Host')
        secure = isinstance(self.connection, ssl.SSLSocket)
        scheme = 'https' if secure else 'http'
        demo_origin = getattr(self.server, 'demo_origin', None)
        if not secure and address != '127.0.0.1' and not demo_origin:
            return self.respond(403, {'error':'请从 HTTPS 手机入口登录。'})
        if demo_origin:
            hosts.add(urlsplit(demo_origin).netloc)
        expected_origin = demo_origin or f'{scheme}://{host}'
        if host not in hosts or self.headers.get('Origin') not in (None, expected_origin):
            return self.respond(403, {'error': '请从当前工作台提交。'})
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= LIMIT:
                return self.respond(413, {'error': '文件为空或超过 12 MB。'})
            action = self.path.removeprefix('/api/')
            store = self.server.archive_db
            if action not in ('ocr','read-photo') and length > 256*1024:
                raise patient_store.ApiProblem(413, '文字请求过大。')
            if action not in ('register','login'):
                token = self.headers.get('Authorization','').removeprefix('Bearer ')
                owner = patient_store.owner_for(store, token)
            raw = self.rfile.read(length)
            if action=='read-photo':
                return self.stream_photo(raw)
            if action != 'ocr':
                data = json.loads(raw)
                if not isinstance(data,dict):
                    raise ValueError('无效的请求。')
            if action in ('register','login'):
                result = patient_store.authenticate(store,data,action=='register',self.client_address[0])
            elif action in ('ocr','extract'):
                if action=='ocr':
                    result,timing = timed_stage(action,ocr_lock,lambda:recognize(raw))
                else:
                    result,timing = timed_stage(action,extract_lock,lambda:analyze(data))
                result['timing']=timing
            elif action=='profile':
                result = profile(patient_store.bounded(data,'text',12000,True))
            elif action=='logout':
                patient_store.logout(store,token)
                result = {}
            else:
                if action in ('save','delete'):
                    patient_store.save(store,owner,data,delete=action=='delete')
                medicines = patient_store.records(store,owner)
                result = {'medicines':medicines,'plan':dashboard(medicines)}
        except patient_store.ApiProblem as exc:
            return self.respond(exc.status, {'error':str(exc)})
        except ValueError as exc:
            return self.respond(400, {'error': str(exc)})
        except Exception:
            traceback.print_exc()
            return self.respond(500, {'error': '识别服务运行失败，请检查本地模型和启动日志。'})
        self.respond(200, result)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', type=IPv4Address, default=IPv4Address('127.0.0.1'),
                        help='监听本机回环地址或指定的局域网 IPv4 地址')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--cert',type=Path)
    parser.add_argument('--key',type=Path)
    parser.add_argument('--redirect-https-port',type=int)
    parser.add_argument('--archive-db',type=Path,default=patient_store.default_path())
    hosting = parser.add_mutually_exclusive_group()
    hosting.add_argument('--course-space', action='store_true', help='在专用 Hugging Face Space 中运行课程演示')
    hosting.add_argument('--course-domain', choices=['yaomingbai.help'], help='在课程域名的 HTTPS 反向代理后运行')
    parser.add_argument('--photo-version',choices=(14,15,16,17),type=int)
    args = parser.parse_args()
    demo_origin = None
    if args.course_domain:
        if args.archive_db.resolve() == Path(patient_store.default_path()).resolve():
            parser.error('请为课程网站指定独立的档案数据库。')
        demo_origin = 'https://' + args.course_domain
    if args.course_space:
        space_host = os.environ.get('SPACE_HOST', '')
        if (not re.fullmatch(r'[a-z0-9-]+\.hf\.space', space_host)
                or args.archive_db.resolve() == Path(patient_store.default_path()).resolve()):
            parser.error('课程云服务需要 Space 域名和独立的演示档案。')
        demo_origin = 'https://' + space_host
    if args.photo_version:
        PHOTO_VERSION = args.photo_version
        PHOTO_WEIGHTS = 13 if PHOTO_VERSION == 14 else 15
        PHOTO_MODEL = ROOT/'models'/f'yaomingbai-cn-photo-v{PHOTO_WEIGHTS}'/'best'
        if not (PHOTO_MODEL/'model.pt').is_file() or not OCR_RECHECK.is_file():
            parser.error('所选版本的中文照片模型或 OCRv5 权重缺失。')
    if not demo_origin and (not args.host.is_private or args.host.is_unspecified or args.host.is_reserved):
        parser.error('请选择本机回环地址或具体的局域网 IPv4 地址。')
    server = ThreadingHTTPServer((str(args.host), args.port), Reader)
    server.archive_db = args.archive_db
    server.demo_origin = demo_origin
    server.https_port = args.redirect_https_port
    if not server.https_port:
        patient_store.initialize(server.archive_db)
    if args.cert or args.key:
        if not (args.cert and args.key):
            parser.error('请同时指定证书和私钥。')
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(args.cert,args.key)
        server.socket = tls.wrap_socket(server.socket,server_side=True)
    print(f'{"https" if args.cert else "http"}://{args.host}:{server.server_port}', flush=True)
    server.serve_forever()
