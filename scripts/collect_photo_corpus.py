"""Build a frozen, seeded sample of actual product-gallery photographs for local coursework."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import urljoin
import html
import io
import json
import random
import re

from PIL import Image
import requests

ROOT = Path("data/raw/cn_photo_v1")
SEEDS = (24638, 173023, 211290, 209101, 417964, 888413, 1615, 897423)
SEED = 20261203


def page(pid):
    url = f"https://www.jianke.com/product/{pid}.html"
    try:
        response = requests.get(url, timeout=12)
        response.raise_for_status()
        markup = response.content.decode("utf-8", "replace")
        name = re.search(r'通用名称：</dt>\s*<dd>\s*<span>([^<]+)', markup)
        links = sorted(set(map(int, re.findall(r"/product/(\d+)\.html", markup))))
        photos = []
        for tag in re.findall(r"<img[^>]*loadBigImg[^>]*>", markup, re.S):
            src = html.unescape(re.search(r'src="([^"]+)', tag)[1])
            original = re.sub(r"!\d+x\d+", "", src.replace("/suo/", "")).partition("/resize")[0]
            original = re.sub(r"(image\.jianke\.com)(?=mall/|upload/)", r"\1/", original)
            photos.append(urljoin(url, original))
        return dict(pid=pid, page=url, drug=name[1].strip() if name else "", links=links,
                    photos=list(dict.fromkeys(photos)))
    except (requests.RequestException, ValueError, TypeError) as error:
        return dict(pid=pid, links=[], photos=[], drug="", error=str(error))


def collect(holdout=False, round_number=2):
    seed = 71209 + round_number-2 if holdout else SEED
    rng = random.Random(seed)
    previous = Path("data/raw/cn_photo_v1")
    earlier = [previous] + [Path(f"data/raw/cn_photo_v{i}_holdout") for i in range(2,round_number)]
    prior = [r for folder in earlier for r in json.loads((folder/"manifest.json").read_text(encoding="utf8"))] if holdout else []
    target = (24 if round_number==2 else 40) if holdout else 32
    (ROOT / "images").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as workers:
        seeds = ([row for folder in earlier for row in json.loads((folder / "draw.json").read_text(encoding="utf8"))["selected"]]
                 if holdout else list(workers.map(page, SEEDS)))
        # Expand the index to eye drops, cough formulations and topical products.
        # Fixed before any predictions on the new pictures.
        extra = (819590,885286,896958,876309,11874,441647,12035,59635,62352,901644,476127,166393) if round_number>=4 else ()
        if round_number>=6:
            extra += (878824,910069,23811,6476,13612,873805,23182)
        seeds.extend(workers.map(page,extra))
        category_ids = set()
        category_pages = ["https://www.jianke.com/list-01.html"] if round_number>=7 else []
        for url in category_pages:
            response=requests.get(url,timeout=15)
            response.raise_for_status()
            category_ids.update(map(int,re.findall(r"/product/(\d+)\.html",response.text)))
        candidates = sorted({n for row in seeds for n in row["links"]} | set(SEEDS) | set(extra) | category_ids)
        rng.shuffle(candidates)
        candidates = [n for n in candidates if n not in (888413, 417964)]
        selected, drugs = [], {r["drug"] for r in prior}
        for start in range(0, len(candidates), 12):
            for row in workers.map(page, candidates[start:start+12]):
                if len(row["photos"]) < 2 or not row["drug"] or row["drug"] in drugs:
                    continue
                selected.append(row)
                drugs.add(row["drug"])
                if len(selected) == target:
                    break
            if len(selected) == target:
                break
    (ROOT / "draw.json").write_text(json.dumps(dict(seed=seed, seeds=[r["pid"] for r in seeds if "pid" in r], category_pages=category_pages, candidates=candidates,
        selected=selected), ensure_ascii=False, indent=2), encoding="utf8")
    manifest, seen = [], {r["sha256"] for r in prior}
    for row in selected:
        for i, url in enumerate(row["photos"]):
            key = f"{row['pid']}-{i}"
            try:
                response = requests.get(url, timeout=12)
                response.raise_for_status()
                raw = response.content
                with Image.open(io.BytesIO(raw)) as img:
                    size, ext = img.size, img.format.lower()
                    img.verify()
                digest = sha256(raw).hexdigest()
                if digest in seen or ext not in ("jpeg","png","webp"):
                    continue
                seen.add(digest)
                path = ROOT / "images" / f"{key}.{ext}"
                path.write_bytes(raw)
                manifest.append(dict(id=key, drug=row["drug"], page=row["page"], url=url,
                                     path=path.as_posix(), size=size, sha256=digest))
            except (requests.RequestException, OSError, ValueError) as error:
                print(key, str(error), flush=True)
    (ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    print("draw", len(candidates), len(selected), len(manifest), flush=True)


def transcribe():
    from serve_reader import recognize
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf8"))
    target = ROOT / "ocr.jsonl"
    pending = ROOT / "ocr.pending.jsonl"
    cached = {}
    for file in (target,pending):
        if file.exists():
            for line in file.read_text(encoding="utf8").splitlines():
                try:
                    record=json.loads(line)
                except json.JSONDecodeError:
                    break
                cached[record["id"]]=record
    if target.exists() and not pending.exists() and set(cached)=={row["id"] for row in manifest}:
        return
    with pending.open("w", encoding="utf8") as output:
        for row in manifest:
            result = cached.get(row["id"])
            if result is None:
                result=dict(id=row["id"],**recognize(Path(row["path"]).read_bytes()))
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
    pending.replace(target)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--round",type=int,default=2)
    args = parser.parse_args()
    if args.holdout:
        ROOT = Path(f"data/raw/cn_photo_v{args.round}_holdout")
    if not (ROOT / "manifest.json").exists():
        collect(args.holdout,args.round)
    transcribe()
