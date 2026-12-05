"""Fetch versioned model/data assets without executing remote code.

All files remain local. Third-party text rights are recorded, not inferred from
the availability of a public download. Run from the repository root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
AGENT = "yaomingbai-course-research/0.1"
BERT_REPO = "google-bert/bert-base-chinese"
BERT_REVISION = "8f23c25b06e129b6c986331a13d8d025a92cf0ea"


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def get_json(url: str) -> dict:
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=40) as response:
                return json.load(response)
        except Exception:
            if attempt == 4:
                raise
            time.sleep(1 + attempt)


def download(url: str, target: Path, sha256: str | None = None) -> dict:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (not sha256 or digest(target) == sha256):
        print(f"Already verified: {target.name} ({target.stat().st_size:,} bytes)", flush=True)
        return {"path": str(target.relative_to(ROOT)), "sha256": digest(target), "bytes": target.stat().st_size, "url": url}
    partial = target.with_name(target.name + ".part")
    for attempt in range(6):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"User-Agent": AGENT}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as response:
                mode = "ab" if offset and response.status == 206 else "wb"
                if mode == "ab" and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Server returned an inconsistent resume range")
                written = offset if mode == "ab" else 0
                last_print = written
                print(f"Downloading {target.name}, starting at {written:,}", flush=True)
                with partial.open(mode) as stream:
                    while block := response.read(1024 * 1024):
                        stream.write(block)
                        written += len(block)
                        if written - last_print >= 32 * 1024 * 1024:
                            print(f"{target.name}: {written / 1048576:.0f} MiB", flush=True)
                            last_print = written
            actual = digest(partial)
            if sha256 and actual != sha256:
                raise ValueError(f"Checksum mismatch for {target.name}: {actual}")
            partial.replace(target)
            return {"path": str(target.relative_to(ROOT)), "sha256": actual, "bytes": target.stat().st_size, "url": url}
        except Exception as error:
            print(f"Attempt {attempt + 1}: {type(error).__name__}: {error}", flush=True)
            if attempt == 5:
                raise
            time.sleep(1 + attempt)


def stage_local_data() -> None:
    annotated = ROOT / ".artifacts/dataset_research_annotated"
    target = ROOT / "data/raw"
    target.mkdir(parents=True, exist_ok=True)
    assets = []
    sources = [
        (annotated / "supplementary/mnbvc_medical_20250624.jsonl.gz", target / "mnbvc/medical_20250624.jsonl.gz", "b4928f883728ad9981dcfc371f4c332f63d22d7b45fc8f13eed2a8c012d81b2b", "https://huggingface.co/datasets/liwu/MNBVC/resolve/c153d877b4af9c66026ee6fa4eefbc29dd8c11b0/medical/20250624/output.jsonl.gz"),
        (annotated / "dosage.zip", target / "medical_dataset/dosage.zip", "3b3a8005716d6e79451d5ef3d8a7f155e0a73c0f892d7b97fd3ac438cd8bbe94", "https://raw.githubusercontent.com/yangsha/Medical_dataset/d552ad40699334da5f877665f369f1048b5aedb0/dosage.zip"),
        (ROOT / ".artifacts/dataset_research_drug/drug_db_v2.json", target / "medgraphrag/drug_db_v2.json", "8c693243d2a64cecc16beedcc765be84088d4a82005778e61bf16fb77b0829cc", "https://raw.githubusercontent.com/lanciSTar/MedGraphRAG-Drug-DB/main/drug_db_v2.json"),
    ]
    for source, dest, expected, url in sources:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.exists():
            if not dest.exists() or digest(dest) != expected:
                shutil.copyfile(source, dest)
            actual = digest(dest)
            if actual != expected:
                raise ValueError(f"Local source checksum mismatch: {source}")
            assets.append({"path": str(dest.relative_to(ROOT)), "sha256": actual, "bytes": dest.stat().st_size, "url": url})
        else:
            assets.append(download(url, dest, expected))
    # Keep source notices alongside the raw data, including explicit limitations.
    for source, dest in [
        (annotated / "SOURCE_README.md", target / "medical_dataset/SOURCE_README.md"),
        (annotated / "DATASET_FINDINGS.txt", target / "DATASET_FINDINGS.txt"),
        (annotated / "supplementary/SOURCE_README_mnbvc.md", target / "mnbvc/SOURCE_README.md"),
    ]:
        if source.exists():
            shutil.copyfile(source, dest)
    for name in ["README.md", "NOTICE.md", "LICENSE"]:
        source = ROOT / ".artifacts/dataset_research_drug" / name
        if source.exists():
            shutil.copyfile(source, target / "medgraphrag" / name)
    (target / "asset_manifest.json").write_text(json.dumps({"assets": assets, "rights": "Public access is not evidence of unrestricted redistribution rights; see source notices."}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Staged {len(assets)} verified raw assets", flush=True)


def fetch_bert() -> None:
    target = ROOT / "models/base/bert-base-chinese"
    target.mkdir(parents=True, exist_ok=True)
    metadata = get_json(f"https://huggingface.co/api/models/{BERT_REPO}/revision/{BERT_REVISION}?blobs=true")
    assets = []
    names = {"README.md", "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt"}
    for item in metadata["siblings"]:
        name = item["rfilename"]
        if name in names:
            sha = item.get("lfs", {}).get("sha256")
            assets.append(download(f"https://huggingface.co/{BERT_REPO}/resolve/{BERT_REVISION}/{name}?download=true", target / name, sha))
    if {Path(item["path"]).name for item in assets} != names:
        raise ValueError("Missing base-model files")
    (target / "asset_manifest.json").write_text(json.dumps({"repo": BERT_REPO, "revision": BERT_REVISION, "assets": assets}, indent=2), encoding="utf-8")
    print("Base model verified and ready", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-data", action="store_true")
    parser.add_argument("--model", action="store_true")
    args = parser.parse_args()
    if args.stage_data:
        stage_local_data()
    if args.model:
        fetch_bert()
