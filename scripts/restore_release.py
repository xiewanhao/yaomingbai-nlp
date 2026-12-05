"""Restore checked GitHub Release assets into a clone of the project."""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = {
    "models/yaomingbai-cn-photo-v11",
    "models/yaomingbai-ner-v2-silver-dev-b8",
    "models/yaozhidao-english-v5",
}


def file_hash(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def restore(entry, assets, root):
    paths = [assets / item["name"] for item in entry["assets"]]
    for path, item in zip(paths, entry["assets"]):
        with path.open("rb") as stream:
            if file_hash(stream) != item["sha256"]:
                raise ValueError(f"Asset checksum mismatch: {path}")
    with ExitStack() as stack:
        if len(paths) == 1:
            stream = stack.enter_context(paths[0].open("rb"))
        else:
            stream = stack.enter_context(tempfile.TemporaryFile())
            for path in paths:
                with path.open("rb") as part:
                    shutil.copyfileobj(part, stream)
            stream.seek(0)
            if file_hash(stream) != entry["sha256"]:
                raise ValueError(f"Archive checksum mismatch: {entry['archive']}")
            stream.seek(0)
        allowed = (root / entry["directory"]).resolve()
        with zipfile.ZipFile(stream) as archive:
            for name in archive.namelist():
                if not (root / name).resolve().is_relative_to(allowed):
                    raise ValueError(f"Unexpected path in archive: {name}")
            for info in archive.infolist():
                dest = root / info.filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    with dest.open("rb") as existing, archive.open(info) as expected:
                        if file_hash(existing) != file_hash(expected):
                            raise FileExistsError(f"Existing file differs: {dest}")
                    continue
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                    temp_path = Path(tmp.name)
                try:
                    with archive.open(info) as source, temp_path.open("wb") as target:
                        shutil.copyfileobj(source, target)
                    temp_path.replace(dest)
                finally:
                    temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="Directory containing downloaded assets")
    parser.add_argument("--all", action="store_true", help="Also restore datasets and API evaluation records")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "docs/release-manifest.json").read_text(encoding="utf8"))
    for entry in manifest["archives"]:
        if args.all or entry["directory"] in RUNTIME:
            restore(entry, args.assets, ROOT)
            print(entry["directory"])
