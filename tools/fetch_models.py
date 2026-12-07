"""アプリのモデルの一覧（assets/models/manifest.json）にあるモデルを、アプリと同じ並びで落とす（CI とターミナル版用）。

URL のあるファイルは落として sha256 を確かめ、asset のファイルは assets/models から写す。揃っているものは飛ばす。

  uv run python tools/fetch_models.py silero-vad parakeet-onnx cat-translate-0.8b --dest models
  uv run python tools/fetch_models.py --list
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "models"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(entry: dict, dest: Path) -> None:
    for file in entry["files"]:
        target = dest / file["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if file.get("asset"):
            shutil.copyfile(ASSETS / file["path"], target)
            continue
        if "url" not in file:
            raise SystemExit(f"{file['path']} は URL がない（フォルダから取り込むもの）")
        if target.exists() and target.stat().st_size == file.get("size", -1) and sha256(target) == file["sha256"]:
            print(f"  揃っている {file['path']}", flush=True)
            continue
        part = target.with_name(target.name + ".part")
        with urllib.request.urlopen(file["url"]) as r, part.open("wb") as out:
            shutil.copyfileobj(r, out, 1 << 20)
        got = sha256(part)
        if got != file["sha256"]:
            part.unlink()
            raise SystemExit(f"sha256 が違う：{file['path']}（{got}）")
        part.replace(target)
        print(f"  落とした {file['path']}（{target.stat().st_size / 1e6:.1f} MB）", flush=True)


def main() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from jaen_live.config import MODELS_DIR

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ids", nargs="*", help="manifest の id")
    ap.add_argument("--dest", type=Path, default=Path(MODELS_DIR))
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    models = {m["id"]: m for m in json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))["models"]}
    if args.list or not args.ids:
        for m in models.values():
            print(f"{m['id']:22} {sum(f.get('size', 0) for f in m['files']) / 1e9:5.2f} GB  {m['label']}")
        return
    for model_id in args.ids:
        if model_id not in models:
            raise SystemExit(f"manifest にない：{model_id}")
        print(model_id, flush=True)
        fetch(models[model_id], args.dest)


if __name__ == "__main__":
    main()
