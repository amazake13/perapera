"""サイドカー（jaen-live-server）を PyInstaller で1フォルダにまとめる（インストーラー用。.github/workflows/package-win.yml）。

出力：app/sidecar/jaen-live-server/（electron-builder が resources/sidecar に入れる）。中の licenses/ に、
環境に入っている Python パッケージのライセンスのファイルを写す（MIT・BSD などは配るときに添える必要がある）。
ビルドはその OS の上でする（Windows 版は Windows で）。

  uv sync --locked --no-dev --extra onnx --extra server --group dist
  uv run --no-sync python tools/dist/build_sidecar.py
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = "jaen-live-server"
LICENSE_FILE = re.compile(r"(^|/)(LICEN[CS]E|COPYING|NOTICE|AUTHORS)[^/]*$|\.dist-info/licenses/", re.IGNORECASE)


def build(dist: Path, work: Path) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    entry = work / "entry.py"
    entry.write_text("from jaen_live.server.ws import main\n\nmain()\n", encoding="utf-8")
    args = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--name", NAME,
        "--distpath", str(dist), "--workpath", str(work / "build"), "--specpath", str(work),
        # jaen_live はバックエンドを importlib で読むので、拾われないモジュールがある（docs/step10_report.md）
        "--collect-submodules", "jaen_live", "--collect-data", "jaen_live", "--collect-data", "unidic_lite",
        # onnxruntime_genai は onnxruntime のパッケージの capi/ から onnxruntime のライブラリを探して読む
        "--collect-binaries", "onnxruntime", "--collect-binaries", "onnxruntime_genai",
        "--collect-data", "_sounddevice_data", "--collect-binaries", "_soundfile_data", "--collect-data", "_soundfile_data",
        str(entry),
    ]
    started = time.perf_counter()
    subprocess.run(args, check=True)
    print(f"pyinstaller: {time.perf_counter() - started:.0f} s", flush=True)
    return dist / NAME


def collect_licenses(out: Path) -> int:
    rows = []
    for dist in sorted(md.distributions(), key=lambda d: d.metadata["Name"].lower()):
        name, version = dist.metadata["Name"], dist.version
        license_ = dist.metadata.get("License-Expression") or next(iter((dist.metadata.get("License") or "").splitlines()), "")
        copied = 0
        for file in dist.files or []:
            if not LICENSE_FILE.search(str(file).replace("\\", "/")):
                continue
            src = Path(dist.locate_file(file))
            if src.is_file():
                target = out / name / Path(file).name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
                copied += 1
        rows.append(f"{name}=={version}\t{license_}\t{copied} file(s)")
    (out / "packages.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dist", type=Path, default=ROOT / "app" / "sidecar")
    ap.add_argument("--work", type=Path, default=ROOT / "build" / "pyinstaller")
    args = ap.parse_args()
    out = build(args.dist.resolve(), args.work.resolve())
    n = collect_licenses(out / "licenses")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{out}  {size / 1e6:.0f} MB, licenses of {n} packages", flush=True)


if __name__ == "__main__":
    main()
