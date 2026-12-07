"""モデルを1つずつ読み込み、プロセスのメモリ（phys_footprint）がどれだけ増えるかを測る（ステップ5）。

読み込みのあと、各モデルで最大長（10 秒）の音声を1回読んでから測る（MPS の作業領域も含めるため）。
peak_gb は、そこまでの最大値（0.05 秒ごとに見る。読み込みの途中の一時的な山を含む）。
翻訳（llama-server）は別プロセスなので含まない。
"""

from __future__ import annotations

import argparse
import gc
import json

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="+", help="vad ecapa haas parakeet nemotron の並び（この順に足す）")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    import torch

    from jaen_live.asr.base import create
    from jaen_live.config import DEFAULTS
    from jaen_live.metrics.memory import PeakMemory
    from jaen_live.metrics.memory import current_bytes as footprint

    audio = np.random.default_rng(0).normal(0, 0.05, 10 * 16000).astype(np.float32)
    peak = PeakMemory(interval=0.05)
    rows, keep = [], []
    base = footprint()
    rows.append({"step": "python + torch", "footprint_gb": round(base / 1e9, 3)})
    for name in args.models:
        if name == "vad":
            from jaen_live.core.app import make_gate
            obj = make_gate(DEFAULTS)
            obj(audio[:512])
        elif name == "ecapa":
            from jaen_live.lid.ecapa import EcapaLID
            obj = EcapaLID(**DEFAULTS["ecapa"])
            obj(audio)
        else:
            runtime = "nemo"
            options = {**DEFAULTS["asr"][name], "device": args.device}
            obj = create(runtime, name, **options)
            obj.transcribe(audio, "en" if name == "parakeet" else "ja")
        keep.append(obj)
        gc.collect()
        if args.device == "mps":
            torch.mps.synchronize()
        now = footprint()
        rows.append({"step": f"+ {name}", "footprint_gb": round(now / 1e9, 3),
                     "added_gb": round((now - base) / 1e9, 3), "peak_gb": round(peak.peak / 1e9, 3)})
        base = now
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
