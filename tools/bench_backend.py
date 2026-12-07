"""ASR バックエンド（どの runtime でも）の読み直し1回の時間 t(L) を測る（ステップ9。ステップ2の表と同じ形）。

設定（configs/*.yaml と --set）から jaen-live と同じオプションでバックエンドを作り、評価セットの音声を
先頭からつないだものから L 秒の窓を切り出して読む。窓ごとに1回空読みしてから --repeats 回測る。
Windows でも動くように、POSIX 専用の API（resource など）は使わない。

  uv run --extra onnx python tools/bench_backend.py --config configs/win-onnx.yaml --model haas \
      --bench "%JAEN_LIVE_DATA%/asr-ja-bench-v1.1/fleurs.jsonl" --out runs/step9/bench-haas-int8.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jaen_live.asr.base import create  # noqa: E402
from jaen_live.config import add_arguments, load  # noqa: E402
from jaen_live.core.app import backend_options  # noqa: E402
from jaen_live.metrics.memory import PeakMemory  # noqa: E402

SAMPLE_RATE = 16000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(ap)
    ap.add_argument("--model", required=True, help="haas / parakeet / nemotron")
    ap.add_argument("--bench", type=Path, required=True, help="{audio} の jsonl")
    ap.add_argument("--lengths", default="2,4,6,8,10,14")
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    config = load(args)
    lengths = [float(x) for x in args.lengths.split(",")]
    stride = 37.0
    need = (stride * args.windows + max(lengths)) * SAMPLE_RATE
    parts, total = [], 0
    for line in args.bench.read_text(encoding="utf-8").splitlines():
        x = sf.read(args.bench.parent / json.loads(line)["audio"], dtype="float32")[0]
        parts.append(x)
        total += x.size
        if total >= need:
            break
    stream = np.concatenate(parts)
    peak = PeakMemory()
    started = time.perf_counter()
    backend = create(config["runtime"], args.model, **backend_options(config, args.model))
    load_seconds = time.perf_counter() - started
    backend.warm_up()
    rows = []
    for seconds in lengths:
        times = []
        for w in range(args.windows):
            start = int(w * stride * SAMPLE_RATE)
            audio = np.ascontiguousarray(stream[start: start + int(seconds * SAMPLE_RATE)])
            backend.transcribe(audio, config["lang"])
            for _ in range(args.repeats):
                times.append(backend.transcribe(audio, config["lang"]).seconds)
        rows.append({"seconds": seconds, "n": len(times), "median": round(statistics.median(times), 4),
                     "max": round(max(times), 4)})
        print(f"L={seconds:>4} s  median {rows[-1]['median']:.3f} s  max {rows[-1]['max']:.3f} s", flush=True)
    peak.stop()
    result = {"model": args.model, "runtime": config["runtime"], "options": backend_options(config, args.model),
              "platform": platform.platform(), "processor": platform.processor(), "load_seconds": round(load_seconds, 2),
              "peak_memory_gb": round(peak.peak / 1e9, 3), "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
