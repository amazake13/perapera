"""Haas-ja-v1.0（NeMo 実装、fla は純 PyTorch 版）で評価セットを書き起こし、jacer の CER を出す。

評価セットは tools/build_fleurs.py の出力（{"id", "audio", "text", "duration"} の jsonl）。
公式の評価（examples/evaluate_asr_ja_bench.py）は GPU・bf16・512件ずつだが、ここでは
jaen_live の HaasNemo バックエンドで1件ずつ読む（ストリーミングで使うのと同じ経路）。
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
from jaen_live.config import MODELS_DIR

DEFAULT_MODEL = f"{MODELS_DIR}/haas/Haas-ja-v1.0/Haas-ja-v1.0.nemo"


def peak_rss_gb() -> float:
    # macOS の ru_maxrss はバイト、Linux は KiB
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 1e9


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--bench", type=Path, required=True, help="評価セットのディレクトリ")
    ap.add_argument("--subset", default="fleurs")
    ap.add_argument("--device", default="cpu", help="cpu / mps / cuda")
    ap.add_argument("--dtype", default="auto",
                    help="auto（GPU は bf16、それ以外は float32）/ float32 / bfloat16 / float16")
    ap.add_argument("--encoder-dtype", help="エンコーダだけの精度（float16 など）")
    ap.add_argument("--preprocessor-device", help="既定は device（mps のときは cpu）")
    ap.add_argument("--decoder-device", help="既定は device（mps のときは cpu）")
    ap.add_argument("--limit", type=int, help="先頭から何件だけ読むか")
    ap.add_argument("--no-cpu-patch", action="store_true",
                    help="oneDNN のない CPU での depthwise 畳み込みの差し替えをしない")
    ap.add_argument("--threads", type=int, help="torch.set_num_threads")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import jacer

    if args.threads:
        torch.set_num_threads(args.threads)
    rows = [json.loads(line) for line in (args.bench / f"{args.subset}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    from jaen_live.asr.nemo.haas import HaasNemo

    started = time.perf_counter()
    backend = HaasNemo(args.model, device=args.device, preprocessor_device=args.preprocessor_device,
                       decoder_device=args.decoder_device, dtype=args.dtype,
                       encoder_dtype=args.encoder_dtype,
                       cpu_patch=not args.no_cpu_patch)
    load_seconds = time.perf_counter() - started
    dtype = next(backend.model.encoder.parameters()).dtype
    cpu_patch = backend.patched > 0
    print(f"loaded {backend.preprocessor_device}/{backend.device}/{backend.decoder_device} ({dtype})"
          f" in {load_seconds:.1f}s, {torch.get_num_threads()} threads, {backend.patched} convs patched",
          flush=True)

    hyps, seconds, tokens = [], [], []
    backend.warm_up()
    for i, r in enumerate(rows):
        audio = sf.read(args.bench / r["audio"], dtype="float32")[0]
        result = backend.transcribe(audio)
        seconds.append(result.seconds)
        hyps.append(result.text)
        tokens.append(result.detail["tokens"])
        if i % 50 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)

    audio_hours = sum(r["duration"] for r in rows) / 3600
    cer = jacer.cer([r["text"] for r in rows], hyps, jacer.METRICS)
    total = sum(seconds)
    summary = {
        "model": args.model, "device": args.device, "dtype": str(dtype),
        "preprocessor_device": str(backend.preprocessor_device),
        "decoder_device": str(backend.decoder_device), "threads": torch.get_num_threads(),
        "samples": len(rows), "audio_hours": round(audio_hours, 4),
        **{m: round(v * 100, 2) for m, v in cer.items()},
        "decode_seconds": round(total, 1), "rtfx": round(audio_hours * 3600 / total, 1),
        "load_seconds": round(load_seconds, 1), "peak_rss_gb": round(peak_rss_gb(), 2),
        "torch": torch.__version__, "cpu_patch": cpu_patch, "jacer": jacer.scoring_environment(),
        "pid": os.getpid(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"{args.subset}.jsonl", "w", encoding="utf-8") as f:
        for r, h, s, t in zip(rows, hyps, seconds, tokens, strict=True):
            f.write(json.dumps({"id": r["id"], "reference": r["text"], "hypothesis": h,
                                "duration": r["duration"], "seconds": s, "tokens": t},
                               ensure_ascii=False) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(" ".join(f"{m} {summary[m]:.2f}" for m in jacer.METRICS),
          f"| {total:.1f}s for {audio_hours * 3600:.0f}s audio (RTFx {summary['rtfx']})",
          f"| peak RSS {summary['peak_rss_gb']} GB")


if __name__ == "__main__":
    main()
