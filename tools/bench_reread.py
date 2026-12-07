"""Haas の読み直し1回の時間 t(L) を測る（ステップ2）。

FLEURS ja test の音声をつないだものから L 秒の窓を切り出し、次の3通りで読む。
- plain:      jaen_live の HaasNemo（前処理→エンコーダ→デコードを直接呼ぶ）。内訳も記録する
- vocab:      同じく語彙あり（ブーストあり・なしの2回デコード。haas_asr.boosting と同じ判定）
- transcribe: `model.transcribe`（呼び出しごとのデータローダなどのオーバーヘッドを含む）

窓ごとに1回ずつ空読みしてから --repeats 回測り、中央値と最大を出す。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from jaen_live.config import MODELS_DIR

DEFAULT_MODEL = f"{MODELS_DIR}/haas/Haas-ja-v1.0/Haas-ja-v1.0.nemo"
SAMPLE_RATE = 16000


def peak_rss_gb() -> float:
    scale = 1 if sys.platform == "darwin" else 1024  # macOS はバイト、Linux は KiB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 1e9


def load_stream(bench: Path, subset: str, seconds: float) -> np.ndarray:
    """評価セットの音声を先頭から順につないだもの（seconds 秒ぶん）。"""
    parts, total = [], 0
    for line in (bench / f"{subset}.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        x = sf.read(bench / row["audio"], dtype="float32")[0]
        parts.append(x)
        total += len(x)
        if total >= seconds * SAMPLE_RATE:
            break
    return np.concatenate(parts)


def load_vocabulary(path: Path):
    """ja,reading,en の CSV（読みが空なら表記だけ）を haas_asr.Vocabulary にする。"""
    import haas_asr

    words = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            words.setdefault(row["ja"], [])
            if row.get("reading"):
                words[row["ja"]].append(row["reading"])
    return haas_asr.Vocabulary(words)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--subset", default="fleurs")
    ap.add_argument("--device", default="cpu", help="エンコーダを置くデバイス")
    ap.add_argument("--preprocessor-device", help="既定は device（mps のときは cpu）")
    ap.add_argument("--decoder-device", help="既定は device（mps のときは cpu）")
    ap.add_argument("--no-cpu-patch", action="store_true",
                    help="oneDNN のない CPU での depthwise 畳み込みの差し替えをしない")
    ap.add_argument("--encoder-dtype", help="エンコーダだけの精度（float16 など）")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--lengths", default="2,4,6,8,10,14")
    ap.add_argument("--windows", type=int, default=5, help="L ごとに切り出す窓の数")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--modes", default="plain,vocab",
                    help="plain / vocab / transcribe（model.transcribe。全部が同じデバイスのときだけ）")
    ap.add_argument("--vocab", type=Path, help="ja,reading,en の CSV")
    ap.add_argument("--label", help="結果に付ける名前")
    ap.add_argument("--out", type=Path, required=True, help="結果の JSON")
    args = ap.parse_args()

    from jaen_live.asr.nemo.haas import HaasNemo

    lengths = [float(x) for x in args.lengths.split(",")]
    modes = args.modes.split(",")
    stride = 37.0  # 窓の開始位置の間隔（秒）。窓どうしが重ならないように
    stream = load_stream(args.bench, args.subset, stride * args.windows + max(lengths))
    backend = HaasNemo(args.model, device=args.device, preprocessor_device=args.preprocessor_device,
                       decoder_device=args.decoder_device, dtype="float32", threads=args.threads,
                       encoder_dtype=args.encoder_dtype,
                       cpu_patch=not args.no_cpu_patch)
    vocabulary = load_vocabulary(args.vocab) if "vocab" in modes else None
    label = args.label or (f"{backend.preprocessor_device.type}/{backend.device.type}/"
                           f"{backend.decoder_device.type}")

    def run_transcribe(audio):
        t0 = time.perf_counter()
        text = backend.model.transcribe([audio], batch_size=1, verbose=False)[0].text.strip()
        return text, {}, time.perf_counter() - t0

    def run_backend(audio, vocab=None):
        r = backend.transcribe(audio, vocab=vocab)
        return r.text, r.detail, r.seconds

    runners = {"transcribe": run_transcribe, "plain": run_backend,
               "vocab": lambda audio: run_backend(audio, vocabulary)}
    results = []
    with torch.inference_mode():
        backend.warm_up()
        for mode in modes:  # vocab はデコード設定を切り替えるので最後に置く
            for seconds in lengths:
                times, parts, texts = [], [], []
                for w in range(args.windows):
                    start = int(w * stride * SAMPLE_RATE)
                    audio = np.ascontiguousarray(stream[start : start + int(seconds * SAMPLE_RATE)])
                    runners[mode](audio)  # 空読み
                    for _ in range(args.repeats):
                        text, part, elapsed = runners[mode](audio)
                        times.append(elapsed)
                        parts.append(part)
                    texts.append(text)
                row = {"mode": mode, "seconds": seconds, "n": len(times),
                       "median": statistics.median(times), "max": max(times)}
                for key in ("preprocess", "encode", "decode"):
                    if parts[0].get(key) is not None:
                        row[f"{key}_median"] = statistics.median(p[key] for p in parts)
                if parts[0].get("tokens") is not None:
                    row["tokens_median"] = statistics.median(len(p["tokens"]) for p in parts)
                row["example"] = texts[0]
                results.append(row)
                inner = " / ".join(f"{k} {row[k + '_median'] * 1000:.0f}"
                                   for k in ("preprocess", "encode", "decode") if k + "_median" in row)
                print(f"{label:14} {mode:10} L={seconds:4.0f}s  median {row['median']*1000:7.1f} ms"
                      f"  max {row['max']*1000:7.1f} ms" + (f"  ({inner} ms)" if inner else ""),
                      flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "label": label, "device": args.device,
        "preprocessor_device": str(backend.preprocessor_device),
        "decoder_device": str(backend.decoder_device), "threads": torch.get_num_threads(),
        "dtype": "float32", "encoder_dtype": args.encoder_dtype or "float32", "cpu_patched_convs": backend.patched, "torch": torch.__version__,
        "machine": platform.machine(), "cpu_count": os.cpu_count(),
        "vocab_words": len(vocabulary.words) if vocabulary else 0,
        "peak_rss_gb": round(peak_rss_gb(), 2), "results": results,
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
