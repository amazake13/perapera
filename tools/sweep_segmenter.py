"""区切りの設定（VAD のしきい値・最大長など）を変えて、確定テキストの CER と区切りの一致を比べる。

モデルを1回だけ読み、各設定で区切ったフレーズを確定と同じく読み直す（途中結果は読まない）。
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wav", type=Path, action="append", required=True, help="make_stream_wav.py の .wav")
    ap.add_argument("--thresholds", default="0.5,0.35,0.25")
    ap.add_argument("--max-phrase", default="10,12,14")
    ap.add_argument("--vad", default="silero", help="silero / rms / silero,rms")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import jacer

    from jaen_live.asr.nemo.haas import HaasNemo
    from jaen_live.audio.segmenter import PhraseSegmenter, SegmenterConfig
    from jaen_live.audio.vad import RmsGate, SileroVAD, SpeechGate
    from jaen_live.config import DEFAULTS

    vad_model = DEFAULTS["vad"]["model"]
    backend = HaasNemo(device="mps", encoder_dtype="auto")
    backend.warm_up()
    rows = []
    for wav, kind, thr, max_len in itertools.product(
            args.wav, args.vad.split(","), [float(t) for t in args.thresholds.split(",")],
            [float(m) for m in args.max_phrase.split(",")]):
        if kind == "rms" and thr != float(args.thresholds.split(",")[0]):
            continue  # rms はしきい値を変えない
        meta = json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))
        audio = sf.read(wav, dtype="float32")[0]
        audio = np.concatenate([audio, np.zeros(16000, np.float32)])
        gate = RmsGate() if kind == "rms" else SpeechGate(SileroVAD(vad_model), thr)
        seg = PhraseSegmenter(gate, SegmenterConfig(max_phrase_seconds=max_len))
        phrases = []
        for i in range(0, audio.size, 320):
            phrases += seg.push(audio[i : i + 320])
        if (last := seg.flush()) is not None:
            phrases.append(last)
        texts = [backend.transcribe(p.audio).text for p in phrases]
        kept = [(p, t) for p, t in zip(phrases, texts) if t]
        segs = meta["segments"]
        breaks = [(a["end"], b["start"]) for a, b in zip(segs, segs[1:]) if a["gap_after"] >= 0.7]
        starts = [p.start / 16000 for p, _ in kept[1:]]
        hit = sum(any(lo <= t <= hi + 0.3 for t in starts) for lo, hi in breaks)
        ref = "".join(s["text"] for s in segs)
        cer = jacer.cer([ref], ["".join(t for _, t in kept)], jacer.METRICS)
        row = {"wav": wav.name, "vad": kind, "threshold": thr if kind == "silero" else None,
               "max_phrase": max_len, "phrases": len(kept),
               "cut_by_length": sum(not p.by_pause for p, _ in kept), "breaks": f"{hit}/{len(breaks)}",
               **{k: round(v * 100, 2) for k, v in cer.items()}}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
