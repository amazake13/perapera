"""Nemotron の ONNX 版（int4、asr/onnx/nemotron.py）を、ステップ5の transformers 版の結果と比べる（ステップ8）。

同じ FLEURS の発話（ja / en 各 --limit 件、ステップ5の nemotron_check と同じ先頭から）で：
- reread（新しいキャッシュから全体を流す）と native（音声を 0.56 秒ずつ push して finalize）の CER / WER
- transformers 版（runs/step5/nemotron-check/outputs.jsonl の reread、native560）と文字列が一致した数
- auto で読んだときの言語タグ（<ja-JP> / <en-US>）が正しかった数（言語判定 nemotron_tag 用）
- 1発話の時間、チャンク1つ（push 1回）の時間
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nemotron_check import wer  # noqa: E402

from jaen_live.asr.onnx.nemotron import DEFAULT_MODEL, NemotronOnnx  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", action="append", required=True, metavar="LANG=FILE.jsonl")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--hf-outputs", type=Path, default=Path("runs/step5/nemotron-check/outputs.jsonl"))
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import jacer

    hf = {}
    if args.hf_outputs.exists():
        for line in args.hf_outputs.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            hf[(r["lang"], r["id"])] = r
    fixed = NemotronOnnx(args.model, mode="native", language="fixed", threads=args.threads)
    fixed.warm_up()
    summary, rows_out = {}, []
    for item in args.set:
        lang, _, path = item.partition("=")
        path = Path(path)
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l][: args.limit]
        refs, hyps = [], {"reread": [], "native560": []}
        times = {"reread": [], "native560": [], "chunk": [], "auto": [], "audio": []}
        same_hf = {"reread": 0, "native560": 0}
        tags = {"correct": 0, "wrong": 0, "missing": 0}
        for row in rows:
            audio = sf.read(path.parent / row["audio"], dtype="float32")[0]
            refs.append(row.get("raw") or row["text"])
            times["audio"].append(audio.size / 16000)
            r = fixed.transcribe(audio, lang)
            hyps["reread"].append(r.text)
            times["reread"].append(r.seconds)
            started = time.perf_counter()
            step = fixed.chunk_frames * fixed.mel.hop
            for i in range(0, audio.size, step):
                t = time.perf_counter()
                fixed.push(audio[i: i + step], lang)
                times["chunk"].append(time.perf_counter() - t)
            res = fixed.finalize()
            times["native560"].append(time.perf_counter() - started)
            hyps["native560"].append(res.text)
            auto = fixed.transcribe(audio, None)
            times["auto"].append(auto.seconds)
            tags["missing" if auto.lang is None else "correct" if auto.lang == lang else "wrong"] += 1
            ref_hf = hf.get((lang, row["id"]))
            if ref_hf:
                for k in same_hf:
                    same_hf[k] += hyps[k][-1] == ref_hf[k]
            rows_out.append({"lang": lang, "id": row["id"], "ref": refs[-1], "onnx_reread": hyps["reread"][-1],
                             "onnx_native560": hyps["native560"][-1], "onnx_auto": auto.text, "auto_tag": auto.lang,
                             "hf_reread": ref_hf["reread"] if ref_hf else None})
        scores = {}
        for k, h in hyps.items():
            if lang == "ja":
                scores[k] = round(jacer.cer(refs, h, jacer.METRICS)["cer_strict"] * 100, 2)
            else:
                scores[k] = round(wer(refs, h) * 100, 2)
        summary[lang] = {"n": len(rows), "metric": "cer_strict" if lang == "ja" else "wer", "scores": scores,
                         "same_as_hf": same_hf, "auto_tags": tags,
                         "seconds_median": {k: round(float(np.median(v)), 4) for k, v in times.items() if v},
                         "chunk_max": round(float(max(times["chunk"])), 4)}
        print(lang, json.dumps(summary[lang], ensure_ascii=False), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with open(args.out / "outputs.jsonl", "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
