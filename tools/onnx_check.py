"""ONNX 実装の確認（ステップ8）：評価セットの全件で、nemo 実装（CPU、float32）と ONNX 実装の
トークン列を比べ、CER/WER と速度を出す。

- nemo：jaen_live の HaasNemo / ParakeetNemo（device=cpu、float32。アプリと同じ経路）
- onnx：OnnxTransducer の float32 版と、エンコーダ INT8 版（--int8）
- トークン列が nemo と違う件は、最初にずれる位置と、原因の切り分けを書く：
  - mel：numpy の前処理と nemo の前処理の差の最大値
  - nemo の mel を ONNX のエンコーダに入れると一致するか（一致すれば原因は前処理）
  - nemo のエンコーダ出力を ONNX のデコーダに入れると一致するか（一致すれば原因はエンコーダ）
  - ずれた位置での ONNX の joint の1位と2位の差（小さければ丸めの差でひっくり返ったもの）

使い方：
  uv run --extra nemo --extra eval python tools/onnx_check.py --model haas \
      --onnx "$MODELS/haas/Haas-ja-v1.0-onnx" --bench "$DATA/asr-ja-bench-v1.1/fleurs.jsonl" --int8 --out runs/step8/haas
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

from compare import score  # noqa: E402

from jaen_live.asr.onnx.tdt import greedy_tdt  # noqa: E402
from jaen_live.asr.onnx.transducer import HaasOnnx, ParakeetOnnx  # noqa: E402

LANG = {"haas": "ja", "parakeet": "en"}


def margin_at(dj, encoded: np.ndarray, position: int, blank: int, durations, max_symbols: int) -> dict:
    """ONNX のデコードを position 番目のトークンを出す直前まで進め、その判定での1位と2位の差を返す。"""
    state, last, t, at_t, emitted = dj.initial_state(), blank, 0, 0, 0
    while t < len(encoded):
        logits, new_state = dj(encoded[t], last, state)
        scores = logits[: blank + 1]
        label = int(np.argmax(scores))
        if emitted == position:
            top = np.sort(scores)[-2:]
            return {"frame": t, "top1": int(label), "margin": float(top[1] - top[0])}
        step = durations[int(np.argmax(logits[blank + 1:]))]
        if label == blank:
            t, at_t = t + max(step, 1), 0
            continue
        emitted += 1
        last, state = label, new_state
        if step > 0:
            t, at_t = t + step, 0
        else:
            at_t += 1
            if at_t >= max_symbols:
                t, at_t = t + 1, 0
    return {"frame": t, "top1": None, "margin": None}


def diagnose(nemo, onnx, audio: np.ndarray, ref_tokens: list[int], onnx_tokens: list[int]) -> dict:
    import torch

    first = next((i for i, (a, b) in enumerate(zip(ref_tokens, onnx_tokens)) if a != b),
                 min(len(ref_tokens), len(onnx_tokens)))
    with torch.inference_mode():
        signal = torch.from_numpy(audio)[None]
        mel_t, mel_len = nemo.model.preprocessor(input_signal=signal, length=torch.tensor([audio.size]))
        enc_t, enc_len = nemo.model.encoder(audio_signal=mel_t, length=mel_len)
    mel_np, length = onnx.mel(audio)
    mel_t = mel_t.numpy()
    out = {"first_diff": first, "nemo_token": ref_tokens[first] if first < len(ref_tokens) else None,
           "onnx_token": onnx_tokens[first] if first < len(onnx_tokens) else None,
           "mel_shape_equal": mel_t.shape == mel_np.shape and int(mel_len[0]) == length}
    if out["mel_shape_equal"]:
        out["mel_max_diff"] = float(np.abs(mel_t - mel_np).max())
    enc_nemo = enc_t[0, :, : int(enc_len[0])].numpy().T
    run = lambda mel: onnx.encoder.run(["outputs", "encoded_lengths"],  # noqa: E731
                                       {"audio_signal": mel, "length": np.array([int(mel_len[0])], np.int64)})
    enc_o, enc_o_len = run(mel_t)
    enc_onnx_nemo_mel = enc_o[0, :, : int(enc_o_len[0])].T
    out["encoder_max_diff_same_mel"] = float(np.abs(enc_onnx_nemo_mel - enc_nemo).max())
    decode = lambda enc: greedy_tdt(onnx.decoder_joint, enc, onnx.blank, onnx.durations, onnx.max_symbols)[0]  # noqa: E731
    out["match_with_nemo_mel"] = decode(enc_onnx_nemo_mel) == ref_tokens
    out["match_with_nemo_encoder"] = decode(enc_nemo) == ref_tokens
    encoded, _ = onnx.encode(audio)
    out["onnx_margin"] = margin_at(onnx.decoder_joint, encoded, first, onnx.blank, onnx.durations,
                                   onnx.max_symbols or 10 ** 9)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=["haas", "parakeet"], required=True)
    ap.add_argument("--onnx", type=Path, required=True, help="ONNX のフォルダ")
    ap.add_argument("--bench", type=Path, required=True, help="{audio, text[, raw]} の jsonl")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--int8", action="store_true", help="エンコーダ INT8 版も比べる")
    ap.add_argument("--no-nemo", action="store_true", help="nemo を読まない（ONNX だけの CER/WER と速度）")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    lang = LANG[args.model]
    rows = [json.loads(line) for line in args.bench.read_text(encoding="utf-8").splitlines() if line][: args.limit]

    nemo = None
    if not args.no_nemo:
        import torch

        torch.set_grad_enabled(False)
        from jaen_live.asr.nemo.haas import HaasNemo
        from jaen_live.asr.nemo.parakeet import ParakeetNemo
        from jaen_live.config import DEFAULTS

        cls = HaasNemo if args.model == "haas" else ParakeetNemo
        nemo = cls(DEFAULTS["asr"][args.model]["model"], device="cpu", dtype="float32", threads=args.threads)
        nemo.warm_up()
    onnx_cls = HaasOnnx if args.model == "haas" else ParakeetOnnx
    variants = {"onnx-fp32": onnx_cls(args.onnx, threads=args.threads)}
    if args.int8:
        variants["onnx-int8"] = onnx_cls(args.onnx, quantization="int8", threads=args.threads)
    for v in variants.values():
        v.warm_up()

    args.out.mkdir(parents=True, exist_ok=True)
    names = (["nemo"] if nemo else []) + list(variants)
    hyps = {n: [] for n in names}
    seconds = {n: [] for n in names}
    mismatches = {n: [] for n in variants}
    total_audio = 0.0
    with open(args.out / "items.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            audio = sf.read(args.bench.parent / r["audio"], dtype="float32")[0]
            total_audio += audio.size / 16000
            item = {"id": r["id"]}
            results = {}
            if nemo:
                results["nemo"] = nemo.transcribe(audio)
            for n, v in variants.items():
                results[n] = v.transcribe(audio)
            for n, res in results.items():
                hyps[n].append(res.text)
                seconds[n].append(res.seconds)
                item[n] = {"text": res.text, "seconds": round(res.seconds, 4), "tokens": res.detail["tokens"]}
            if nemo:
                ref_tokens = results["nemo"].detail["tokens"]
                for n in variants:
                    same = results[n].detail["tokens"] == ref_tokens
                    item[n]["same_tokens"] = same
                    if not same:
                        mismatches[n].append(r["id"])
                        if n == "onnx-fp32":
                            item[n]["diagnosis"] = diagnose(nemo, variants[n], audio, ref_tokens,
                                                            results[n].detail["tokens"])
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(rows)} mismatch " + ", ".join(f"{n} {len(m)}" for n, m in mismatches.items()),
                      flush=True)

    refs = [r.get("raw") or r["text"] for r in rows] if lang == "en" else [r["text"] for r in rows]
    summary = {"model": args.model, "items": len(rows), "audio_seconds": round(total_audio, 1)}
    for n in names:
        metric, error = score(lang, refs, hyps[n]) if lang == "en" else _cer(refs, hyps[n])
        summary[n] = {metric: round(error, 2), "rtf": round(sum(seconds[n]) / total_audio, 4),
                      "median_seconds": round(float(np.median(seconds[n])), 4),
                      "max_seconds": round(float(max(seconds[n])), 4)}
        if n in mismatches:
            summary[n]["token_mismatches"] = len(mismatches[n])
            summary[n]["text_mismatches"] = sum(a != b for a, b in zip(hyps["nemo"], hyps[n])) if nemo else None
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


def _cer(refs: list[str], hyps: list[str]) -> tuple[str, float]:
    """日本語は文ごとの jacer（haas_eval.py と同じく、全件をまとめて cer_strict）。"""
    import jacer

    return "cer", jacer.cer(refs, hyps, jacer.METRICS)["cer_strict"] * 100


if __name__ == "__main__":
    main()
