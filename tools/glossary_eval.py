"""語彙のあり・なしで書き起こしを比べる（ステップ4）。

評価セット（build_fleurs.py の出力）の全件を、次の4通りで読む。エンコーダは1回だけ回す。
- none:          語彙なし
- post:          語彙なしの結果に、読みで照合する後処理（glossary/reading_match.py）
- boost@α:       Haas の boosting（NeMo の phrase boosting。2回デコード＋ガード）。--alpha で複数の強さを試す
                 --runtime onnx なら ONNX 版の Haas と、numpy で写したブースト（jaen_live/asr/boosting.py）
- boost@α+post:  boost の結果に後処理

出すもの：jacer の CER（全件と、語彙の語を含む文だけ）、語の再現率（正解にある語が出力にもある割合）、
語の誤挿入（正解にない語が出力に出た数）。
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import time

import soundfile as sf


def norm(text: str) -> str:
    """語の有無を見るための正規化：NFKC、小文字、空白・中黒・句読点を除く、ひらがな→カタカナ。"""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[\s・･、。，．,.!?！？「」『』()（）\-]", "", text)
    return "".join(chr(ord(c) + 0x60) if 0x3041 <= ord(c) <= 0x3096 else c for c in text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--subset", default="fleurs")
    ap.add_argument("--glossary", type=Path, required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--runtime", choices=["nemo", "onnx"], default="nemo")
    ap.add_argument("--model", help="onnx のモデルのフォルダ（省略時は設定の既定）")
    ap.add_argument("--quantization", default=None, help="onnx のエンコーダの版（省略で fp32、int8）")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--alpha", default=None,
                    help="boost の強さ。カンマ区切りで複数（例 1,2）。省略時は語彙ファイルの alpha")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import jacer

    from jaen_live.glossary.glossary import Glossary
    from jaen_live.glossary.vocabulary import Vocabulary
    from jaen_live.glossary.reading_match import ReadingMatcher

    glossary = Glossary.load(args.glossary)
    alphas = [float(a) for a in args.alpha.split(",")] if args.alpha else [glossary.alpha]
    vocabs = {a: Vocabulary(glossary.ja_vocabulary().words, alpha=a) for a in alphas}
    matcher = ReadingMatcher(glossary)
    rows = [json.loads(l) for l in (args.bench / f"{args.subset}.jsonl").read_text(encoding="utf-8").splitlines() if l]
    rows = rows[: args.limit] if args.limit else rows
    if args.runtime == "nemo":
        import torch
        from haas_asr import boosting

        from jaen_live.asr.nemo.haas import HaasNemo

        backend = HaasNemo(device=args.device, encoder_dtype="auto")
        backend.warm_up()
        boosting.enable(backend.model)
        decode = backend.model.decoding.rnnt_decoder_predictions_tensor

        def read_plain(audio):
            encoded, lengths, _ = backend.encode(audio)
            return decode(encoded, lengths)[0].text.strip(), (encoded, lengths)

        def read_boosted(ctx, vocab):
            return decode(*ctx, partial_hypotheses=backend.biasing_requests(vocab))[0].text.strip()

        context = torch.inference_mode
    else:
        import contextlib

        from jaen_live.asr import boosting
        from jaen_live.asr.onnx.transducer import HaasOnnx
        from jaen_live.config import DEFAULTS

        backend = HaasOnnx(args.model or DEFAULTS["onnx"]["haas"]["model"], quantization=args.quantization)
        backend.warm_up()

        def read_plain(audio):
            encoded = backend.encode(audio)[0]
            record = []
            return backend.tokenizer.decode_ids(backend.decode(encoded, record=record)).strip(), (encoded, record)

        def read_boosted(ctx, vocab):
            encoded, record = ctx
            return backend.tokenizer.decode_ids(backend.decode(encoded, backend.booster(vocab), replay=record)).strip()

        context = contextlib.nullcontext

    names = ["none", "post"]
    for a in alphas:
        names += [f"boost@{a:g}", f"boost@{a:g}+post"]
    outputs = {m: [] for m in names}
    has_speech = boosting.has_speech
    seconds = {"plain": 0.0, "boosted": 0.0}
    with context():
        for i, row in enumerate(rows):
            audio = sf.read(args.bench / row["audio"], dtype="float32")[0]
            t0 = time.perf_counter()
            plain, ctx = read_plain(audio)
            seconds["plain"] += time.perf_counter() - t0
            outputs["none"].append(plain)
            outputs["post"].append(matcher.apply(plain))
            for a, vocab in vocabs.items():
                t0 = time.perf_counter()
                boosted = read_boosted(ctx, vocab)
                seconds["boosted"] += time.perf_counter() - t0
                if boosted == plain or not has_speech(audio):
                    chosen = plain
                else:
                    chosen = boosting.guarded(plain, boosted, vocab)
                chosen = vocab.format(chosen)
                outputs[f"boost@{a:g}"].append(chosen)
                outputs[f"boost@{a:g}+post"].append(matcher.apply(chosen))
            if i % 100 == 0:
                print(f"  {i + 1}/{len(rows)}", flush=True)

    refs = [r["text"] for r in rows]
    terms = [(t.ja, norm(t.ja)) for t in glossary.terms]
    with_term = [i for i, ref in enumerate(refs) if any(n in norm(ref) for _, n in terms)]
    summary = {"samples": len(rows), "with_term": len(with_term), "terms": len(terms), "runtime": args.runtime,
               "quantization": args.quantization,
               "seconds": {k: round(v, 2) for k, v in seconds.items()}, "modes": {}}
    print(f"seconds: plain read (encode+decode) {seconds['plain']:.1f}, boosted decodes {seconds['boosted']:.1f}")
    for mode, hyps in outputs.items():
        cer_all = jacer.cer(refs, hyps, jacer.METRICS)
        cer_sub = jacer.cer([refs[i] for i in with_term], [hyps[i] for i in with_term], jacer.METRICS)
        present = hit = inserted = 0
        for ref, hyp in zip(refs, hyps):
            r, h = norm(ref), norm(hyp)
            for _, n in terms:
                if n in r:
                    present += 1
                    hit += n in h
                elif n in h:
                    inserted += 1
        summary["modes"][mode] = {
            "cer_all": {k: round(v * 100, 2) for k, v in cer_all.items()},
            "cer_with_term": {k: round(v * 100, 2) for k, v in cer_sub.items()},
            "term_recall": f"{hit}/{present}", "term_insertions": inserted,
        }
        print(f"{mode:14} all {cer_all['cer_strict'] * 100:.2f}  with-term "
              f"{cer_sub['cer_strict'] * 100:.2f}  recall {hit}/{present}  insertions {inserted}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with open(args.out / "outputs.jsonl", "w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            f.write(json.dumps({"id": row["id"], "reference": row["text"],
                                **{m: outputs[m][i] for m in outputs}}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
