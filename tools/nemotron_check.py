"""Nemotron（transformers）の reread と native を、FLEURS の発話で比べる（ステップ5）。

- reread：発話全体を1回で読む（自前の貪欲デコード）。--reference を付けると、transformers の
  generate の結果とトークン列が一致するかも確かめる。
- native：チャンクごとに push し、最後に finalize（chunk_ms ごと）。
出すもの：言語ごとの CER（ja、jacer）と WER（en、小文字化して句読点を除いた単語）、1発話の時間、
チャンク1つの処理時間、reread と native の文字列が一致した数。
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf


def words(text: str) -> list[str]:
    return re.sub(r"[^\w\s']", " ", text.lower()).split()


def wer(refs: list[str], hyps: list[str]) -> float:
    errors = total = 0
    for r, h in zip(refs, hyps):
        r, h = words(r), words(h)
        d = list(range(len(h) + 1))
        for i in range(1, len(r) + 1):
            prev, d[0] = d[0], i
            for j in range(1, len(h) + 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
        errors += d[len(h)]
        total += len(r)
    return errors / max(1, total)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", action="append", required=True, metavar="LANG=FILE.jsonl")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--chunks", default="560,320")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--language", default="fixed", choices=["fixed", "auto"])
    ap.add_argument("--reference", action="store_true", help="transformers の generate とも比べる")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import jacer
    import torch

    from jaen_live.asr.hf.nemotron import DEFAULT_MODEL, NemotronHF

    chunks = [int(c) for c in args.chunks.split(",")]
    first = NemotronHF(device=args.device, mode="native", chunk_ms=chunks[0], language=args.language)
    reference = None
    if args.reference:  # 比べる相手：transformers の generate（CPU、float32）
        from transformers import AutoModelForRNNT

        reference = AutoModelForRNNT.from_pretrained(DEFAULT_MODEL, dtype=torch.float32).eval()
    summary = {}
    rows_out = []
    for item in args.set:
        lang, _, path = item.partition("=")
        path = Path(path)
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l][: args.limit]
        refs, hyps = [], {"reread": []} | {f"native{c}": [] for c in chunks}
        times = {k: [] for k in hyps} | {"chunk": [], "audio": []}
        same = {c: 0 for c in chunks}
        ref_same = 0
        for row in rows:
            audio = sf.read(path.parent / row["audio"], dtype="float32")[0]
            refs.append(row.get("raw") or row["text"])
            times["audio"].append(audio.size / 16000)
            for c in chunks:  # 1つのモデルでチャンクの大きさだけ変える
                first.lookahead = {80: 0, 320: 3, 560: 6, 1120: 13}[c]
                first.processor.set_num_lookahead_tokens(first.lookahead)
                if c == chunks[0]:
                    r = first.transcribe(audio, lang)
                    hyps["reread"].append(r.text)
                    times["reread"].append(r.seconds)
                    if reference is not None:
                        locale = "auto" if args.language == "auto" else {"ja": "ja-JP", "en": "en-US"}[lang]
                        inputs = first.processor(audio, sampling_rate=16000, language=locale,
                                                 return_tensors="pt")
                        with torch.inference_mode():
                            out = reference.generate(**inputs, return_dict_in_generate=True)
                        ref_tokens = [int(t) for t in out.sequences[0]
                                      if int(t) not in (first.blank, reference.config.pad_token_id)]
                        ref_same += ref_tokens == r.detail["tokens"]
                step = first.chunk_samples
                started = time.perf_counter()
                for i in range(0, audio.size, step):
                    t = time.perf_counter()
                    first.push(audio[i : i + step], lang)
                    times["chunk"].append(time.perf_counter() - t)
                res = first.finalize()
                times[f"native{c}"].append(time.perf_counter() - started)
                hyps[f"native{c}"].append(res.text)
                same[c] += res.text == hyps["reread"][-1]
            rows_out.append({"lang": lang, "id": row["id"], "ref": refs[-1],
                             **{k: v[-1] for k, v in hyps.items()}})
        scores = {}
        for k, h in hyps.items():
            if lang == "ja":
                scores[k] = round(jacer.cer(refs, h, jacer.METRICS)["cer_strict"] * 100, 2)
            else:
                scores[k] = round(wer(refs, h) * 100, 2)
        summary[lang] = {
            "n": len(rows), "metric": "cer_strict" if lang == "ja" else "wer", "scores": scores,
            "same_as_reread": same, "reference_same": ref_same if args.reference else None,
            "seconds_median": {k: round(float(np.median(v)), 3) for k, v in times.items() if v},
        }
        print(lang, json.dumps(summary[lang], ensure_ascii=False), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with open(args.out / "outputs.jsonl", "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
