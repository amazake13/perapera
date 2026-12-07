"""FLEURS（CC-BY-4.0）の評価用セットを作る。

- `--bench-samples` を渡すと、asr-ja-bench v1.1 の FLEURS サブセット（ja_jp test 650 件）を
  その samples.jsonl の順で作り、本文を同じ sha256 で照合する（asr-ja-bench の rebuild.py の
  FLEURS 部分と同じ処理。google/fleurs の同じリビジョンを読む）。
- 渡さなければ、指定した言語・split の全件を作る（英語のテスト用など）。

出力: <out>/<name>.jsonl {"id", "audio", "text", "duration", "raw", "sent_id"} と <out>/audio/<name>/<id>.flac
（16 kHz mono 16-bit。Haas の評価スクリプトと同じ形）。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

import soundfile as sf
from huggingface_hub import hf_hub_download

REPO = "google/fleurs"
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"  # asr-ja-bench v1.1 が固定している版
SAMPLE_RATE = 16000


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def apply_patch(text: str, patch: list | None) -> str:
    """asr-ja-bench の修正 [[start, end, replacement], ...]（文字位置、昇順）を後ろから当てる。"""
    for start, end, replacement in reversed(patch or []):
        text = text[:start] + replacement + text[end:]
    return text


def read_split(config: str, split: str) -> tuple[dict[str, dict], dict[str, bytes]]:
    tsv = hf_hub_download(REPO, f"data/{config}/{split}.tsv", repo_type="dataset",
                          revision=REVISION)
    texts = {}
    with open(tsv, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            # 列: 文の id（言語をまたいで同じ文に同じ id）, ファイル名, 原文, 正規化した書き起こし, ...
            texts[row[1].removesuffix(".wav")] = {"text": row[3], "raw": row[2], "sent_id": row[0]}
    tar = hf_hub_download(REPO, f"data/{config}/audio/{split}.tar.gz", repo_type="dataset",
                          revision=REVISION)
    audio = {}
    with tarfile.open(tar) as tf:
        for member in tf:
            if member.isfile() and member.name.endswith(".wav"):
                uid = member.name.rsplit("/", 1)[-1].removesuffix(".wav")
                audio[uid] = tf.extractfile(member).read()
    return texts, audio


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="ja_jp")
    ap.add_argument("--split", default="test")
    ap.add_argument("--bench-samples", type=Path, help="asr-ja-bench の data/fleurs/samples.jsonl")
    ap.add_argument("--name", default="fleurs")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    texts, audio = read_split(args.config, args.split)
    if args.bench_samples:
        samples = [json.loads(line) for line in args.bench_samples.read_text(encoding="utf-8").splitlines() if line]
    else:
        samples = [{"id": uid} for uid in sorted(texts) if uid in audio]

    (args.out / "audio" / args.name).mkdir(parents=True, exist_ok=True)
    rows, problems = [], []
    for s in samples:
        uid = s["id"]
        if uid not in texts or uid not in audio:
            problems.append(f"{uid}: not found upstream")
            continue
        text, extra = texts[uid]["text"], {k: texts[uid][k] for k in ("raw", "sent_id")}
        if "text_sha256" in s:
            if sha256(text) != s["upstream_sha256"]:
                problems.append(f"{uid}: upstream transcript differs from the benchmark's")
                continue
            text = apply_patch(text, s.get("patch"))
            if sha256(text) != s["text_sha256"]:
                problems.append(f"{uid}: corrected transcript fails its hash")
                continue
        x, rate = sf.read(io.BytesIO(audio[uid]), dtype="float32")
        if rate != SAMPLE_RATE or x.ndim != 1:
            problems.append(f"{uid}: {rate} Hz, {x.ndim} dims (expected 16 kHz mono)")
            continue
        rel = f"audio/{args.name}/{uid}.flac"
        sf.write(args.out / rel, x, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
        rows.append({"id": uid, "audio": rel, "text": text,
                     "duration": round(len(x) / SAMPLE_RATE, 4), **extra})

    with open(args.out / f"{args.name}.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    for p in problems[:10]:
        print("  ", p)
    print(f"{args.name}: {len(rows)}/{len(samples)} samples"
          + (f", {len(problems)} problems" if problems else ", all verified"))


if __name__ == "__main__":
    main()
