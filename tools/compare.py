"""比較スクリプト（ステップ7）：書き起こし付きの同じ WAV を、組み合わせ（バックエンド × 実装 × モード ×
チャンク × 動作環境）ごとに実時間で流し、1つの表（CSV と Markdown）にまとめる。

- 組み合わせは YAML（例 configs/compare_mac.yaml）。1つずつ別のプロセスで jaen-live を動かすので、
  モデルは1つずつ読み込まれ、終われば解放される。
- 英語は WER（whisper-normalizer の EnglishTextNormalizer で正規化してから単語で数える）、
  日本語は CER（jacer の cer_strict）。どちらも、確定テキストをつないだものと、正解の発話をつないだものを比べる。
- 時間：途中結果の読み直し1回（native では push 1回）と、確定の読み直し1回の、中央値と最大。
  話し終わり→確定（間で区切れたフレーズだけ）の中央値と p95。ピークメモリ（プロセスの物理フットプリント）。
- 他の環境（Windows など）で作った CSV は --merge で1つの表にまとめられる。
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

COLUMNS = ["env", "backend", "impl", "precision", "mode", "chunk_ms", "device", "lang", "metric", "error",
           "pending_read_median", "pending_read_max", "settle_read_median", "settle_read_max",
           "settle_latency_median", "settle_latency_p95", "peak_memory_gb", "dropped_pending",
           "phrases", "name"]


def edit_distance(a: list, b: list) -> int:
    """レーベンシュタイン距離（行ごとに numpy で計算する）。"""
    prev = np.arange(len(b) + 1)
    idx = np.arange(len(b) + 1)
    bb = np.array(b, dtype=object)
    for i, x in enumerate(a, 1):
        cost = (bb != x).astype(int)
        tmp = np.empty_like(prev)
        tmp[0] = i
        tmp[1:] = np.minimum(prev[1:] + 1, prev[:-1] + cost)
        prev = np.minimum.accumulate(tmp - idx) + idx  # 挿入（同じ行の左から +1）を一度に反映する
    return int(prev[-1])


def score(lang: str, refs: list[str], hyps: list[str]) -> tuple[str, float]:
    if lang == "ja":
        import jacer

        return "cer", jacer.cer(["".join(refs)], ["".join(hyps)], jacer.METRICS)["cer_strict"] * 100
    from whisper_normalizer.english import EnglishTextNormalizer

    norm = EnglishTextNormalizer()
    r = norm(" ".join(refs)).split()
    h = norm(" ".join(hyps)).split()
    return "wer", edit_distance(r, h) / max(1, len(r)) * 100


def run_one(run: dict, wav: str, out: Path, extra: list[str]) -> None:
    cmd = [sys.executable, "-m", "jaen_live.cli", "--plain", "--input", wav,
           "--settled-out", str(out / f"{run['name']}.settled.jsonl"),
           "--metrics", str(out / f"{run['name']}.metrics.jsonl"), *map(str, run.get("args", [])), *extra]
    started = time.monotonic()
    with open(out / f"{run['name']}.log", "w") as log:
        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    print(f"  {run['name']}: exit {code}, {time.monotonic() - started:.0f}s", flush=True)


def summarize(run: dict, env: str, wav: str, out: Path) -> dict | None:
    metrics = out / f"{run['name']}.metrics.jsonl"
    settled = out / f"{run['name']}.settled.jsonl"
    if not metrics.exists() or not settled.exists():
        return None
    rows = [json.loads(l) for l in metrics.read_text(encoding="utf-8").splitlines() if l]
    phrases = [r for r in rows if r.get("type") == "metrics" and r.get("kind") == "phrase"]
    summary = next((r for r in rows if r.get("type") == "summary"), {})
    reads = [x for p in phrases for x in p.get("pending_reads", [])]
    settles = [p["settle_seconds"] for p in phrases if p.get("settle_seconds") is not None]
    latency = [p["settle_latency"] for p in phrases if p.get("by_pause") and p.get("settle_latency") is not None]
    reference = json.loads(Path(wav).with_suffix(".json").read_text(encoding="utf-8"))["segments"]
    refs = [s.get("raw") or s["text"] for s in reference if s["lang"] == run["lang"]]
    hyps = [json.loads(l)["text"] for l in settled.read_text(encoding="utf-8").splitlines() if l]
    metric, error = score(run["lang"], refs, hyps)
    r2 = lambda v: None if v is None else round(float(v), 3)  # noqa: E731
    return {
        "env": env, "backend": run["backend"], "impl": run["impl"], "precision": run.get("precision", ""),
        "mode": run["mode"],
        "chunk_ms": run.get("chunk_ms", ""), "device": run.get("device", ""), "lang": run["lang"],
        "metric": metric, "error": round(error, 2),
        "pending_read_median": r2(np.median(reads)) if reads else None, "pending_read_max": r2(max(reads)) if reads else None,
        "settle_read_median": r2(np.median(settles)) if settles else None,
        "settle_read_max": r2(max(settles)) if settles else None,
        "settle_latency_median": r2(np.median(latency)) if latency else None,
        "settle_latency_p95": r2(np.percentile(latency, 95)) if latency else None,
        "peak_memory_gb": summary.get("peak_memory_gb"), "dropped_pending": summary.get("dropped_pending"),
        "phrases": len(phrases), "name": run["name"],
    }


def _value(key: str, value: str):
    if value == "":
        return None
    if key in ("env", "backend", "impl", "precision", "mode", "device", "lang", "metric", "name", "chunk_ms"):
        return value
    return float(value)


def write_tables(rows: list[dict], out: Path) -> None:
    with open(out / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    head = ["環境", "モデル", "実装", "精度", "モード", "チャンク", "デバイス", "言語", "誤り率",
            "途中の読み 中央値/最大", "確定の読み 中央値/最大", "話し終わり→確定 中央値/p95", "ピークメモリ", "捨てた途中"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        pair = lambda a, b: f"{r[a]} / {r[b]}" if r[a] is not None else "-"  # noqa: E731
        lines.append("| " + " | ".join(map(str, [
            r["env"], r["backend"], r["impl"], r.get("precision") or "-", r["mode"], r["chunk_ms"] or "-",
            r["device"], r["lang"],
            f"{r['metric'].upper()} {r['error']:.2f}", pair("pending_read_median", "pending_read_max"),
            pair("settle_read_median", "settle_read_max"), pair("settle_latency_median", "settle_latency_p95"),
            f"{r['peak_memory_gb']} GB", r["dropped_pending"]])) + " |")
    (out / "compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", action="append", default=[], help="この名前の組み合わせだけ")
    ap.add_argument("--skip-existing", action="store_true", help="結果のある組み合わせは流し直さない")
    ap.add_argument("--table-only", action="store_true", help="流さずに表だけ作り直す")
    ap.add_argument("--merge", type=Path, nargs="*", default=[], help="他の環境の compare.csv も表に入れる")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="全部の組み合わせに足す jaen-live の引数")
    args = ap.parse_args()

    spec = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out = args.out / spec["env"]
    out.mkdir(parents=True, exist_ok=True)
    runs = [r for r in spec["runs"] if not args.only or r["name"] in args.only]
    if not args.table_only:
        for run in runs:
            if args.skip_existing and (out / f"{run['name']}.settled.jsonl").exists():
                continue
            run_one(run, spec["wavs"][run["lang"]], out, args.extra)
    rows = [r for run in spec["runs"] if (r := summarize(run, spec["env"], spec["wavs"][run["lang"]], out))]
    for path in args.merge:
        with open(path, encoding="utf-8") as f:
            rows += [{k: _value(k, v) for k, v in row.items()} for row in csv.DictReader(f)]
    write_tables(rows, args.out)
    print((args.out / "compare.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
