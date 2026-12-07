"""bench_reread.py の結果（JSON）を Markdown の表にし、Δ と最大長の組み合わせを提案する。

Δ の目安は依頼どおり Δ = max(0.25, 1.5 × t(最大長))。t は中央値と最大の両方で出す。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", type=Path, nargs="+")
    args = ap.parse_args()

    runs = [json.loads(p.read_text(encoding="utf-8")) for p in args.results]
    lengths = sorted({r["seconds"] for run in runs for r in run["results"]})
    print("| 構成 | モード | " + " | ".join(f"{L:g}秒" for L in lengths) + " |")
    print("|---|---|" + "---:|" * len(lengths))
    for run in runs:
        modes = dict.fromkeys(r["mode"] for r in run["results"])
        for mode in modes:
            cells = []
            for L in lengths:
                row = next((r for r in run["results"] if r["mode"] == mode and r["seconds"] == L), None)
                cells.append("–" if row is None else f"{row['median'] * 1000:.0f} ({row['max'] * 1000:.0f})")
            print(f"| {run['label']} | {mode} | " + " | ".join(cells) + " |")
    print("\n数値は1回の読み直しの時間（ms）。中央値（最大）。\n")

    print("| 構成 | モード | 最大長 | t 中央値 | t 最大 | Δ（中央値から） | Δ（最大から） |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for run in runs:
        for r in run["results"]:
            if r["mode"] not in ("plain", "vocab") or r["seconds"] < 8:
                continue
            delta_med = max(0.25, 1.5 * r["median"])
            delta_max = max(0.25, 1.5 * r["max"])
            print(f"| {run['label']} | {r['mode']} | {r['seconds']:g} | {r['median'] * 1000:.0f} | "
                  f"{r['max'] * 1000:.0f} | {delta_med * 1000:.0f} | {delta_max * 1000:.0f} |")


if __name__ == "__main__":
    main()
