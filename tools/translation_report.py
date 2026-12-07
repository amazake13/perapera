"""--metrics の JSONL から、翻訳の遅延（方向別・保留の有無別）と訳文の例をまとめる（ステップ6）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def stats(values: list[float]) -> str:
    if not values:
        return "-"
    return f"{np.median(values):.3f} / {np.percentile(values, 95):.3f} (n={len(values)})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("metrics", type=Path, nargs="+")
    ap.add_argument("--examples", type=int, default=6)
    args = ap.parse_args()
    for path in args.metrics:
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]
        tr = {r["sentence_id"]: r for r in rows if r.get("type") == "translation"}
        ms = [r for r in rows if r.get("type") == "metrics" and r.get("kind") == "translation"]
        phrases = [r for r in rows if r.get("type") == "metrics" and r.get("kind") == "phrase"]
        print(f"== {path.name}: {len(ms)} sentences from {len(phrases)} phrases")
        groups = {"all": ms}
        for lang in ("ja", "en"):
            groups[f"{lang}→"] = [m for m in ms if m["src_lang"] == lang]
        groups["complete"] = [m for m in ms if not m["held"]]
        groups["held"] = [m for m in ms if m["held"]]
        for name, g in groups.items():
            print(f"  {name:9} latency {stats([m['translation_latency'] for m in g])}  "
                  f"request {stats([m['translation_seconds'] for m in g])}  "
                  f"queue {stats([m['translation_queue_wait'] for m in g])}  "
                  f"speech→tr {stats([m['speech_to_translation'] for m in g if m.get('speech_to_translation') is not None])}")
        errors = [m for m in ms if m.get("error")]
        cache = [m["cache_n"] / max(1, m["cache_n"] + m["prompt_n"]) for m in ms if m.get("prompt_n") is not None]
        print(f"  errors {len(errors)}, prompt cache hit ratio median {np.median(cache) if cache else 0:.2f}, "
              f"output tokens median {np.median([m['predicted_n'] for m in ms if m.get('predicted_n')]):.0f}")
        for m in ms[: args.examples]:
            t = tr.get(m["sentence_id"], {})
            print(f"   [{m['src_lang']}{' held' if m['held'] else ''}] {t.get('src', '')[:70]}\n      → {t.get('tgt', '')[:90]}")


if __name__ == "__main__":
    main()
