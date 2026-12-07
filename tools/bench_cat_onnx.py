"""CAT-Translate の ONNX の速さ（CI の windows-cat.yml。Mac でも動く）：会話の 12 文（tools/check_cat_onnx.py と
同じ文）を1文ずつ訳し、読み込みの時間、1文の時間（prefill と生成）、生成の速さを出す。最初の1文は温めとして数えない。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jaen_live.mt.onnx_genai import GenaiClient  # noqa: E402
from jaen_live.mt.prompts import build_cat_prompt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_cat_onnx import SENTENCES  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="+", type=Path, help="書き出したフォルダ（genai_config.json のあるところ）")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    results = {}
    for path in args.models:
        client = GenaiClient(path, threads=args.threads)
        started = time.perf_counter()
        client.start()
        load = time.perf_counter() - started
        client.chat(build_cat_prompt(SENTENCES["ja"][0], "en"))  # 温め
        rows = []
        for src, target in (("ja", "en"), ("en", "ja")):
            for text in SENTENCES[src]:
                started = time.perf_counter()
                out, t = client.chat(build_cat_prompt(text, target))
                rows.append({"dir": f"{src}-{target}", "seconds": round(time.perf_counter() - started, 3),
                             "prompt_seconds": t["prompt_seconds"], "tokens": t["predicted_n"],
                             "predicted_seconds": t["predicted_seconds"], "out": out})
                print(json.dumps({"model": path.name, **rows[-1]}, ensure_ascii=False), flush=True)
        summary = {"load_seconds": round(load, 2),
                   "seconds_median": round(statistics.median(r["seconds"] for r in rows), 3),
                   "seconds_max": round(max(r["seconds"] for r in rows), 3),
                   "prompt_seconds_median": round(statistics.median(r["prompt_seconds"] for r in rows), 3),
                   "tokens_per_second": round(sum(r["tokens"] for r in rows)
                                              / sum(r["predicted_seconds"] for r in rows), 2)}
        print(json.dumps({"model": path.name, "summary": summary}), flush=True)
        results[path.name] = {"summary": summary, "rows": rows}
        client.stop()
    if args.out:
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
