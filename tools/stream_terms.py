"""確定テキスト（--settled-out の JSONL）に、語彙の語が正しく出たかを数える（ステップ4）。

正解はテスト音声の .json（make_stream_wav.py）の発話をつないだもの。語の数は、正解と出力のそれぞれで
数え、少ないほうを当たりとする（ストリームでは文の区切りが正解と揃わないため、文ごとには比べない）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from glossary_eval import norm  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("reference", type=Path)
    ap.add_argument("glossary", type=Path)
    ap.add_argument("settled", type=Path, nargs="+")
    args = ap.parse_args()

    import jacer
    import yaml

    terms = [t["ja"] for t in yaml.safe_load(args.glossary.read_text(encoding="utf-8"))["terms"]]
    ref = "".join(s["text"] for s in json.loads(args.reference.read_text(encoding="utf-8"))["segments"])
    r = norm(ref)
    for path in args.settled:
        hyp = "".join(json.loads(l)["text"] for l in path.read_text(encoding="utf-8").splitlines() if l)
        h = norm(hyp)
        present = hit = inserted = 0
        for t in terms:
            n = norm(t)
            a, b = r.count(n), h.count(n)
            present += a
            hit += min(a, b)
            inserted += max(0, b - a)
        cer = jacer.cer([ref], [hyp], jacer.METRICS)
        print(f"{path.name}: terms {hit}/{present}, inserted {inserted}, "
              f"cer_strict {cer['cer_strict'] * 100:.2f}")


if __name__ == "__main__":
    main()
