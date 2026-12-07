"""パイプラインの確定（--settled-out の JSONL）の言語が正しいかを数え、言語ごとの誤り率も出す（ステップ5）。

正解の言語は、フレーズと重なりが最も長いテスト音声の発話の言語（make_stream_wav.py の .json）。
誤り率は、正解の言語ごとに確定テキストをつないで、正解（その言語の発話をつないだもの）と比べる：
日本語は CER（jacer の strict）、英語は WER（小文字にして句読点を除く）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nemotron_check import wer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("reference", type=Path)
    ap.add_argument("settled", type=Path, nargs="+")
    args = ap.parse_args()
    segments = json.loads(args.reference.read_text(encoding="utf-8"))["segments"]

    def nearest(r: dict) -> dict:
        return max(segments, key=lambda s: min(r["end"], s["end"]) - max(r["start"], s["start"]))

    for path in args.settled:
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]
        wrong = []
        for r in rows:
            best = nearest(r)
            if best["lang"] != r["lang"]:
                wrong.append((r, best["lang"]))
        scores = []
        for lang in ("ja", "en"):
            ref = [s.get("raw") or s["text"] for s in segments if s["lang"] == lang]
            hyp = [r["text"] for r in rows if nearest(r)["lang"] == lang]
            if not ref:
                continue
            if lang == "ja":
                import jacer
                scores.append(f"ja CER {jacer.cer([''.join(ref)], [''.join(hyp)], jacer.METRICS)['cer_strict'] * 100:.2f}")
            else:
                scores.append(f"en WER {wer([' '.join(ref)], [' '.join(hyp)]) * 100:.2f}")
        print(f"{path.name}: language errors {len(wrong)}/{len(rows)}, {', '.join(scores)}")
        for r, ref in wrong:
            print(f"   [{r['start']:.1f}-{r['end']:.1f}] ref {ref} got {r['lang']}: {r['text'][:50]}")


if __name__ == "__main__":
    main()
