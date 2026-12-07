"""疑似ストリーミングの結果（jaen-live --settled-out の JSONL）を、テスト WAV の正解（make_stream_wav.py
の .json）と突き合わせる。

- 期待する区切り：0.7 秒以上の無音で区切れ、それより短い無音ではつながる。最大長を超える区間は
  どこかで切られる。確定したフレーズの境界が、期待する境界（無音の中）に入っているかを見る。
- 全体の CER：確定テキストをつないだものと、正解をつないだもの（日本語は jacer）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def expected_breaks(segments: list[dict], pause: float) -> list[tuple[float, float]]:
    """確定の境界が入るはずの無音区間（前の発話の終わり、次の発話の始まり）。"""
    return [(a["end"], b["start"]) for a, b in zip(segments, segments[1:]) if a["gap_after"] >= pause]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("reference", type=Path, help="make_stream_wav.py の .json")
    ap.add_argument("settled", type=Path, nargs="+", help="--settled-out の JSONL（複数なら並べて比べる）")
    ap.add_argument("--lang", default="ja")
    args = ap.parse_args()

    import jacer

    ref = json.loads(args.reference.read_text(encoding="utf-8"))
    segments = [s for s in ref["segments"]]
    breaks = expected_breaks(segments, ref.get("pause_rule_seconds", 0.7))
    reference_text = "".join(s["text"] for s in segments if s["lang"] == args.lang)
    for path in args.settled:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [r for r in rows if r.get("text")]
        # 次のフレーズの始まり（発話の始まり）が、期待する無音の中か次の発話の頭にあれば一致とみる
        starts = [b["start"] for b in rows[1:]]
        hit = sum(any(lo <= t <= hi + 0.3 for t in starts) for lo, hi in breaks)
        extra = len(starts) - hit
        hyp = "".join(r["text"] for r in rows)
        cer = jacer.cer([reference_text], [hyp], jacer.METRICS) if args.lang == "ja" else {}
        print(f"{path}: {len(rows)} phrases, expected breaks found {hit}/{len(breaks)}, "
              f"other breaks {extra}, " + " ".join(f"{k} {v * 100:.2f}" for k, v in cer.items()))


if __name__ == "__main__":
    main()
