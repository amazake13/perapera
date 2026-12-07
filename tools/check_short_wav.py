"""CI 用：確定テキスト（--settled-out の JSONL）を正解とつないで比べ、WER が上限を超えたら失敗にする。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare import score  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("settled", type=Path)
    ap.add_argument("reference", type=Path, help='{"text": [...]} の JSON')
    ap.add_argument("--lang", default="en")
    ap.add_argument("--max-wer", type=float, default=25.0)
    args = ap.parse_args()
    hyps = [json.loads(line)["text"] for line in args.settled.read_text(encoding="utf-8").splitlines() if line]
    refs = json.loads(args.reference.read_text(encoding="utf-8"))["text"]
    metric, error = score(args.lang, refs, hyps)
    print(f"{metric.upper()} {error:.2f}（上限 {args.max_wer}）")
    print("\n".join(hyps))
    if not hyps or error > args.max_wer:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
