"""2つの書き起こし結果（haas_eval.py の <subset>.jsonl）を突き合わせる。

一致した件数、食い違った例、それぞれの jacer CER を出す。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--show", type=int, default=10)
    args = ap.parse_args()

    import jacer

    a, b = load(args.a), load(args.b)
    ids = [i for i in a if i in b]
    diff = [i for i in ids if a[i]["hypothesis"] != b[i]["hypothesis"]]
    print(f"{len(ids)} common, {len(ids) - len(diff)} identical, {len(diff)} differ")
    for name, run in (("A", a), ("B", b)):
        cer = jacer.cer([run[i]["reference"] for i in ids], [run[i]["hypothesis"] for i in ids],
                        jacer.METRICS)
        print(name, " ".join(f"{m} {v * 100:.2f}" for m, v in cer.items()))
    for i in diff[: args.show]:
        print(f"\n[{i}]\n  ref {a[i]['reference']}\n  A   {a[i]['hypothesis']}\n  B   {b[i]['hypothesis']}")


if __name__ == "__main__":
    main()
