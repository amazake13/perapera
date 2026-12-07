"""言語判定の誤り率を測る（ステップ5）。

日英が交互に話されるテスト音声（make_stream_wav.py の出力）を、実際と同じ設定でフレーズに区切り、
各フレーズの正解の言語（重なりが最も長い発話の言語）と、次の判定を比べる。
- ecapa@1s：フレーズの発話（VAD の判定）が 1 秒たまった所までの音声で ECAPA（ja / en の2択）。
  パイプラインと同じ方法
- ecapa@all：フレーズ全体で ECAPA
- tag@1s / tag@all：Nemotron を auto で読み、出力末尾のタグ（タグが出なければ「なし」）
発話が 1 秒に満たないフレーズは、パイプラインと同じく直前のフレーズの判定を引き継ぐ（@1s のとき）。

--utterances を付けると、FLEURS の発話を1つずつ（区切らずに）判定した誤り率も出す。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000


def phrases_of(audio: np.ndarray, config: dict, head: int):
    """フレーズと、発話が head サンプルたまった時点のフレーズの長さ（たまらなければ None）の組。"""
    from jaen_live.audio.segmenter import PhraseSegmenter, SegmenterConfig
    from jaen_live.core.app import make_gate

    audio = np.concatenate([audio, np.zeros(SR, np.float32)])
    seg = PhraseSegmenter(make_gate(config), SegmenterConfig(**config["segmenter"]))
    out, marks = [], {}
    for i in range(0, audio.size, 320):
        out += seg.push(audio[i : i + 320])
        if seg.open and seg.speech >= head and seg.start not in marks:
            marks[seg.start] = seg.audio.size
    if (last := seg.flush()) is not None:
        out.append(last)
    return [(p, marks.get(p.start)) for p in out]


def reference_lang(phrase, segments) -> str | None:
    a, b = phrase.start / SR, phrase.end / SR
    best = max(segments, key=lambda s: min(b, s["end"]) - max(a, s["start"]))
    return best["lang"] if min(b, best["end"]) - max(a, best["start"]) > 0 else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wav", type=Path, required=True)
    ap.add_argument("--utterances", action="append", default=[], metavar="LANG=FILE.jsonl",
                    help="FLEURS の発話を1つずつ判定する（例 ja=.../fleurs_ja_jp_dev.jsonl）")
    ap.add_argument("--limit", type=int, help="--utterances の各言語の件数")
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from jaen_live.asr.hf.nemotron import NemotronHF
    from jaen_live.config import DEFAULTS, resolve_device
    from jaen_live.lid.ecapa import EcapaLID

    config = DEFAULTS
    ecapa = EcapaLID()
    nemotron = NemotronHF(device=resolve_device("auto"), language="auto")
    head = int(args.seconds * SR)

    def judge(audio: np.ndarray, cut: int | None, head_audio: np.ndarray | None = None) -> dict:
        """@1s は head_audio（フレーズの音声。省略時は audio）の頭 cut サンプル、@all は audio 全体。"""
        head_audio = audio if head_audio is None else head_audio
        e1, d1 = ecapa(head_audio[:cut]) if cut else (None, {})
        ea, _ = ecapa(audio)
        t1 = nemotron.transcribe(head_audio[:cut]) if cut else None
        ta = nemotron.transcribe(audio)
        return {"ecapa@1s": e1, "ecapa@all": ea, "tag@1s": t1.lang if t1 else None, "tag@all": ta.lang,
                "ecapa_scores@1s": d1.get("scores"), "head_seconds": round(cut / SR, 2) if cut else None,
                "text@1s": t1.text if t1 else None, "text": ta.text}

    meta = json.loads(args.wav.with_suffix(".json").read_text(encoding="utf-8"))
    rows = []
    previous = {"ecapa@1s": "ja", "tag@1s": "ja", "tag@all": "ja"}  # パイプラインの既定 lang と同じ
    stream = sf.read(args.wav, dtype="float32")[0]
    for i, (p, cut) in enumerate(phrases_of(stream, config, head)):
        r = judge(p.audio, cut)
        for key in previous:  # 1 秒に満たない（または判定が出ない）ときは直前の判定を引き継ぐ
            r[key + "_used"] = r[key] if r[key] in ("ja", "en") else previous[key]
            previous[key] = r[key + "_used"]
        rows.append({"phrase": i, "start": round(p.start / SR, 2), "end": round(p.end / SR, 2),
                     "ref": reference_lang(p, meta["segments"]), "seconds": round(p.audio.size / SR, 2),
                     **r})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    summary = {"wav": str(args.wav), "phrases": len(rows), "stream": {}}
    for key in ("ecapa@1s_used", "ecapa@all", "tag@1s_used", "tag@all", "tag@all_used"):
        wrong = [r for r in rows if r[key] != r["ref"]]
        missing = sum(r[key.removesuffix("_used")] is None for r in rows)
        summary["stream"][key] = {"errors": len(wrong), "total": len(rows), "no_result": missing,
                                  "rate": round(len(wrong) / max(1, len(rows)), 3),
                                  "phrases": [r["phrase"] for r in wrong]}
        print(f"{key:15} {len(wrong)}/{len(rows)}  (判定なし {missing})")

    if args.utterances:
        utt = {}
        for item in args.utterances:
            lang, _, path = item.partition("=")
            path = Path(path)
            items = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l][: args.limit]
            counts = {k: 0 for k in ("ecapa@1s", "ecapa@all", "tag@1s", "tag@all")}
            missing = {k: 0 for k in counts}
            examples = []
            for row in items:
                audio = sf.read(path.parent / row["audio"], dtype="float32")[0]
                found = phrases_of(audio, config, head)
                r = judge(audio, found[0][1] if found else None, found[0][0].audio if found else None)
                for k in counts:
                    missing[k] += r[k] is None
                    if r[k] != lang:
                        counts[k] += 1
                        if len(examples) < 20:
                            examples.append({"id": row["id"], "kind": k, "got": r[k], "text": r["text"]})
            utt[lang] = {"total": len(items), "errors": counts, "no_result": missing, "examples": examples}
            print(lang, len(items), "errors", counts, "no result", missing)
        summary["utterances"] = utt

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with open(args.out / "phrases.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
