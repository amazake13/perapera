"""疑似ストリーミングのテスト用に、FLEURS の発話をつないだ長い WAV を作る。

各発話の前後の発話でない部分を Silero VAD で削ってから、決めた長さの無音をはさんでつなぐ。
- 0.7 秒より長い無音: そこで確定するはず
- 0.7 秒より短い無音: 前の発話とつながって1フレーズになるはず
- 短い無音でつないだ 14 秒を超える区間: 最大長で切られるはず
--noise-snr を付けると、定常ノイズ（ピンクノイズ）を足した版も作る。

出力: <out>.wav（16 kHz mono 16-bit）と <out>.json（発話ごとの位置・言語・書き起こし・訳の対応）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from jaen_live.config import MODELS_DIR

SAMPLE_RATE = 16000


def trim(x: np.ndarray, vad_path: str, margin: float = 0.1) -> np.ndarray:
    """前後の発話でない部分を、Silero VAD（確率 0.5 以上の窓を発話とする）で削り、margin 秒だけ残す。
    FLEURS の録音は前後に 1〜2 秒の雑音が入っていることが多く、音量では発話と区別できない。"""
    from jaen_live.audio.vad import WINDOW, SileroVAD

    vad = SileroVAD(vad_path)
    probs = np.array([vad(x[i : i + WINDOW]) for i in range(0, x.size - WINDOW + 1, WINDOW)])
    speech = np.flatnonzero(probs >= 0.5)
    if speech.size == 0:
        return x
    pad = int(margin * SAMPLE_RATE)
    return x[max(0, speech[0] * WINDOW - pad) : min(x.size, (speech[-1] + 1) * WINDOW + pad)]


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(spectrum.size)
    spectrum[1:] /= np.sqrt(f[1:])
    noise = np.fft.irfft(spectrum, n)
    return (noise / np.sqrt(np.mean(noise**2))).astype(np.float32)


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", action="append", required=True, metavar="LANG=DIR/NAME.jsonl",
                    help="発話の一覧（build_fleurs.py の出力）。言語ごとに1つ。例: ja=/data/fleurs_ja_dev.jsonl")
    ap.add_argument("--pattern", default="ja",
                    help="言語の並び（例 'ja' は日本語だけ、'ja,en' は交互）")
    ap.add_argument("--count", type=int, default=24, help="発話の数")
    ap.add_argument("--gaps", default="1.2,0.4,1.5,0.9,0.5,2.0",
                    help="発話の間の無音（秒）。この並びを繰り返す")
    ap.add_argument("--long-run", type=int, default=3,
                    help="0.2 秒の間で続けてつなぐ発話の数（最大長で切られる区間を作る。0 で作らない）")
    ap.add_argument("--long-run-at", type=int, default=6, help="その区間を何番目の発話から始めるか")
    ap.add_argument("--min-dur", type=float, default=2.0)
    ap.add_argument("--max-dur", type=float, default=12.0)
    ap.add_argument("--pair", action="append", default=[], metavar="LANG=FILE.jsonl",
                    help="LANG の発話の訳の正解を取る相手言語の一覧（同じ sent_id の原文を使う）")
    ap.add_argument("--noise-snr", type=float, help="ピンクノイズを足した版も作る（dB）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--glossary", type=Path,
                    help="この語彙ファイルの語（ja）を含む発話だけを使う（ステップ4のテスト音声）")
    ap.add_argument("--vad-model", default=f"{MODELS_DIR}/silero-vad/silero_vad.onnx")
    ap.add_argument("--out", type=Path, required=True, help="拡張子なしの出力パス")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    sets = {}
    for item in args.set:
        lang, _, path = item.partition("=")
        rows = [r for r in load_rows(Path(path)) if args.min_dur <= r["duration"] <= args.max_dur]
        if args.glossary:
            import yaml

            terms = [t["ja"].replace("・", "") for t in
                     yaml.safe_load(args.glossary.read_text(encoding="utf-8"))["terms"]]
            rows = [r for r in rows if any(t in r["text"].replace(" ", "") for t in terms)]
        rng.shuffle(rows)
        sets[lang] = (Path(path).parent, rows)
    pairs: dict[str, dict] = {}
    for item in args.pair:
        lang, _, path = item.partition("=")
        for r in load_rows(Path(path)):
            pairs.setdefault(lang, {}).setdefault(r["sent_id"], r.get("raw") or r["text"])
    pattern = args.pattern.split(",")
    gaps = [float(g) for g in args.gaps.split(",")]

    pieces, segments, cursor = [np.zeros(int(0.5 * SAMPLE_RATE), np.float32)], [], 0.5
    used = {lang: 0 for lang in sets}
    for i in range(args.count):
        lang = pattern[i % len(pattern)]
        root, rows = sets[lang]
        row = rows[used[lang] % len(rows)]
        used[lang] += 1
        x = trim(sf.read(root / row["audio"], dtype="float32")[0], args.vad_model)
        in_run = args.long_run and args.long_run_at <= i < args.long_run_at + args.long_run - 1
        gap = 0.2 if in_run else gaps[i % len(gaps)]
        segments.append({"index": i, "lang": lang, "id": row["id"], "sent_id": row.get("sent_id"),
                         "start": round(cursor, 3), "end": round(cursor + x.size / SAMPLE_RATE, 3),
                         "text": row["text"], "raw": row.get("raw"), "gap_after": gap,
                         "translation": pairs.get(lang, {}).get(row.get("sent_id"))})
        pieces += [x, np.zeros(int(gap * SAMPLE_RATE), np.float32)]
        cursor += x.size / SAMPLE_RATE + gap
    audio = np.concatenate(pieces)
    peak = float(np.max(np.abs(audio)))
    if peak > 0.99:
        audio *= 0.99 / peak

    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"sample_rate": SAMPLE_RATE, "duration": round(audio.size / SAMPLE_RATE, 3),
            "source": "FLEURS (CC-BY-4.0), google/fleurs", "pause_rule_seconds": 0.7,
            "segments": segments}
    sf.write(args.out.with_suffix(".wav"), audio, SAMPLE_RATE, subtype="PCM_16")
    args.out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{args.out.with_suffix('.wav')}: {meta['duration']:.1f}s, {len(segments)} utterances")
    if args.noise_snr is not None:
        speech = np.concatenate([audio[int(s['start'] * SAMPLE_RATE) : int(s['end'] * SAMPLE_RATE)]
                                 for s in segments])
        level = np.sqrt(np.mean(speech**2)) / 10 ** (args.noise_snr / 20)
        noisy = audio + level * pink_noise(audio.size, rng)
        noisy *= min(1.0, 0.99 / float(np.max(np.abs(noisy))))
        path = args.out.with_name(args.out.name + f"_noise{args.noise_snr:g}db")
        sf.write(path.with_suffix(".wav"), noisy, SAMPLE_RATE, subtype="PCM_16")
        path.with_suffix(".json").write_text(json.dumps({**meta, "noise": f"pink, SNR {args.noise_snr} dB"},
                                                        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{path.with_suffix('.wav')}: noise level RMS {level:.4f} ({20 * np.log10(level):.1f} dBFS)")


if __name__ == "__main__":
    main()
