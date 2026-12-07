"""ECAPA の言語判定（lid/ecapa.py）の埋め込み＋分類器を ONNX に書き出し、Fbank の定数とラベルを保存する（ステップ8）。

書き出したあと、--check の音声で torch 版（EcapaLID）と ONNX 版（EcapaOnnxLID）の ja / en の
スコアを比べる。

  uv run --extra nemo --extra lid python tools/export_ecapa_onnx.py \
      --out "$MODELS/ecapa/lang-id-voxlingua107-ecapa-onnx" --check "$DATA/fleurs/fleurs_ja_jp_dev.jsonl"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jaen_live.lid.ecapa import DEFAULT_MODEL, EcapaLID  # noqa: E402


class Head(torch.nn.Module):
    """feats [1, T, 60] → 107 言語の対数事後確率 [1, 107]（lens は全長 = 1）。"""

    def __init__(self, lid: EcapaLID):
        super().__init__()
        self.embedding, self.classifier = lid.embedding, lid.classifier

    def forward(self, feats):
        lens = torch.ones(feats.shape[0], device=feats.device)
        return self.classifier(self.embedding(feats, lens)).reshape(feats.shape[0], -1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", type=Path, action="append", default=[], help="{audio} の jsonl（各 --limit 件）")
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lid = EcapaLID(args.model)

    stft, fb = lid.features.compute_STFT, lid.features.compute_fbanks
    fb.log_mel = False  # 単位行列を通して、三角フィルタの行列だけを取り出す
    with torch.no_grad():
        n_freq = stft.n_fft // 2 + 1
        matrix = fb(torch.eye(n_freq)[None])[0].numpy()
    fb.log_mel = True
    np.savez(args.out / "fbank.npz", window=stft.window.numpy(), matrix=matrix, n_fft=stft.n_fft,
             hop_length=stft.hop_length, amin=fb.amin, top_db=fb.top_db, multiplier=fb.multiplier)
    if fb.db_multiplier != 0 or stft.normalized_stft or not stft.center or stft.pad_mode != "constant":
        raise SystemExit("この Fbank の設定は ecapa_onnx.py が対応していない")
    labels = {}
    for line in (Path(args.model) / "label_encoder.txt").read_text(encoding="utf-8").splitlines():
        if "=>" in line and line.startswith("'"):
            label, index = line.rsplit("=>", 1)
            label = label.strip().strip("'")
            if label != "starting_index":  # label_encoder.txt の設定行で、言語ではない
                labels[label.split(":")[0]] = int(index)
    (args.out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    head = Head(lid).eval()
    example = torch.randn(1, 200, 60)
    torch.onnx.export(head, (example,), str(args.out / "ecapa.onnx"), dynamo=False, opset_version=17,
                      input_names=["feats"], output_names=["logp"], dynamic_axes={"feats": {1: "time"}})
    print("exported", (args.out / "ecapa.onnx").stat().st_size / 1e6, "MB")

    from jaen_live.lid.ecapa_onnx import EcapaOnnxLID

    onnx = EcapaOnnxLID(args.out)
    feat_diff, score_diff, same, total = 0.0, 0.0, 0, 0
    for path in args.check:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line][: args.limit]
        for r in rows:
            audio = sf.read(path.parent / r["audio"], dtype="float32")[0]
            for seconds in (1.0, None):  # パイプラインは 1 秒で判定する（lid_seconds）
                clip = audio[: int(seconds * 16000)] if seconds else audio
                with torch.no_grad():
                    wav = torch.from_numpy(clip)[None]
                    ref_feats = lid.norm(lid.features(wav), torch.ones(1)).numpy()
                feat_diff = max(feat_diff, float(np.abs(ref_feats - onnx.features(clip)).max()))
                a, b = lid.scores(clip), onnx.scores(clip)
                score_diff = max(score_diff, max(abs(a[k] - b[k]) for k in a))
                same += max(a, key=a.get) == max(b, key=b.get)
                total += 1
    if total:
        print(f"check: {total} clips, same decision {same}/{total}, "
              f"max |feats diff| {feat_diff:.2e}, max |score diff| {score_diff:.2e}")


if __name__ == "__main__":
    main()
