"""言語判定 ECAPA（speechbrain/lang-id-voxlingua107-ecapa、Apache-2.0）の ONNX 版。

特徴量（speechbrain の Fbank と文ごとの平均引き）は numpy で計算し、埋め込み＋分類器だけを ONNX にした
（tools/export_ecapa_onnx.py）。speechbrain の STFT は複素数のテンソルを経由するので、ONNX に入れずに済ませた。

Fbank の手順（speechbrain/lobes/features.py の Fbank、既定値）：
  STFT（n_fft 400、hop 160、ハミング窓 400（periodic）、center=True、0 で詰める）→ |X|²
  → 三角フィルタ 60 本（行列は書き出し時に保存）→ 10·log10(max(x, 1e-10))
  → 発話全体の最大値 − 80 dB で下を切る → 時間方向の平均を引く（InputNormalization sentence、std なし）
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from jaen_live.asr.onnx.runtime import session
from jaen_live.config import MODELS_DIR

DEFAULT_MODEL = f"{MODELS_DIR}/ecapa/lang-id-voxlingua107-ecapa-onnx"


class EcapaOnnxLID:
    def __init__(self, model: str | Path = DEFAULT_MODEL, device: str = "cpu",
                 languages: tuple[str, ...] = ("ja", "en"), threads: int | None = None):
        root = Path(model)
        self.session = session(root / "ecapa.onnx", device, threads)
        with np.load(root / "fbank.npz") as d:
            self.window = d["window"].astype(np.float32)
            self.matrix = d["matrix"].astype(np.float32)  # [n_fft // 2 + 1, n_mels]
            self.n_fft, self.hop = int(d["n_fft"]), int(d["hop_length"])
            self.amin, self.top_db, self.multiplier = float(d["amin"]), float(d["top_db"]), float(d["multiplier"])
        labels = json.loads((root / "labels.json").read_text(encoding="utf-8"))
        self.languages = languages
        self.indices = [labels[lang] for lang in languages]

    def features(self, audio: np.ndarray) -> np.ndarray:
        x = np.pad(np.asarray(audio, dtype=np.float32), (self.n_fft // 2, self.n_fft // 2))
        frames = np.lib.stride_tricks.sliding_window_view(x, self.n_fft)[:: self.hop]
        spec = np.fft.rfft(frames * self.window, axis=-1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        db = self.multiplier * np.log10(np.maximum(power @ self.matrix, np.float32(self.amin)))
        db = np.maximum(db, db.max() - np.float32(self.top_db))
        return (db - db.mean(axis=0, keepdims=True))[None].astype(np.float32)  # [1, T, n_mels]

    def scores(self, audio: np.ndarray) -> dict[str, float]:
        logp = self.session.run(None, {"feats": self.features(audio)})[0].reshape(-1)
        return {lang: float(logp[i]) for lang, i in zip(self.languages, self.indices)}

    def __call__(self, audio: np.ndarray) -> tuple[str, dict]:
        started = time.perf_counter()
        scores = self.scores(audio)
        lang = max(scores, key=scores.get)
        return lang, {"scores": scores, "seconds": time.perf_counter() - started}
