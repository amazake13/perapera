"""NeMo の AudioToMelSpectrogramPreprocessor（推論時）を numpy で書き直したもの。

手順は nemo/collections/asr/parts/preprocessing/features.py の FilterbankFeatures.forward と同じ：
プリエンファシス → STFT（center=True、0 で詰める）→ 振幅の2乗 → mel → log(x + guard)
→ 特徴量ごとの正規化（有効なフレームだけで平均と不偏標準偏差、std に 1e-5 を足す）
→ 有効長より後ろを 0 → 時間方向を pad_to の倍数まで 0 で埋める。
有効長は N // hop（STFT のフレームは N // hop + 1 個できるが、最後の1個は捨てる）。

窓と mel フィルタは、書き出しのときにモデルの preprocessor から features.npz に保存したものを使う
（librosa で作り直すと、同じ設定でも丸めがずれることがあるため）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

STD_EPS = 1e-5  # nemo の features.py の CONSTANT


class NemoMel:
    def __init__(self, path: str | Path):
        with np.load(path) as d:
            self.fb = d["fb"].astype(np.float32)  # [n_mels, n_fft // 2 + 1]
            window = d["window"].astype(np.float32)  # [win_length]
            self.n_fft = int(d["n_fft"])
            self.hop = int(d["hop_length"])
            self.preemph = float(d["preemph"])
            self.guard = float(d["log_zero_guard_value"])
            self.pad_to = int(d["pad_to"])
            self.normalize = str(d["normalize"])
        # torch.stft と同じく、窓を n_fft の中央に置く
        left = (self.n_fft - window.size) // 2
        self.window = np.zeros(self.n_fft, np.float32)
        self.window[left:left + window.size] = window

    @property
    def n_mels(self) -> int:
        return self.fb.shape[0]

    def __call__(self, audio: np.ndarray) -> tuple[np.ndarray, int]:
        """16 kHz mono float32 → (特徴量 [1, n_mels, T（pad_to の倍数）], 有効なフレーム数)。"""
        x = np.asarray(audio, dtype=np.float32)
        length = x.size // self.hop
        if self.preemph:
            x = np.concatenate([x[:1], x[1:] - np.float32(self.preemph) * x[:-1]])
        half = self.n_fft // 2
        x = np.pad(x, (half, half))
        frames = np.lib.stride_tricks.sliding_window_view(x, self.n_fft)[:: self.hop]
        spec = np.fft.rfft(frames * self.window, axis=-1)
        # nemo は sqrt(re² + im²) を2乗する（mag_power 2.0）。丸めを合わせるため同じ順に計算する
        power = np.sqrt(spec.real ** 2 + spec.imag ** 2).astype(np.float32) ** 2
        mel = np.log(self.fb @ power.T + np.float32(self.guard))  # [n_mels, frames]
        if self.normalize == "per_feature":
            valid = mel[:, :length]
            mean = valid.mean(axis=1, keepdims=True, dtype=np.float32)
            std = np.sqrt(((valid - mean) ** 2).sum(axis=1, keepdims=True) / np.float32(max(length - 1, 1)))
            mel = (mel - mean) / (std + np.float32(STD_EPS))
        elif self.normalize not in ("", "none", "None"):
            raise ValueError(f"normalize={self.normalize} is not supported")
        mel[:, length:] = 0.0
        if self.pad_to > 0 and mel.shape[1] % self.pad_to:
            mel = np.pad(mel, ((0, 0), (0, self.pad_to - mel.shape[1] % self.pad_to)))
        return mel[None].astype(np.float32), length
