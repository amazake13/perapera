"""Silero VAD（ONNX 版、onnxruntime）。MIT License, Copyright (c) 2020-present Silero Team.

入出力は silero-vad 6.3 の `OnnxWrapper` と同じ：
- input: [B, 64 + 512]（直前の 64 サンプルを前に付けた 512 サンプル = 32 ms）
- state: [2, B, 128]、sr: int64 のスカラー
- 出力: 発話の確率 [B, 1] と次の state
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
WINDOW = 512  # 32 ms
CONTEXT = 64


class SileroVAD:
    """32 ms ずつ発話の確率を出す。状態を持つので、ストリーム1本に1つ使う。"""

    def __init__(self, path: str | Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT), dtype=np.float32)

    def __call__(self, window: np.ndarray) -> float:
        if window.shape != (WINDOW,):
            raise ValueError(f"expected {WINDOW} samples, got {window.shape}")
        x = np.concatenate([self._context, window[None].astype(np.float32)], axis=1)
        prob, self._state = self.session.run(
            None, {"input": x, "state": self._state, "sr": np.array(SAMPLE_RATE, dtype=np.int64)})
        self._context = x[:, -CONTEXT:]
        return float(prob[0, 0])


class SpeechGate:
    """VAD の確率に、Silero の VADIterator と同じヒステリシスをかけて発話かどうかを決める。

    発話でない状態では threshold 以上で発話に入り、発話の状態では neg_threshold 未満で抜ける。
    """

    def __init__(self, vad: SileroVAD, threshold: float = 0.5, neg_threshold: float | None = None):
        self.vad = vad
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.01) if neg_threshold is None else neg_threshold
        self.speaking = False
        self.last_prob = 0.0

    def reset(self) -> None:
        self.vad.reset()
        self.speaking = False

    def __call__(self, window: np.ndarray) -> bool:
        p = self.last_prob = self.vad(window)
        if self.speaking:
            self.speaking = p >= self.neg_threshold
        else:
            self.speaking = p >= self.threshold
        return self.speaking


class RmsGate:
    """Haas の公式デモと同じ、音量のしきい値（RMS 0.012 ≒ -38 dBFS）での判定。比較用。"""

    def __init__(self, silence_rms: float = 0.012):
        self.silence_rms = silence_rms
        self.last_prob = 0.0

    def reset(self) -> None:
        pass

    def __call__(self, window: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(np.square(window))))
        self.last_prob = rms
        return rms >= self.silence_rms
