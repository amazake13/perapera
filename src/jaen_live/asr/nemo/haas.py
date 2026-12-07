"""Haas-ja-v1.0 を NeMo（PyTorch）で読むバックエンド。精度の比較元になる基準実装。

デバイスの置き方は transducer.py。語彙は Haas の boosting（2回デコード＋ガード）で使う。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from jaen_live.asr.base import ASRResult
from jaen_live.asr.nemo.transducer import NemoTransducer, resolve_dtype, sync
from jaen_live.config import MODELS_DIR

DEFAULT_MODEL = f"{MODELS_DIR}/haas/Haas-ja-v1.0/Haas-ja-v1.0.nemo"


class HaasNemo(NemoTransducer):
    name = "haas"
    languages = ("ja",)

    def __init__(self, model: str | Path = DEFAULT_MODEL, guard: bool = True, **options):
        super().__init__(model, **options)
        self.guard = guard

    def _load(self, model: str, device: str, dtype: str):
        import haas_asr  # fla の代わり（shim）を読み込む処理もここに入っている

        return haas_asr.load_model(model, device=device, dtype=resolve_dtype(dtype, device))

    def transcribe(self, audio: np.ndarray, lang: str | None = None, vocab=None) -> ASRResult:
        """`vocab` は glossary の Vocabulary（Haas の vocabulary.py と同じ形）。"""
        from haas_asr import boosting

        started = time.perf_counter()
        with torch.inference_mode():
            encoded, encoded_len, detail = self.encode(audio)
            t0 = time.perf_counter()
            hyp = self.decode(encoded, encoded_len)
            text = hyp.text.strip()
            if vocab is not None and vocab.words:
                plain = text
                boosted = self.decode(encoded, encoded_len, self.biasing_requests(vocab)).text.strip()
                if boosted != plain and boosting.has_speech(audio):
                    text = boosting.guarded(plain, boosted, vocab) if self.guard else boosted
                text = vocab.format(text)
            sync(self.decoder_device)
            detail["decode"] = time.perf_counter() - t0
        detail["tokens"] = [int(t) for t in hyp.y_sequence]
        return ASRResult(text=text, lang="ja", seconds=time.perf_counter() - started,
                         detail=detail)
