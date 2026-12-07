"""Parakeet TDT 0.6B v2（英語、CC-BY-4.0）を NeMo（PyTorch）で読むバックエンド。

構造は Haas と同じ FastConformer＋TDT なので、デバイスの置き方などは transducer.py を共有する。
出力は大文字・句読点つき。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from jaen_live.asr.base import ASRResult
from jaen_live.asr.nemo.transducer import NemoTransducer, resolve_dtype, sync
from jaen_live.config import MODELS_DIR

DEFAULT_MODEL = (f"{MODELS_DIR}/parakeet/parakeet-tdt-0.6b-v2/"
                 "parakeet-tdt-0.6b-v2.nemo")


class ParakeetNemo(NemoTransducer):
    name = "parakeet"
    languages = ("en",)

    def __init__(self, model: str | Path = DEFAULT_MODEL, **options):
        super().__init__(model, **options)

    def _load(self, model: str, device: str, dtype: str):
        from nemo.collections.asr.models import ASRModel

        asr_model = ASRModel.restore_from(model, map_location=device)
        asr_model.to(dtype=resolve_dtype(dtype, device))
        return asr_model.eval()

    def transcribe(self, audio: np.ndarray, lang: str | None = None, vocab=None) -> ASRResult:
        started = time.perf_counter()
        with torch.inference_mode():
            encoded, encoded_len, detail = self.encode(audio)
            t0 = time.perf_counter()
            hyp = self.decode(encoded, encoded_len)
            text = hyp.text.strip()
            sync(self.decoder_device)
            detail["decode"] = time.perf_counter() - t0
        detail["tokens"] = [int(t) for t in hyp.y_sequence]
        return ASRResult(text=text, lang="en", seconds=time.perf_counter() - started,
                         detail=detail)
