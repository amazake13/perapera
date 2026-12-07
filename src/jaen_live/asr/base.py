"""ASR バックエンドの共通インターフェースと登録表。

バックエンドは (runtime, model) の組で登録し、選ばれたものだけを import する
（mlx や NeMo が入っていない環境でも、他のバックエンドは import エラーにならない）。
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

SAMPLE_RATE = 16000


@dataclass
class ASRResult:
    text: str
    lang: str | None = None  # 検出した言語（"ja" / "en"）。指定どおりに読んだなら指定した言語
    seconds: float = 0.0  # transcribe にかかった時間
    detail: dict[str, Any] = field(default_factory=dict)  # 内訳の時間、トークン列など


class ASRBackend(Protocol):
    name: str
    languages: tuple[str, ...]
    supports_native_streaming: bool

    def transcribe(self, audio: np.ndarray, lang: str | None = None, vocab=None) -> ASRResult:
        """16 kHz mono float32 の音声全体を読む。"""

    def warm_up(self) -> None: ...

    def close(self) -> None: ...


class NativeStreamingBackend(ASRBackend, Protocol):
    """キャッシュを持ち越して読むバックエンド（supports_native_streaming = True）。"""

    def push(self, chunk: np.ndarray) -> str:
        """音声を足し、ここまでの途中結果を返す。"""

    def finalize(self) -> ASRResult:
        """残りを読み切って確定結果を返し、次の発話に備えて状態を戻す。"""


# (runtime, model) -> "module:Class"
_REGISTRY: dict[tuple[str, str], str] = {
    ("nemo", "haas"): "jaen_live.asr.nemo.haas:HaasNemo",
    ("nemo", "parakeet"): "jaen_live.asr.nemo.parakeet:ParakeetNemo",
    # Nemotron の PyTorch 実装は NeMo ではなく transformers（NeMo 2.7 にクラスがない。step0_report.md）
    ("nemo", "nemotron"): "jaen_live.asr.hf.nemotron:NemotronHF",
    ("onnx", "haas"): "jaen_live.asr.onnx.transducer:HaasOnnx",
    ("onnx", "parakeet"): "jaen_live.asr.onnx.transducer:ParakeetOnnx",
    ("onnx", "nemotron"): "jaen_live.asr.onnx.nemotron:NemotronOnnx",
}


def create(runtime: str, name: str, **options) -> ASRBackend:
    """(runtime, name) のバックエンドを作る。options はそのクラスの引数（model のパスなど）。"""
    try:
        target = _REGISTRY[(runtime, name)]
    except KeyError:
        known = ", ".join(f"{r}/{m}" for r, m in sorted(_REGISTRY))
        raise ValueError(f"no ASR backend {runtime}/{name} (known: {known})") from None
    module, cls = target.split(":")
    return getattr(importlib.import_module(module), cls)(**options)
