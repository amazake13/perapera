"""ONNX の TDT モデル（Haas、Parakeet）を読むバックエンド。

モデルのフォルダに置くもの（Haas は tools/export_onnx.py で作る。Parakeet は istupakov の ONNX 版に
features.npz と tokenizer.model と decoding.json を足す）：
- encoder-model[.int8].onnx（+ .onnx.data）：NeMo の model.export() のエンコーダ
  audio_signal [B, n_mels, T], length [B] → outputs [B, D, T'], encoded_lengths
- decoder_joint-model[.int8].onnx：予測ネットワーク＋joint（tdt.py）
- features.npz：前処理の定数（features.py）
- tokenizer.model：SentencePiece（NeMo の .nemo から取り出したもの）
- decoding.json：{"blank": V, "durations": [...], "max_symbols": 10}

語彙（vocab）は NeMo 版の Haas（asr/nemo/haas.py）と同じく、ブーストなしとありの2回デコードして、
声があればガード（asr/boosting.py の guarded）で合わせる。エンコーダは1回だけ回す。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from jaen_live.asr import boosting
from jaen_live.asr.base import ASRResult
from jaen_live.asr.onnx.features import NemoMel
from jaen_live.asr.onnx.runtime import session
from jaen_live.asr.onnx.tdt import DecoderJoint, greedy_tdt


class OnnxTransducer:
    supports_native_streaming = False
    name = "transducer"
    languages: tuple[str, ...] = ()

    def __init__(self, model: str | Path, quantization: str | None = None, device: str = "cpu",
                 decoder_quantization: str | None = None, threads: int | None = None, guard: bool = True,
                 **_ignored):
        """quantization：エンコーダの版（None なら float32、"int8" なら encoder-model.int8.onnx）。
        decoder_quantization：予測ネットワーク＋joint の版（既定は float32。"same" ならエンコーダと同じ）。"""
        root = Path(model)
        suffix = f".{quantization}" if quantization else ""
        if decoder_quantization == "same":
            decoder_quantization = quantization
        dsuffix = f".{decoder_quantization}" if decoder_quantization else ""
        self.encoder = session(root / f"encoder-model{suffix}.onnx", device, threads)
        self.decoder_joint = DecoderJoint(session(root / f"decoder_joint-model{dsuffix}.onnx", device, threads))
        self.mel = NemoMel(root / "features.npz")
        config = json.loads((root / "decoding.json").read_text(encoding="utf-8"))
        self.blank = int(config["blank"])
        self.durations = tuple(int(d) for d in config["durations"])
        self.max_symbols = config.get("max_symbols")
        import sentencepiece as spm

        self.tokenizer = spm.SentencePieceProcessor(model_file=str(root / "tokenizer.model"))
        self.quantization = quantization
        self.guard = guard
        self._trees: dict[tuple[str, ...], boosting.BoostingTree] = {}

    def warm_up(self) -> None:
        noise = np.random.default_rng(0).normal(0, 0.01, 2 * 16000).astype(np.float32)
        self.transcribe(noise)

    def encode(self, audio: np.ndarray) -> tuple[np.ndarray, dict]:
        """エンコーダ出力 [T', D] と内訳の時間。"""
        t0 = time.perf_counter()
        features, length = self.mel(audio)
        t1 = time.perf_counter()
        encoded, encoded_len = self.encoder.run(
            ["outputs", "encoded_lengths"],
            {"audio_signal": features, "length": np.array([length], np.int64)})
        t2 = time.perf_counter()
        return encoded[0, :, : int(encoded_len[0])].T, {"preprocess": t1 - t0, "encode": t2 - t1}

    def decode(self, encoded: np.ndarray, booster=None, record=None, replay=None) -> list[int]:
        return greedy_tdt(self.decoder_joint, encoded, self.blank, self.durations, self.max_symbols,
                          booster=booster, record=record, replay=replay)[0]

    def booster(self, vocab) -> boosting.Booster:
        """`vocab` は spellings と alpha を持つもの（glossary の Vocabulary）。木は綴りごとに1回だけ作る。"""
        tree = self._trees.get(vocab.spellings)
        if tree is None:
            tree = self._trees[vocab.spellings] = boosting.build_tree(self.tokenizer, vocab.spellings, self.blank)
        return boosting.Booster(tree, vocab.alpha)

    def transcribe(self, audio: np.ndarray, lang: str | None = None, vocab=None) -> ASRResult:
        """`vocab` は glossary の Vocabulary（Haas の vocabulary.py と同じ形）。"""
        started = time.perf_counter()
        encoded, detail = self.encode(audio)
        t0 = time.perf_counter()
        boost = vocab is not None and bool(getattr(vocab, "words", None))
        record = [] if boost else None
        tokens = self.decode(encoded, record=record)
        text = self.tokenizer.decode_ids(tokens).strip()
        if boost:
            plain = text
            boosted_tokens = self.decode(encoded, self.booster(vocab), replay=record)
            boosted = self.tokenizer.decode_ids(boosted_tokens).strip()
            if boosted != plain and boosting.has_speech(audio):
                text = boosting.guarded(plain, boosted, vocab) if self.guard else boosted
            text = vocab.format(text)
            detail["boosted_tokens"] = boosted_tokens
        detail["decode"] = time.perf_counter() - t0
        detail["tokens"] = tokens
        return ASRResult(text=text, lang=self.languages[0], seconds=time.perf_counter() - started,
                         detail=detail)

    def close(self) -> None:
        del self.encoder, self.decoder_joint


class HaasOnnx(OnnxTransducer):
    name = "haas"
    languages = ("ja",)


class ParakeetOnnx(OnnxTransducer):
    name = "parakeet"
    languages = ("en",)
