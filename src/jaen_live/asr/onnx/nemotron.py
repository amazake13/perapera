"""Nemotron 3.5 ASR streaming 0.6b の ONNX 版（onnx-community の int4、onnxruntime-genai 向け）を
onnxruntime だけで読むバックエンド。

エンコーダはキャッシュ付きのストリーミング専用で、形が固定（バッチ1、チャンク 560 ms）：
  audio_signal [1, 65, 128]（時間が先）= 前のチャンクの最後の mel 9 フレーム（最初は 0）＋ 新しい 56 フレーム
  length [1]、cache_last_channel [1, 24, 56, 1024]、cache_last_time [1, 24, 1024, 8]、
  cache_last_channel_len [1]、lang_id [1]（プロンプトの番号。transformers の prompt_dictionary と同じ）
  → outputs [1, 7, 1024]（前処理キャッシュの分は落としてある）と、次のキャッシュ。
これは NeMo の CacheAwareStreamingAudioBuffer の pad_and_drop_preencoded=True の切り方
（最初のチャンクも 56 フレーム、前処理キャッシュは 0 で埋める）に当たる（genai_config.json の
chunk_samples 8960、pre_encode_cache_size 9 と、グラフの入出力の形から。onnxruntime-genai の
ソースは読めていない：docs/step8_report.md）。

mel は transformers の NemotronAsrStreamingFeatureExtractor と同じ（正規化なし、log の guard 2^-24。
features.py の NemoMel に normalize="none" の定数を渡す）。音声全体を center=True で計算したときの
フレームを、右端の 256 サンプルまで届いたものから順に使う。最後のチャンクは 0 で埋め、length で示す。

デコードは RNN-T の貪欲（1フレームに最大 max_symbols 個）。decoder.onnx は LSTM（h, c）、
joint.onnx は log-softmax 済み。transformers 版（asr/hf/nemotron.py）と同じ規則。

reread（transcribe）も、このエンコーダでは新しいキャッシュから全体をチャンクごとに流すことになる。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from jaen_live.asr.base import ASRResult
from jaen_live.asr.onnx.features import NemoMel
from jaen_live.asr.onnx.runtime import session
from jaen_live.config import MODELS_DIR

DEFAULT_MODEL = f"{MODELS_DIR}/nemotron/nemotron-3.5-asr-streaming-0.6b-onnx-int4"
LOCALES = {"ja": "ja-JP", "en": "en-US"}


class NemotronOnnx:
    name = "nemotron"
    languages = ("ja", "en")

    def __init__(self, model: str | Path = DEFAULT_MODEL, device: str = "cpu", mode: str = "reread",
                 chunk_ms: int = 560, language: str = "fixed", threads: int | None = None, **_ignored):
        root = Path(model)
        config = json.loads((root / "genai_config.json").read_text(encoding="utf-8"))["model"]
        if chunk_ms != config["chunk_samples"] * 1000 // config["sample_rate"]:
            raise ValueError(f"この ONNX 版のチャンクは {config['chunk_samples'] // 16} ms に固定（chunk_ms={chunk_ms}）")
        self.encoder = session(root / config["encoder"]["filename"], device, threads)
        self.decoder = session(root / config["decoder"]["filename"], device, threads)
        self.joint = session(root / config["joiner"]["filename"], device, threads)
        self.mel = NemoMel(root / "features.npz")
        self.prompts = json.loads((root / "prompts.json").read_text(encoding="utf-8"))
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.hf.json"))
        self.blank = int(config["blank_id"])
        self.max_symbols = int(config["max_symbols_per_step"])
        self.cache_frames = int(config["pre_encode_cache_size"])
        self.chunk_frames = config["chunk_samples"] // config["hop_length"]
        shapes = {i.name: i.shape for i in self.encoder.get_inputs()}
        self._cache_shapes = (shapes["cache_last_channel"], shapes["cache_last_time"])
        self._tags = {self.tokenizer.token_to_id(f"<{loc}>"): lang for lang, loc in LOCALES.items()}
        self._tag_ids = {i for i, t in self.tokenizer.get_added_tokens_decoder().items()
                         if t.special and t.content.startswith("<") and "-" in t.content}
        self.supports_native_streaming = mode == "native"
        self.mode = mode
        self.language = language
        self._stream: _Stream | None = None

    # -- common -----------------------------------------------------------------

    def _new_stream(self, lang: str | None) -> _Stream:
        locale = "auto" if self.language == "auto" or lang is None else LOCALES[lang]
        dec, hc = self._step(self.blank, None)
        return _Stream(lang, np.array([self.prompts[locale]], np.int64), self._cache_shapes, self.cache_frames,
                       self.mel.n_mels, dec, hc)

    def _step(self, token: int, hc):
        if hc is None:
            hc = (np.zeros((2, 1, 640), np.float32), np.zeros((2, 1, 640), np.float32))
        out, h, c = self.decoder.run(["decoder_output", "h_out", "c_out"],
                                     {"targets": np.array([[token]], np.int64), "h_in": hc[0], "c_in": hc[1]})
        return out.transpose(0, 2, 1), (h, c)  # [1, 1, 640]

    def _encode_chunk(self, s: _Stream, mel: np.ndarray, valid: int) -> None:
        """mel [chunk_frames, n_mels]（後ろは 0 埋めでよい）の前に前処理キャッシュを付けて1チャンク読む。"""
        x = np.concatenate([s.pre_cache, mel])[None].astype(np.float32)
        s.pre_cache = mel[-self.cache_frames:] if valid == len(mel) else s.pre_cache
        out, out_len, s.cache_ch, s.cache_t, s.cache_len = self.encoder.run(
            None, {"audio_signal": x, "length": np.array([self.cache_frames + valid], np.int64),
                   "cache_last_channel": s.cache_ch, "cache_last_time": s.cache_t,
                   "cache_last_channel_len": s.cache_len, "lang_id": s.lang_id})
        s.chunks += 1
        self._greedy(out[0, : int(out_len[0])], s)

    def _greedy(self, frames: np.ndarray, s: _Stream) -> None:
        for t in range(frames.shape[0]):
            enc = frames[t][None, None]
            for _ in range(self.max_symbols):
                logits = self.joint.run(None, {"encoder_output": enc, "decoder_output": s.dec})[0]
                token = int(logits.reshape(-1).argmax())
                if token == self.blank:
                    break
                s.tokens.append(token)
                s.dec, s.hc = self._step(token, s.hc)

    def _advance(self, s: _Stream, final: bool) -> None:
        """届いた音声で計算できる mel のチャンクを読む（final なら残りも 0 で埋めて読む）。"""
        n = s.audio.size
        if n == 0:
            return
        mel, length = self.mel(s.audio)
        mel = mel[0].T  # [frames, n_mels]
        hop, half = self.mel.hop, self.mel.n_fft // 2
        # 右端が届いていて、あとで変わらないフレームの数（final なら有効なフレーム全部）
        ready = length if final else max(0, min(length, (n - half) // hop + 1))
        while s.mel_frames + self.chunk_frames <= ready:
            self._encode_chunk(s, mel[s.mel_frames: s.mel_frames + self.chunk_frames], self.chunk_frames)
            s.mel_frames += self.chunk_frames
        if final and s.mel_frames < ready:
            rest = mel[s.mel_frames: ready]
            padded = np.zeros((self.chunk_frames, mel.shape[1]), np.float32)
            padded[: len(rest)] = rest
            self._encode_chunk(s, padded, len(rest))
            s.mel_frames = ready

    def _result(self, tokens: list[int], lang: str | None, started: float, detail: dict) -> ASRResult:
        detected = next((self._tags[t] for t in reversed(tokens) if t in self._tags), None)
        if detected is None and any(t in self._tag_ids for t in tokens):
            detected = "other"
        text = self.tokenizer.decode([t for t in tokens if t not in self._tag_ids], skip_special_tokens=True).strip()
        detail["tokens"] = list(tokens)
        detail["tag"] = detected
        auto = self.language == "auto" or lang is None
        return ASRResult(text=text, lang=detected if auto else lang, seconds=time.perf_counter() - started,
                         detail=detail)

    # -- reread -----------------------------------------------------------------

    def transcribe(self, audio: np.ndarray, lang: str | None = None, vocab=None) -> ASRResult:
        started = time.perf_counter()
        s = self._new_stream(lang)
        s.audio = np.asarray(audio, dtype=np.float32).ravel()
        self._advance(s, final=True)
        return self._result(s.tokens, lang, started, {"chunks": s.chunks})

    def warm_up(self) -> None:
        noise = np.random.default_rng(0).normal(0, 0.01, 2 * 16000).astype(np.float32)
        self.transcribe(noise, "ja")

    # -- native -----------------------------------------------------------------

    @property
    def chunk_samples(self) -> int:
        """パイプラインが push する単位（transformers 版と同じ 8960 サンプル = 560 ms）。"""
        return self.chunk_frames * self.mel.hop

    def push(self, chunk: np.ndarray, lang: str | None = None) -> str:
        if self._stream is None:
            self._stream = self._new_stream(lang)
        s = self._stream
        s.audio = np.concatenate([s.audio, np.asarray(chunk, dtype=np.float32).ravel()])
        self._advance(s, final=False)
        return self._result(s.tokens, s.lang, time.perf_counter(), {}).text

    def finalize(self) -> ASRResult:
        started = time.perf_counter()
        s, self._stream = self._stream, None
        if s is None:
            return ASRResult("", None, 0.0)
        self._advance(s, final=True)
        return self._result(s.tokens, s.lang, started, {"chunks": s.chunks})

    def reset(self) -> None:
        self._stream = None

    def close(self) -> None:
        del self.encoder, self.decoder, self.joint


class _Stream:
    def __init__(self, lang, lang_id, cache_shapes, cache_frames, n_mels, dec, hc):
        self.lang, self.lang_id = lang, lang_id
        self.audio = np.zeros(0, np.float32)
        self.mel_frames = 0
        self.chunks = 0
        self.pre_cache = np.zeros((cache_frames, n_mels), np.float32)
        self.cache_ch = np.zeros(cache_shapes[0], np.float32)
        self.cache_t = np.zeros(cache_shapes[1], np.float32)
        self.cache_len = np.zeros(1, np.int64)
        self.tokens: list[int] = []
        self.dec, self.hc = dec, hc
