"""Nemotron 3.5 ASR streaming 0.6b（OpenMDW-1.1）を transformers（PyTorch）で読むバックエンド。

transformers の generate は使わず、エンコーダ（get_audio_features）と貪欲デコードを自分で回す：
- エンコーダは MPS（fp16）、デコーダと joint は CPU（fp32）に置ける（Haas と同じ理由。transducer.py）。
- native（キャッシュを持ち越すストリーミング）を、推論スレッドから push / finalize で呼べる形にするため。
  transformers の generate のストリーミングは、音声を引き出すジェネレータを generate の中から回す作りで、
  別のスレッドが要る。

言語：
- language="fixed"：呼び出し側が指定した言語のプロンプト（ja → ja-JP、en → en-US）。
  lang=None で呼ぶと auto で読む（言語判定 nemotron_tag に使う）。
- language="auto"：自動判定。出力の末尾に <ja-JP> などのタグ（特殊トークン）が付くので、
  それを ASRResult.lang に入れ、本文からは取り除く。

チャンク（native のとき）：chunk_ms 80 / 320 / 560 / 1120 は右の文脈（lookahead）0 / 3 / 6 / 13 フレーム
（1 フレーム 80 ms）に対応する（モデルカード）。reread のときも同じ注意の形（chunked_limited）で読む。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from jaen_live.asr.base import ASRResult
from jaen_live.asr.nemo.torch_cpu import needs_depthwise_patch, speed_up_depthwise_convs
from jaen_live.asr.nemo.transducer import sync
from jaen_live.config import MODELS_DIR

DEFAULT_MODEL = f"{MODELS_DIR}/nemotron/nemotron-3.5-asr-streaming-0.6b"
LOOKAHEAD = {80: 0, 320: 3, 560: 6, 1120: 13}
LOCALES = {"ja": "ja-JP", "en": "en-US"}


class NemotronHF:
    name = "nemotron"
    languages = ("ja", "en")

    def __init__(self, model: str | Path = DEFAULT_MODEL, device: str = "cpu",
                 decoder_device: str | None = None, encoder_dtype: str | None = "auto",
                 mode: str = "reread", chunk_ms: int = 560, language: str = "fixed",
                 threads: int | None = None, cpu_patch: bool = True):
        from transformers import AutoModelForRNNT, AutoProcessor

        if threads:
            torch.set_num_threads(threads)
        self.device = torch.device(device)
        self.decoder_device = torch.device(decoder_device or ("cpu" if self.device.type == "mps" else device))
        if encoder_dtype == "auto":
            encoder_dtype = {"mps": "float16", "cuda": "bfloat16"}.get(self.device.type)
        self.encoder_dtype = getattr(torch, encoder_dtype) if encoder_dtype else torch.float32
        self.processor = AutoProcessor.from_pretrained(str(model))
        self.model = AutoModelForRNNT.from_pretrained(str(model), dtype=torch.float32).eval()
        self.config = self.model.config
        # エンコーダ側（エンコーダ、プロンプト、射影）とデコーダ側（LSTM、joint）を分けて置く
        for part in (self.model.encoder, self.model.prompt_projector, self.model.encoder_projector):
            part.to(self.device, self.encoder_dtype)
        for part in (self.model.decoder, self.model.joint):
            part.to(self.decoder_device)
        self.patched = 0
        if cpu_patch and needs_depthwise_patch("cpu") and self.device.type == "cpu":
            self.patched = speed_up_depthwise_convs(self.model.encoder)
        self.supports_native_streaming = mode == "native"
        self.mode = mode
        self.language = language
        self.lookahead = LOOKAHEAD[chunk_ms]
        self.processor.set_num_lookahead_tokens(self.lookahead)
        self.blank = self.config.blank_token_id
        self.max_symbols = self.config.max_symbols_per_step
        tokenizer = self.processor.tokenizer
        self._tags = {tokenizer.convert_tokens_to_ids(f"<{loc}>"): lang for lang, loc in LOCALES.items()}
        self._tag_ids = {i for t, i in zip(tokenizer.all_special_tokens, tokenizer.all_special_ids)
                         if t.startswith("<") and "-" in t and t.endswith(">")}
        self._stream: _Stream | None = None

    # -- common -----------------------------------------------------------------

    def _prompt(self, lang: str | None) -> tuple[str, torch.Tensor]:
        locale = "auto" if self.language == "auto" or lang is None else LOCALES[lang]
        ids = torch.tensor([self.processor.prompt_dictionary[locale]], device=self.device)
        return locale, ids

    def _features(self, mel: torch.Tensor, prompt: torch.Tensor, **cache_kwargs):
        mel = mel.to(self.device, self.encoder_dtype)
        out = self.model.get_audio_features(input_features=mel, prompt_ids=prompt,
                                            num_lookahead_tokens=self.lookahead, **cache_kwargs)
        return out, out.pooler_output[0].to(self.decoder_device, torch.float32)

    def _new_decoder_state(self):
        return {"tokens": [], "dec": None, "hc": None}

    @torch.inference_mode()
    def _greedy(self, frames: torch.Tensor, state: dict) -> None:
        """RNN-T の貪欲デコード（1フレームに最大 max_symbols 個）。state を更新する。"""
        joint = self.model.joint
        if state["dec"] is None:
            state["dec"], state["hc"] = self._step(self.blank, None)
        for t in range(frames.shape[0]):
            enc = frames[t]
            for _ in range(self.max_symbols):
                token = int(joint.head(joint.activation(enc + state["dec"])).argmax())
                if token == self.blank:
                    break
                state["tokens"].append(token)
                state["dec"], state["hc"] = self._step(token, state["hc"])

    def _step(self, token: int, hc):
        decoder = self.model.decoder
        x = decoder.embedding(torch.tensor([[token]], device=self.decoder_device))
        out, hc = decoder.lstm(x, hc)
        return decoder.decoder_projector(out)[0, 0], hc

    def _result(self, tokens: list[int], lang: str | None, started: float, detail: dict) -> ASRResult:
        detected = next((self._tags[t] for t in reversed(tokens) if t in self._tags), None)
        if detected is None and any(t in self._tag_ids for t in tokens):
            detected = "other"  # ja / en 以外のタグ
        text = self.processor.decode([t for t in tokens if t not in self._tag_ids],
                                     skip_special_tokens=True).strip()
        detail["tokens"] = list(tokens)
        detail["tag"] = detected
        auto = self.language == "auto" or lang is None
        return ASRResult(text=text, lang=detected if auto else lang,
                         seconds=time.perf_counter() - started, detail=detail)

    # -- reread -----------------------------------------------------------------

    def transcribe(self, audio: np.ndarray, lang: str | None = None, vocab=None) -> ASRResult:
        started = time.perf_counter()
        locale, prompt = self._prompt(lang)
        with torch.inference_mode():
            inputs = self.processor(np.asarray(audio, dtype=np.float32), sampling_rate=16000,
                                    language=locale, return_tensors="pt")
            t0 = time.perf_counter()
            _, frames = self._features(inputs.input_features, prompt,
                                       attention_mask=inputs.attention_mask.to(self.device))
            sync(self.device)
            t1 = time.perf_counter()
            state = self._new_decoder_state()
            self._greedy(frames, state)
            t2 = time.perf_counter()
        return self._result(state["tokens"], lang, started,
                            {"preprocess": t0 - started, "encode": t1 - t0, "decode": t2 - t1})

    def warm_up(self) -> None:
        noise = np.random.default_rng(0).normal(0, 0.01, 2 * 16000).astype(np.float32)
        self.transcribe(noise, "ja")
        if self.supports_native_streaming:
            self.push(noise, "ja")
            self.finalize()

    # -- native -----------------------------------------------------------------

    @property
    def chunk_samples(self) -> int:
        return self.processor.num_samples_per_audio_chunk - self.processor.feature_extractor.win_length

    def push(self, chunk: np.ndarray, lang: str | None = None) -> str:
        """音声を足し、チャンクが揃った分だけエンコードとデコードを進め、ここまでの途中結果を返す。"""
        if self._stream is None:
            locale, prompt = self._prompt(lang)
            self._stream = _Stream(locale, prompt, lang, self._new_decoder_state())
        stream = self._stream
        stream.audio = np.concatenate([stream.audio, np.asarray(chunk, dtype=np.float32).ravel()])
        with torch.inference_mode():
            while (piece := self._next_piece(stream, final=False)) is not None:
                self._encode_piece(stream, *piece)
        return self._result(stream.decoder["tokens"], stream.lang, time.perf_counter(), {}).text

    def finalize(self) -> ASRResult:
        """残りを無音で埋めて最後のチャンクまで読み切り、確定結果を返す。状態は捨てる。"""
        started = time.perf_counter()
        stream, self._stream = self._stream, None
        if stream is None:
            return ASRResult("", None, 0.0)
        with torch.inference_mode():
            while (piece := self._next_piece(stream, final=True)) is not None:
                self._encode_piece(stream, *piece)
        return self._result(stream.decoder["tokens"], stream.lang, started, {"chunks": stream.chunks})

    def reset(self) -> None:
        self._stream = None

    def _next_piece(self, stream: _Stream, final: bool):
        """次のチャンクの音声（モデルカードの例と同じ切り方）。足りなければ None（final なら無音で埋める）。"""
        p, fe = self.processor, self.processor.feature_extractor
        if stream.chunks == 0:
            start, size, first = 0, p.num_samples_first_audio_chunk, True
        else:
            start = stream.mel_frames * fe.hop_length - fe.n_fft // 2
            size, first = p.num_samples_per_audio_chunk, False
        end = start + size
        if end > stream.audio.size:
            # 最後の発話の分が届いていなければ止める（final のときは、読み残しがある間だけ無音で埋める）
            covered = stream.mel_frames * fe.hop_length
            if not final or covered >= stream.audio.size:
                return None
            piece = np.zeros(size, dtype=np.float32)
            piece[: stream.audio.size - start] = stream.audio[start:]
            return piece, first
        return stream.audio[start:end], first

    def _encode_piece(self, stream: _Stream, piece: np.ndarray, first: bool) -> None:
        p = self.processor
        inputs = p(piece, sampling_rate=16000, is_streaming=True, is_first_audio_chunk=first,
                   language=stream.locale, return_tensors="pt")
        frames_needed = p.num_mel_frames_first_audio_chunk if first else p.num_mel_frames_per_audio_chunk
        mel = inputs.input_features[:, :frames_needed]
        out, frames = self._features(mel, stream.prompt, cache=stream.cache,
                                     padding_cache=stream.padding_cache, use_cache=True,
                                     output_attention_mask=False)
        stream.cache, stream.padding_cache = out.cache, out.padding_cache
        stream.mel_frames += frames_needed
        stream.chunks += 1
        self._greedy(frames, stream.decoder)

    def close(self) -> None:
        del self.model
        if self.device.type == "mps":
            torch.mps.empty_cache()


class _Stream:
    def __init__(self, locale: str, prompt: torch.Tensor, lang: str | None, decoder: dict):
        self.locale, self.prompt, self.lang, self.decoder = locale, prompt, lang, decoder
        self.audio = np.zeros(0, dtype=np.float32)
        self.mel_frames = 0
        self.chunks = 0
        self.cache = None
        self.padding_cache = None
