"""NeMo（PyTorch）の TDT モデル（Haas、Parakeet）に共通の部分。

`model.transcribe` を通さず、前処理→エンコーダ→デコードを直接呼ぶ（データローダを
毎回作る分の時間を省くため）。部分ごとに置くデバイスを変えられる：

- cpu:  すべて CPU（oneDNN のない CPU では depthwise 畳み込みを差し替える）
- mps:  既定は、エンコーダだけ MPS、前処理とデコードは CPU。デコードはトークンごとの小さな
        計算の繰り返しなので、MPS ではカーネル起動の待ちが積み重なって CPU より遅い
        （14 秒の読み直し：全部 MPS 705 ms、エンコーダだけ MPS 351 ms。docs/step2_report.md）
- cuda: すべて GPU、bf16（公式と同じ）。この環境では未確認
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import torch

from jaen_live.asr.nemo.torch_cpu import needs_depthwise_patch, speed_up_depthwise_convs


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def resolve_dtype(dtype: str, device: str) -> torch.dtype:
    """auto は cuda なら bfloat16（公式の計測と同じ）、それ以外は float32。"""
    if dtype == "auto":
        return torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    return getattr(torch, dtype)


class NemoTransducer:
    supports_native_streaming = False

    def __init__(self, model: str | Path, device: str = "cpu",
                 preprocessor_device: str | None = None, decoder_device: str | None = None,
                 dtype: str = "auto", encoder_dtype: str | None = None, threads: int | None = None,
                 cpu_patch: bool = True):
        if threads:
            torch.set_num_threads(threads)
        self.device = torch.device(device)
        side = "cpu" if self.device.type == "mps" else device
        self.preprocessor_device = torch.device(preprocessor_device or side)
        self.decoder_device = torch.device(decoder_device or side)
        # MPS のときは CPU に読んでから、精度を変えたエンコーダだけを移す（float32 の重みを一度
        # MPS に置くと、MPS のキャッシュに残ってメモリのピークが 2 GB ほど増える）
        load_device = "cpu" if self.device.type == "mps" else device
        self.model = self._load(str(model), load_device, dtype)
        if encoder_dtype == "auto":  # MPS では float16（Haas：FLEURS 650件で 648件が float32 と同じ文字列）
            encoder_dtype = "float16" if self.device.type == "mps" else None
        if encoder_dtype:  # エンコーダだけ別の精度にする（前処理とデコードはそのまま）
            self.model.encoder.to(dtype=getattr(torch, encoder_dtype))
        self.model.encoder.to(self.device)
        self.model.preprocessor.to(self.preprocessor_device)
        self.model.decoder.to(self.decoder_device)
        self.model.joint.to(self.decoder_device)
        self.patched = 0
        if cpu_patch and needs_depthwise_patch("cpu"):
            for part, where in ((self.model.encoder, self.device),
                                (self.model.decoder, self.decoder_device)):
                if where.type == "cpu":
                    self.patched += speed_up_depthwise_convs(part)
        gc.collect()
        if self.device.type == "mps":
            torch.mps.empty_cache()
        self._biasing_ids: dict = {}
        self._encoder_dtype = next(self.model.encoder.parameters()).dtype
        self._decoder_dtype = next(self.model.joint.parameters()).dtype

    def _load(self, model: str, device: str, dtype: str):
        raise NotImplementedError

    def warm_up(self) -> None:
        noise = np.random.default_rng(0).normal(0, 0.01, 2 * 16000).astype(np.float32)
        self.transcribe(noise)

    def encode(self, audio: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """エンコーダ出力（デコード側のデバイスに置いたもの）と内訳の時間。"""
        t0 = time.perf_counter()
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        signal = torch.from_numpy(audio)[None].to(self.preprocessor_device)
        length = torch.tensor([audio.size], device=self.preprocessor_device)
        mel, mel_len = self.model.preprocessor(input_signal=signal, length=length)
        mel = mel.to(self.device, self._encoder_dtype)
        mel_len = mel_len.to(self.device)
        sync(self.device)
        t1 = time.perf_counter()
        encoded, encoded_len = self.model.encoder(audio_signal=mel, length=mel_len)
        encoded = encoded.to(self.decoder_device, self._decoder_dtype)
        encoded_len = encoded_len.to(self.decoder_device)
        sync(self.device)
        t2 = time.perf_counter()
        return encoded, encoded_len, {"preprocess": t1 - t0, "encode": t2 - t1}

    def decode(self, encoded, encoded_len, requests=None):
        return self.model.decoding.rnnt_decoder_predictions_tensor(
            encoded, encoded_len, partial_hypotheses=requests)[0]

    def enable_biasing(self) -> None:
        from haas_asr import boosting

        boosting.enable(self.model)  # Haas 専用の処理ではない（NeMo のデコード設定を変えるだけ）

    def biasing_requests(self, vocab) -> list:
        """デコーダに直接渡せる boosting の要求（1音声ぶん）。`vocab` は spellings と alpha を持つもの。

        NeMo は語彙の木をデコーダに登録する処理を model.transcribe() の中
        （_transcribe_on_begin）でしか行わない。デコーダを直接呼ぶと登録されないまま
        「not compiled, skipping」の警告だけ出て、語彙が効かない。そこでここで登録する。
        登録は語彙ごとに1回だけ行い、以後は同じ番号を使い回す（外さない）。
        """
        from haas_asr import boosting

        self.enable_biasing()
        request = boosting.requests(vocab, 1, self.model.tokenizer)[0]
        config = request.biasing_cfg
        multi = self.model.decoding.decoding.decoding_computer.biasing_multi_model
        # デコード方法を変えるとデコーダが作り直されるので、デコーダの id も鍵に入れる
        key = (id(multi), config.cache_key, config.boosting_model_alpha)
        if key not in self._biasing_ids:
            config.add_to_multi_model(tokenizer=self.model.tokenizer, biasing_multi_model=multi)
            self._biasing_ids[key] = config.multi_model_id
        config.multi_model_id = self._biasing_ids[key]
        config.auto_manage_multi_model = False
        return [request]

    def close(self) -> None:
        del self.model
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cuda":
            torch.cuda.empty_cache()
