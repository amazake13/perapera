"""音声の入力元。どれも 16 kHz mono float32 のフレームを順に返す。

- WavSource: ファイルを実時間（speed 倍）で流す。speed=0 なら待たずに流す。
- MicSource: sounddevice（Mac は CoreAudio、Windows は WASAPI）。16 kHz で開けなければ
  デバイスの既定のレートで開いて 16 kHz に変換する。
"""

from __future__ import annotations

import queue
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def to_16k_mono(audio: np.ndarray, rate: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, rate // g).astype(np.float32)
    return audio


class WavSource:
    def __init__(self, path: str | Path, frame_ms: int = 20, speed: float = 1.0,
                 tail_seconds: float = 1.0):
        import soundfile as sf

        audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
        # 最後の発話が無音で確定するように、末尾に無音を足す
        self.audio = np.concatenate([to_16k_mono(audio, rate),
                                     np.zeros(int(tail_seconds * SAMPLE_RATE), np.float32)])
        self.frame = SAMPLE_RATE * frame_ms // 1000
        self.speed = speed
        self.duration = self.audio.size / SAMPLE_RATE

    def __iter__(self) -> Iterator[np.ndarray]:
        started = time.monotonic()
        for i in range(0, self.audio.size, self.frame):
            frame = self.audio[i : i + self.frame]
            if self.speed > 0:  # このフレームの終わりの時刻まで待つ（実時間で入ってくるのと同じ）
                due = started + (i + frame.size) / SAMPLE_RATE / self.speed
                delay = due - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            yield frame


def list_input_devices() -> list[dict]:
    import sounddevice as sd

    hostapis = sd.query_hostapis()
    return [{"index": i, "name": d["name"], "hostapi": hostapis[d["hostapi"]]["name"],
             "channels": d["max_input_channels"], "default_samplerate": d["default_samplerate"]}
            for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]


def resolve_input_device(device: int | str | None) -> int | str | None:
    """Windows では WASAPI のデバイスを選ぶ。

    PortAudio の既定の入力は MME で、名前で選ぶと同じデバイスが MME / DirectSound / WASAPI に並んで
    曖昧になる。番号で指定されたときはそのまま使う。
    """
    if sys.platform != "win32" or isinstance(device, int):
        return device
    import sounddevice as sd

    api = next((i for i, h in enumerate(sd.query_hostapis()) if "WASAPI" in h["name"]), None)
    if api is None:
        return device
    if not device:
        index = sd.query_hostapis(api)["default_input_device"]
        return index if index >= 0 else None
    matches = [i for i, d in enumerate(sd.query_devices())
               if d["hostapi"] == api and d["max_input_channels"] > 0 and device.lower() in d["name"].lower()]
    return matches[0] if matches else device


class MicSource:
    def __init__(self, device: int | str | None = None, frame_ms: int = 20):
        import sounddevice as sd

        self.frame_ms = frame_ms
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._closed = False
        device = resolve_input_device(device)
        info = sd.query_devices(device, "input")
        self.hostapi = sd.query_hostapis(info["hostapi"])["name"]
        # WASAPI の共有モードは、システムのミキサーと違うレート・チャンネル数で開くのに auto_convert が要る
        extra = sd.WasapiSettings(auto_convert=True) if "WASAPI" in self.hostapi else None
        try:
            sd.check_input_settings(device=device, samplerate=SAMPLE_RATE, channels=1,
                                    dtype="float32", extra_settings=extra)
            self.rate = SAMPLE_RATE
        except Exception:  # 16 kHz で開けないデバイス：既定のレートで開いて変換する
            self.rate = int(info["default_samplerate"])
        self.name = info["name"]

        def callback(indata, frames, time_info, status):
            self._queue.put(indata[:, 0].copy())

        self.stream = sd.InputStream(device=device, samplerate=self.rate, channels=1,
                                     dtype="float32", blocksize=self.rate * frame_ms // 1000,
                                     callback=callback, extra_settings=extra)

    def __iter__(self) -> Iterator[np.ndarray]:
        self.stream.start()
        try:
            while not self._closed:
                try:
                    block = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                yield to_16k_mono(block, self.rate) if self.rate != SAMPLE_RATE else block
        finally:
            self.stream.stop()
            self.stream.close()

    def close(self) -> None:
        self._closed = True
