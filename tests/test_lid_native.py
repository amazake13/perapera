"""言語判定（ecapa / nemotron_tag）と nemotron_native の流れを、偽のモデルで確かめる。"""

import time

import numpy as np

from jaen_live.asr.base import ASRResult
from jaen_live.audio.segmenter import PhraseSegmenter, SegmenterConfig
from jaen_live.audio.vad import RmsGate
from jaen_live.core.events import Pending, Settled
from jaen_live.core.pipeline import Pipeline
from jaen_live.core.worker import InferenceWorker

SR = 16000


def tone(seconds, amp):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * SR), np.float32)


def loudness_lang(audio):
    """偽の言語判定：大きい音は en、小さい音は ja。"""
    return "en" if np.abs(audio).max() > 0.15 else "ja"


class FakeASR:
    def __init__(self, lang):
        self.lang = lang
        self.calls = 0

    def transcribe(self, audio, lang=None, vocab=None):
        self.calls += 1
        return ASRResult(f"{self.lang}:{audio.size // SR}", self.lang, 0.001)


class FakeTagger:
    """Nemotron の auto の代わり。lang=None なら音の大きさで言語を返す。"""

    language = "auto"
    supports_native_streaming = True
    chunk_samples = 1600

    def __init__(self):
        self.stream = None
        self.resets = 0

    def transcribe(self, audio, lang=None, vocab=None):
        detected = loudness_lang(audio) if lang is None else lang
        return ASRResult(f"tag:{audio.size // SR}", detected, 0.001)

    def push(self, chunk, lang=None):
        if self.stream is None:
            self.stream = []
        self.stream.append(chunk)
        return "n" * (sum(c.size for c in self.stream) // SR)

    def finalize(self):
        audio = np.concatenate(self.stream) if self.stream else np.zeros(0, np.float32)
        self.stream = None
        return ASRResult(f"native:{audio.size // SR}", loudness_lang(audio) if audio.size else None, 0.001)

    def reset(self):
        self.resets += 1
        self.stream = None


def run(pipe, audio):
    for i in range(0, audio.size, 320):
        pipe.feed(audio[i : i + 320])
        time.sleep(0.002)
    pipe.finish()
    pipe.worker.close()


def make(asr, events, **kwargs):
    seg = PhraseSegmenter(RmsGate(0.012), SegmenterConfig())
    return Pipeline(seg, asr, InferenceWorker(), [events.append], interval=0.25, **kwargs)


def test_ecapa_routes_phrases_and_short_phrase_inherits():
    asr, events = {"ja": FakeASR("ja"), "en": FakeASR("en")}, []
    pipe = make(asr, events, lang="ja", lid=lambda a: (loudness_lang(a), {"seconds": 0.0}),
                lid_mode="ecapa", lid_seconds=1.0)
    # en 2 秒 → ja 2 秒 → 0.9 秒の小さい音（1 秒未満なので直前の ja を引き継ぐ）→ en 2 秒
    audio = np.concatenate([tone(2, 0.3), silence(1), tone(2, 0.05), silence(1),
                            tone(0.9, 0.3), silence(1), tone(2, 0.3), silence(1)])
    run(pipe, audio)
    settled = [e for e in events if isinstance(e, Settled)]
    assert [e.lang for e in settled] == ["en", "ja", "ja", "en"]
    assert [e.text.split(":")[0] for e in settled] == ["en", "ja", "ja", "en"]


def test_nemotron_tag_rereads_with_language_model():
    tagger, events = FakeTagger(), []
    asr = {"ja": FakeASR("ja"), "en": tagger}
    pipe = make(asr, events, lang="ja", lid_mode="nemotron_tag", tagger=tagger)
    audio = np.concatenate([tone(2, 0.05), silence(1), tone(2, 0.3), silence(1)])
    run(pipe, audio)
    settled = [e for e in events if isinstance(e, Settled)]
    assert [(e.lang, e.text.split(":")[0]) for e in settled] == [("ja", "ja"), ("en", "tag")]


def test_native_pending_grows_and_finalizes():
    backend, events = FakeTagger(), []
    pipe = make({"ja": backend}, events, lang="ja", pending_source="nemotron_native")
    audio = np.concatenate([tone(3, 0.1), silence(1)])
    run(pipe, audio)
    pending = [e.text for e in events if isinstance(e, Pending)]
    settled = [e for e in events if isinstance(e, Settled)]
    assert pending and all(len(a) <= len(b) for a, b in zip(pending, pending[1:]))
    assert len(settled) == 1 and settled[0].text.startswith("native:")
    assert backend.resets == 0


def test_native_cut_by_length_rereads():
    backend, events = FakeTagger(), []
    seg = PhraseSegmenter(RmsGate(0.012), SegmenterConfig(max_phrase_seconds=4.0))
    pipe = Pipeline(seg, {"ja": backend}, InferenceWorker(), [events.append], lang="ja",
                    pending_source="nemotron_native")
    audio = np.concatenate([tone(3, 0.1), silence(0.3), tone(3, 0.1), silence(1)])
    run(pipe, audio)
    settled = [e for e in events if isinstance(e, Settled)]
    assert len(settled) == 2
    assert settled[0].text.startswith("tag:")  # 長さで切った：読み直し
    assert settled[1].text.startswith("native:")
    assert backend.resets >= 1
