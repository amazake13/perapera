"""区切り・ワーカー・パイプラインの単体テスト（モデルを使わない）。"""

import threading
import time

import numpy as np

from jaen_live.asr.base import ASRResult
from jaen_live.audio.segmenter import PhraseSegmenter, SegmenterConfig
from jaen_live.audio.vad import RmsGate
from jaen_live.core.events import Pending, Settled
from jaen_live.core.pipeline import Pipeline, common_prefix_len
from jaen_live.core.worker import InferenceWorker

SR = 16000


def tone(seconds, amp=0.1):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * SR), np.float32)


def run_segmenter(audio, **config):
    seg = PhraseSegmenter(RmsGate(0.012), SegmenterConfig(**config))
    phrases = []
    for i in range(0, audio.size, 320):
        phrases += seg.push(audio[i : i + 320])
    last = seg.flush()
    return phrases + ([last] if last else [])


def test_pause_splits_and_short_gap_joins():
    audio = np.concatenate([silence(0.5), tone(1.5), silence(0.4), tone(1.0), silence(1.0),
                            tone(2.0), silence(1.0)])
    phrases = run_segmenter(audio)
    assert len(phrases) == 2
    assert all(p.by_pause for p in phrases)
    # 1つ目は 0.4 秒の間をはさんだ2つの音を含み、末尾に 0.7 秒の無音を含む
    first = phrases[0]
    assert abs(first.start / SR - 0.5) < 0.05
    assert abs(first.speech_end / SR - 3.4) < 0.05
    assert abs((first.end - first.speech_end) / SR - 0.7) < 0.05


def test_max_length_cut_keeps_rest():
    # 6〜10 秒は小さいが発話と判定される音（RMS 0.014）。切るのはこの中のはず
    audio = np.concatenate([tone(6), tone(4, 0.02), tone(3), silence(1.0)])
    phrases = run_segmenter(audio, max_phrase_seconds=8.0, cut_search_seconds=3.0)
    assert len(phrases) == 2
    cut = phrases[0].end / SR
    assert 6.0 <= cut <= 8.0 and not phrases[0].by_pause
    assert phrases[1].start == phrases[0].end  # 何も捨てない


def test_max_length_cut_prefers_vad_pause():
    # 7 秒目に 0.3 秒の間（0.7 秒より短いので区切りにはならない）。最大長 9 秒で切るならそこ
    audio = np.concatenate([tone(7), silence(0.3), tone(4), silence(1.0)])
    phrases = run_segmenter(audio, max_phrase_seconds=9.0)
    assert len(phrases) == 2
    assert 7.0 <= phrases[0].end / SR <= 7.3
    assert phrases[1].by_pause


def test_rest_after_cut_counts_only_speech():
    # 最大長ちょうどで話し終わり、あとは無音：残りの無音だけのフレーズは出さない
    audio = np.concatenate([tone(8.9), silence(2.0)])
    phrases = run_segmenter(audio, max_phrase_seconds=9.0)
    assert len(phrases) == 1


def test_short_noise_is_dropped():
    audio = np.concatenate([tone(0.1), silence(1.0), tone(1.2), silence(1.0)])
    phrases = run_segmenter(audio)
    assert len(phrases) == 1 and phrases[0].start / SR > 1.0


def test_pre_roll_adds_audio_before_speech():
    audio = np.concatenate([silence(1.0), tone(1.5), silence(1.0)])
    plain, = run_segmenter(audio)
    rolled, = run_segmenter(audio, pre_roll_seconds=0.5)
    assert abs((plain.start - rolled.start) / SR - 0.5) < 0.04
    assert rolled.end == plain.end and rolled.speech_end == plain.speech_end
    assert np.array_equal(rolled.audio, audio[rolled.start : rolled.end])


def test_pre_roll_does_not_count_toward_readable():
    # 0.4 秒の音 + 前の 0.5 秒は 0.8 秒を超えるが、足した分は数えないので、途中結果はまだ読まない
    for pre_roll in (0.0, 0.5):
        seg = PhraseSegmenter(RmsGate(0.012), SegmenterConfig(pre_roll_seconds=pre_roll))
        seg.push(np.concatenate([silence(1.0), tone(0.4)]))
        assert seg.open and not seg.readable()
    audio = np.concatenate([silence(1.0), tone(0.1), silence(1.0)])  # 短い雑音は前と同じく捨てる
    assert run_segmenter(audio, pre_roll_seconds=0.5) == []


def test_common_prefix():
    assert common_prefix_len("今日は晴れ", "今日は雨") == 3
    assert common_prefix_len("", "abc") == 0


def test_worker_keeps_latest_pending_and_settles_first():
    worker = InferenceWorker()
    gate = threading.Event()
    order = []
    worker.submit_pending(lambda: (gate.wait(), order.append("p0")))
    time.sleep(0.05)  # p0 が動き出すまで待つ
    for i in range(1, 4):
        worker.submit_pending(lambda i=i: order.append(f"p{i}"))
    worker.submit_settle(lambda: order.append("s"))
    gate.set()
    worker.drain(include_pending=True)
    worker.close()
    assert order == ["p0", "s", "p3"] and worker.dropped == 2


class FakeASR:
    """読んだ音声の長さ（0.1 秒単位）を文字数にして返す。"""

    def transcribe(self, audio, lang=None, vocab=None):
        return ASRResult("あ" * int(audio.size / SR * 10), lang, 0.001)


def test_pipeline_emits_pending_then_settled():
    worker = InferenceWorker()
    events = []
    seg = PhraseSegmenter(RmsGate(0.012), SegmenterConfig())
    pipe = Pipeline(seg, {"ja": FakeASR()}, worker, [events.append], interval=0.25)
    audio = np.concatenate([tone(2.0), silence(1.0), tone(1.5), silence(1.0)])
    for i in range(0, audio.size, 320):
        pipe.feed(audio[i : i + 320])
        time.sleep(0.004)  # ワーカーに途中結果を読む時間を与える
    pipe.finish()
    worker.close()
    settled = [e for e in events if isinstance(e, Settled)]
    pending = [e for e in events if isinstance(e, Pending)]
    assert [e.phrase_id for e in settled] == [0, 1]
    assert pending and all(p.stable_len <= len(p.text) for p in pending)
    # 確定したフレーズの途中結果は、確定のあとには出ない
    for s in settled:
        after = events[events.index(s) + 1 :]
        assert not any(isinstance(e, Pending) and e.phrase_id == s.phrase_id for e in after)
    assert len(pipe.finished_records) == 2
