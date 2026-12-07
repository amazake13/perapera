"""フレーズの区切り方。Haas-ASR の demos/segmenter.py（Apache-2.0, Copyright Third
Intelligence）の規則を移したもの。違うのは、発話かどうかの判定を外から渡すこと（既定は
Silero VAD）と、判定を 32 ms の窓ごとに行うこと。

- フレーズは無音のあとの最初の発話から始まる。その前の無音は捨てる。
- pause_seconds の無音が続くか、長さが max_phrase_seconds に達したら終わる。残りは次のフレーズの頭にする。
- 読む価値があるのは、長さ min_audio_seconds 以上かつ発話 min_speech_seconds 以上のとき。

長さで切る位置は、公式と変えた（docs/step3_report.md）：
1. 最後の pause_search_seconds の中で、VAD が無音とした窓が一番長く続く所の中央で切る
   （文と文の間の短い間。Haas は文の途中で切られた音声を読むと、その文をまるごと落とすことがある）。
2. そういう所がなければ、公式と同じく最後の cut_search_seconds の中で一番静かな 100 ms の中央。
また、残りの発話の長さは、公式のように全部を発話と数えず、VAD の判定どおりに数える
（無音だけの残りが1フレーズとして読まれ、「アッ!」のような出力が出るのを防ぐ）。

pre_roll_seconds（公式にはない）：発話と判定される直前の音声を、この長さまでフレーズの頭に足す。
小さい声では VAD の判定が話し始めより遅れ、語頭が落ちるため（FLEURS en_us は -50〜-60 dBFS の録音が多く、
「U.S. President」が丸ごと落ちた。docs/step5_report.md）。読む価値の判定（長さ）には数えない。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000
WINDOW = 512  # 判定の単位（Silero VAD の窓と同じ 32 ms）


@dataclass(frozen=True)
class SegmenterConfig:
    pause_seconds: float = 0.7
    max_phrase_seconds: float = 14.0
    cut_search_seconds: float = 3.0
    pause_search_seconds: float = 6.0
    min_audio_seconds: float = 0.8
    min_speech_seconds: float = 0.3
    pre_roll_seconds: float = 0.0


@dataclass(frozen=True)
class Phrase:
    """区切ったフレーズ：音声と、セッションの中での開始・終了・最後の発話の終わり（サンプル）。"""

    audio: np.ndarray
    start: int
    end: int
    speech_end: int  # 最後の発話の窓の終わり（無音で終わったとき、これが「話し終わり」）
    by_pause: bool


class PhraseSegmenter:
    """音声を受け取り、is_speech（32 ms の窓 → 発話か）でフレーズに区切る。"""

    def __init__(self, is_speech: Callable[[np.ndarray], bool],
                 config: SegmenterConfig | None = None, sample_rate: int = SAMPLE_RATE):
        self.is_speech = is_speech
        self.config = config or SegmenterConfig()
        self.sample_rate = sample_rate
        self._pending = np.zeros(0, dtype=np.float32)  # 窓に満たない端数
        self._frames: list[np.ndarray] = []
        self._flags: list[bool] = []  # 開いているフレーズの窓ごとの判定
        self._length = 0
        self._speech = 0
        self._silence = 0
        self._received = 0  # セッションで判定済みのサンプル数
        self._start = 0
        self._speech_end = 0
        self._lead_in: list[np.ndarray] = []  # 発話の前の、捨てる無音のうち直近の窓
        self._lead = 0  # 開いているフレーズの頭に足した lead_in の長さ

    # -- input ------------------------------------------------------------------

    def push(self, frame: np.ndarray) -> list[Phrase]:
        """16 kHz mono float32 の音声を足す。区切りが決まったフレーズを返す（ふつうは空）。"""
        data = np.concatenate([self._pending, np.asarray(frame, dtype=np.float32).ravel()])
        whole = data.size // WINDOW * WINDOW
        self._pending = data[whole:]
        done = []
        for i in range(0, whole, WINDOW):
            self._push_window(data[i : i + WINDOW])
            if self.too_long() or self.ended_by_pause():
                done.append(self.take_phrase())
        return done

    def _push_window(self, window: np.ndarray) -> None:
        speech = bool(self.is_speech(window))
        if not speech and self._speech == 0:
            self._received += window.size  # まだ何も話していない無音は捨てる（直近の分だけ残す）
            keep = int(self.config.pre_roll_seconds * self.sample_rate) // WINDOW
            if keep:
                self._lead_in.append(window)
                del self._lead_in[:-keep]
            return
        lead_in, self._lead_in = self._lead_in, []
        if self._length == 0:
            self._start = self._received
            if lead_in:
                self._frames, self._flags = lead_in, [False] * len(lead_in)
                self._length = self._lead = len(lead_in) * WINDOW
                self._start -= self._lead
        self._frames.append(window)
        self._flags.append(speech)
        self._length += window.size
        self._received += window.size
        if speech:
            self._silence = 0
            self._speech += window.size
            self._speech_end = self._received
        else:
            self._silence += window.size
            if self._silence >= self.config.pause_seconds * self.sample_rate and not self.readable():
                self._reset(self._received)  # 短い雑音のあとの無音：フレーズにしない

    # -- state ------------------------------------------------------------------

    @property
    def audio(self) -> np.ndarray:
        if len(self._frames) > 1:
            self._frames = [np.concatenate(self._frames)]
        return self._frames[0] if self._frames else np.zeros(0, dtype=np.float32)

    @property
    def start(self) -> int:
        return self._start

    @property
    def speech(self) -> int:
        """開いているフレーズのうち、発話と判定された長さ（サンプル）。"""
        return self._speech

    @property
    def received(self) -> int:
        return self._received

    @property
    def open(self) -> bool:
        return self._length > 0

    def readable(self) -> bool:
        return (self._length - self._lead >= self.config.min_audio_seconds * self.sample_rate
                and self._speech >= self.config.min_speech_seconds * self.sample_rate)

    def ended_by_pause(self) -> bool:
        return self.readable() and self._silence >= self.config.pause_seconds * self.sample_rate

    def too_long(self) -> bool:
        return self._length >= self.config.max_phrase_seconds * self.sample_rate

    # -- output -----------------------------------------------------------------

    def take_phrase(self) -> Phrase:
        audio, start = self.audio, self._start
        if not self.too_long():
            by_pause = self.ended_by_pause()
            phrase = Phrase(audio, start, start + audio.size, self._speech_end, by_pause)
            self._reset(self._received)
            return phrase
        cut_w = self._cut_window()
        cut = cut_w * WINDOW
        rest, flags = audio[cut:], self._flags[cut_w:]
        phrase = Phrase(audio[:cut], start, start + cut, min(self._speech_end, start + cut), False)
        self._reset(start + cut)
        if rest.size:
            self._frames, self._flags, self._length = [rest], list(flags), rest.size
            self._speech = sum(flags) * WINDOW
            trailing = next((i for i, f in enumerate(reversed(flags)) if f), len(flags))
            self._silence = trailing * WINDOW
        return phrase

    def flush(self) -> Phrase | None:
        """入力の終わり：読む価値があれば、開いているフレーズを閉じて返す。"""
        if self.readable():
            audio, start = self.audio, self._start
            phrase = Phrase(audio, start, start + audio.size, self._speech_end, False)
            self._reset(self._received)
            return phrase
        self._reset(self._received)
        return None

    def _reset(self, start: int) -> None:
        self._frames, self._flags, self._length, self._speech, self._silence = [], [], 0, 0, 0
        self._lead, self._lead_in = 0, []
        self._start = start

    def _cut_window(self) -> int:
        """長さで切る位置（窓の番号）。VAD の無音が一番長く続く所、なければ一番静かな所。"""
        flags = self._flags
        n = len(flags)
        first = max(1, n - int(self.config.pause_search_seconds * self.sample_rate / WINDOW))
        best, run_start = (0, 0), None
        for i in range(first, n + 1):
            silent = i < n and not flags[i]
            if silent and run_start is None:
                run_start = i
            elif not silent and run_start is not None:
                if i - run_start > best[1] - best[0]:
                    best = (run_start, i)
                run_start = None
        if best[1] > best[0]:
            return (best[0] + best[1]) // 2
        return self._quiet_cut(self.audio) // WINDOW

    def _quiet_cut(self, audio: np.ndarray) -> int:
        """最後の cut_search_seconds の中で、エネルギーが最小の 100 ms 窓の中央（公式と同じ）。"""
        window = self.sample_rate // 10
        first = max(0, audio.size - int(self.config.cut_search_seconds * self.sample_rate))
        span = audio[first:].astype(np.float64)
        if span.size <= window:
            return audio.size
        energy = np.cumsum(np.concatenate([[0.0], span**2]))
        offset = int(np.argmin(energy[window:] - energy[:-window]))
        return first + offset + window // 2
