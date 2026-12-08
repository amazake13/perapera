"""音声フレームを受け取り、フレーズに区切り、途中結果と確定結果を出すコア（UI には依存しない）。

流れ（Haas の公式デモ demos/realtime.py と同じ）：
- フレームを足すたびに区切りを判定する。無音 0.7 秒か最大長で区切れたら、そのフレーズ全体を
  確定用に読み直す（キュー）。確定後は変更しない。
- 開いているフレーズが読む価値のある長さで、前回の要求から interval 秒以上経っていれば、
  途中結果を読む（最新の1件だけの枠。読みが遅ければ古い要求は捨てる）。

pending_source（途中結果の出し方）：
- reread：上のとおり、開いているフレーズ全体を読み直す。
- nemotron_native：Nemotron のストリーミング（キャッシュを持ち越す）に、チャンクが揃うたびに音声を
  足す（キュー。捨てない）。無音で確定したら finalize した結果を確定にする。最大長で切ったときは、
  切った所より先の音声をすでに足しているので、ストリームを捨てて確定用にフレーズを読み直す。
- none：途中結果を出さない。

言語（lid）：
- none：設定の lang。
- ecapa：フレーズの発話（VAD の判定）が lid_seconds 秒たまった時点で、そこまでの音声を判定にかける
  （キュー）。発話がそれより短いフレーズ（「はい」など）は直前のフレーズの言語。
  途中結果も、判定が出るまでは直前のフレーズの言語で読む。
- nemotron_tag：Nemotron を auto で読み、出力末尾のタグで決める。途中結果は Nemotron（auto）で読む。
  確定はフレーズ全体のタグで決め、その言語の ASR が Nemotron でなければ、その ASR で読み直す。
  nemotron_native のときは finalize の結果のタグを使い、タグがなければ（英語ではいつもない）
  フレーズを auto で読み直してタグを得る。

イベントは sink（呼び出し可能なもの）に渡す。sink はワーカーのスレッドからも呼ばれる。
"""

from __future__ import annotations

import bisect
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from jaen_live.asr.base import SAMPLE_RATE, ASRBackend
from jaen_live.audio.segmenter import Phrase, PhraseSegmenter
from jaen_live.core.events import Event, Metrics, Pending, Settled
from jaen_live.metrics.memory import current_bytes

Sink = Callable[[Event], None]


def common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


@dataclass
class PhraseRecord:
    """1フレーズぶんの計測値（metrics イベントとして出す）。時刻は time.monotonic() の秒。"""

    phrase_id: int
    lang: str | None = None
    start: float = 0.0  # セッションの秒
    end: float = 0.0
    speech_end: float = 0.0
    by_pause: bool = False
    speech_end_wall: float | None = None  # 最後の発話の音声が入ってきた時刻
    closed_wall: float | None = None  # 区切りが決まった時刻
    settle_start_wall: float | None = None
    settle_done_wall: float | None = None
    settle_seconds: float | None = None  # 確定の読み直し1回の時間
    first_pending_wall: float | None = None
    pending_reads: list[float] = field(default_factory=list)  # 途中結果の読み直しの時間
    pending_delays: list[float] = field(default_factory=list)  # 音声が入ってから表示まで
    lid_seconds: float | None = None
    lid_scores: dict | None = None
    settle_mode: str = "reread"
    text: str = ""
    memory_gb: float | None = None  # 確定した時点のプロセスのメモリ

    def to_metrics(self) -> dict:
        def delta(a, b):
            return None if a is None or b is None else round(a - b, 4)

        return {
            "kind": "phrase", "phrase_id": self.phrase_id, "lang": self.lang,
            "start": round(self.start, 3), "end": round(self.end, 3),
            "speech_end": round(self.speech_end, 3), "by_pause": self.by_pause,
            # 話し終わり → 確定の表示（無音で区切れたフレーズでは 0.7 秒の待ちを含む）
            "settle_latency": delta(self.settle_done_wall, self.speech_end_wall),
            "settle_queue_wait": delta(self.settle_start_wall, self.closed_wall),
            "settle_seconds": None if self.settle_seconds is None else round(self.settle_seconds, 4),
            "pending_count": len(self.pending_reads),
            "pending_read_median": _median(self.pending_reads),
            "pending_read_max": round(max(self.pending_reads), 4) if self.pending_reads else None,
            "pending_reads": [round(x, 4) for x in self.pending_reads],
            "pending_delay_median": _median(self.pending_delays),
            "chars": len(self.text),
            "settle_mode": self.settle_mode,
            "lid_seconds": None if self.lid_seconds is None else round(self.lid_seconds, 4),
            "lid_scores": self.lid_scores,
            "memory_gb": self.memory_gb,
        }


def _median(values: list[float]) -> float | None:
    return round(float(np.median(values)), 4) if values else None


class Pipeline:
    def __init__(self, segmenter: PhraseSegmenter, asr: dict[str, ASRBackend], worker,
                 sinks: list[Sink], lang: str = "ja", pending_source: str = "reread",
                 interval: float = 0.25, glossary=None, lid=None, lid_mode: str = "none",
                 lid_seconds: float = 1.0, tagger=None, clock: Callable[[], float] = time.monotonic):
        if pending_source not in ("reread", "nemotron_native", "none"):
            raise ValueError(f"pending.source {pending_source!r} is not implemented")
        if lid_mode == "ecapa" and lid is None or lid_mode == "nemotron_tag" and tagger is None:
            raise ValueError(f"lid {lid_mode!r} needs its model")
        self.segmenter = segmenter
        self.asr = asr
        self.worker = worker
        self.sinks = sinks
        self.lang = lang
        self.pending_source = pending_source
        self.interval = interval
        self.glossary = glossary  # GlossaryHook か None
        self.lid = lid  # 音声 → (言語, 詳細)
        self.lid_mode = lid_mode
        self.lid_samples = int(lid_seconds * SAMPLE_RATE)
        self.tagger = tagger  # nemotron_tag のときの Nemotron（transcribe(audio, None) で auto）
        self.clock = clock
        self._lock = threading.Lock()  # sink への受け渡しと記録をまとめて守る
        self._fed = 0
        self._feed_samples: list[int] = []
        self._feed_walls: list[float] = []
        self._phrase_id = 0
        self._last_issue = -1e9
        self._records: dict[int, PhraseRecord] = {}
        self._closed: set[int] = set()
        self._last_pending: dict[int, str] = {}
        self._langs: dict[int, str] = {}  # 言語判定の結果（ワーカーで書く）
        self._lid_issued: set[int] = set()
        self._last_lang = lang  # 直前に確定したフレーズの言語（ワーカーで書く）
        self._native: _NativeState | None = None
        self.finished_records: list[PhraseRecord] = []

    @property
    def phrase_count(self) -> int:
        """区切ったフレーズ（声の区間）の数。"""
        return self._phrase_id

    # -- input ------------------------------------------------------------------

    def feed(self, frame: np.ndarray) -> None:
        now = self.clock()
        self._fed += frame.size
        self._feed_samples.append(self._fed)
        self._feed_walls.append(now)
        for phrase in self.segmenter.push(frame):
            self._close(phrase, now)
        seg = self.segmenter
        if self._native is not None and (not seg.open or seg.start != self._native.start):
            self._drop_native()  # 雑音として捨てられたフレーズのストリーム
        if not seg.open:
            return
        phrase_id = self._phrase_id
        if (self.lid_mode == "ecapa" and phrase_id not in self._lid_issued
                and seg.speech >= self.lid_samples):
            self._issue_lid(phrase_id)
        if self.pending_source == "nemotron_native":
            self._feed_native(phrase_id, now)
        elif (self.pending_source == "reread" and seg.readable()
              and now - self._last_issue >= self.interval):
            self._last_issue = now
            self._issue_pending(now)

    def finish(self) -> None:
        """入力の終わり：残りを確定し、ワーカーが確定を処理し終えるまで待つ。"""
        phrase = self.segmenter.flush()
        if phrase is not None:
            self._close(phrase, self.clock())
        elif self._native is not None:
            self._drop_native()
        self.worker.drain()

    # -- language ---------------------------------------------------------------

    def _backend(self, lang: str) -> ASRBackend:
        return self.asr[lang]

    def _lang_of(self, phrase_id: int) -> str:
        """ワーカーの中で呼ぶ：判定済みならその言語、まだなら直前のフレーズの言語。"""
        if self.lid_mode == "none":
            return self.lang
        return self._langs.get(phrase_id, self._last_lang)

    def _issue_lid(self, phrase_id: int) -> None:
        self._lid_issued.add(phrase_id)
        audio = self.segmenter.audio.copy()  # 発話が lid_seconds 秒たまった所まで（間の無音を含む）

        def job():
            lang, detail = self.lid(audio)
            self._langs[phrase_id] = lang
            with self._lock:
                record = self._record(phrase_id)
                record.lid_seconds = detail.get("seconds")
                record.lid_scores = detail.get("scores")

        self.worker.submit_settle(job)  # 途中結果より先に、捨てずに処理する

    # -- reread -----------------------------------------------------------------

    def _issue_pending(self, now: float) -> None:
        phrase_id = self._phrase_id
        audio = self.segmenter.audio.copy()
        audio_end = (self.segmenter.start + audio.size) / SAMPLE_RATE
        fed_wall = now  # この時点までに入ってきた音声を読む

        def job():
            if phrase_id in self._closed:
                return  # 確定の読み直しに回ったので、途中結果は要らない
            if self.lid_mode == "nemotron_tag":
                result = self.tagger.transcribe(audio, None)
                if result.lang in ("ja", "en"):
                    self._langs[phrase_id] = result.lang
                lang, text = result.lang or self._lang_of(phrase_id), result.text
            else:
                lang = self._lang_of(phrase_id)
                text, result = self._read(audio, lang, settle=False)
            self._show_pending(phrase_id, lang, text, result.seconds, fed_wall, audio_end)

        self.worker.submit_pending(job)

    def _show_pending(self, phrase_id, lang, text, seconds, fed_wall, audio_end) -> None:
        done = self.clock()
        with self._lock:
            if phrase_id in self._closed:
                return
            record = self._record(phrase_id)
            record.pending_reads.append(seconds)
            record.pending_delays.append(done - fed_wall)
            if record.first_pending_wall is None:
                record.first_pending_wall = done
            previous = self._last_pending.get(phrase_id, "")
            self._last_pending[phrase_id] = text
            self._emit(Pending(phrase_id, lang, text, common_prefix_len(previous, text),
                               round(audio_end, 3)))

    def _read(self, audio: np.ndarray, lang: str, settle: bool):
        g = self.glossary
        result = self._backend(lang).transcribe(audio, lang, vocab=g.vocab(lang, settle) if g else None)
        text = g.apply(result.text, lang, settle) if g else result.text
        return text, result

    # -- native -----------------------------------------------------------------

    def _native_backend(self):
        if self.lid_mode == "nemotron_tag":
            backend = self.tagger
        elif self.lid_mode == "ecapa":
            backend = self.asr["ja"] if self.asr["ja"] is self.asr["en"] else None
        else:
            backend = self._backend(self.lang)
        if not getattr(backend, "supports_native_streaming", False):
            raise ValueError("pending.source nemotron_native needs Nemotron with mode: native "
                             "(and asr.ja / asr.en both nemotron when lid is used)")
        return backend

    def _feed_native(self, phrase_id: int, now: float) -> None:
        seg = self.segmenter
        if self._native is None:
            if self.lid_mode == "ecapa" and phrase_id not in self._langs:
                return  # 言語が決まってから流し始める（ストリームのプロンプトに言語を入れるため）
            self._native = _NativeState(phrase_id, seg.start)
        state = self._native
        backend = self._native_backend()
        audio = seg.audio
        if audio.size - state.pushed < backend.chunk_samples:
            return
        piece = audio[state.pushed :].copy()
        state.pushed = audio.size
        audio_end = (seg.start + audio.size) / SAMPLE_RATE

        def job():
            lang = None if self.lid_mode == "nemotron_tag" else self._lang_of(phrase_id)
            started = self.clock()
            text = backend.push(piece, lang)
            self._show_pending(phrase_id, lang or self._lang_of(phrase_id), self._post(text, lang),
                               self.clock() - started, now, audio_end)

        self.worker.submit_settle(job)  # 順に全部足す（捨てない）

    def _drop_native(self) -> None:
        backend = self._native_backend()
        self._native = None
        self.worker.submit_settle(backend.reset)

    def _post(self, text: str, lang: str | None) -> str:
        g = self.glossary
        return g.apply(text, lang, settle=False) if g and lang else text

    # -- settle -----------------------------------------------------------------

    def _close(self, phrase: Phrase, now: float) -> None:
        phrase_id = self._phrase_id
        self._phrase_id += 1
        with self._lock:
            self._closed.add(phrase_id)
            self._last_pending.pop(phrase_id, None)
            record = self._record(phrase_id)
            record.start = phrase.start / SAMPLE_RATE
            record.end = phrase.end / SAMPLE_RATE
            record.speech_end = phrase.speech_end / SAMPLE_RATE
            record.by_pause = phrase.by_pause
            record.speech_end_wall = self._wall_at(phrase.speech_end)
            record.closed_wall = now
        self._last_issue = -1e9  # 次のフレーズは読める長さになったらすぐ読む
        native = self._native if self._native is not None and self._native.phrase_id == phrase_id else None
        self._native = None
        if native is not None and native.pushed > phrase.audio.size:
            native_backend = self._native_backend()
            self.worker.submit_settle(native_backend.reset)  # 切った所より先を足してあるので使えない
            native = None
        rest = phrase.audio[native.pushed :].copy() if native is not None else None

        def job():
            start = self.clock()
            if native is not None:
                lang, text, result = self._settle_native(phrase_id, rest, phrase.audio)
            else:
                lang, text, result = self._settle_reread(phrase_id, phrase.audio)
            self._last_lang = lang
            done = self.clock()
            with self._lock:
                record.lang = lang
                record.settle_mode = "native" if native is not None else "reread"
                record.settle_start_wall = start
                record.settle_done_wall = done
                record.settle_seconds = done - start
                record.text = text
                record.memory_gb = round((current_bytes() or 0) / 1e9, 3)
                self._emit(Settled(phrase_id, lang, text, round(record.start, 3), round(record.end, 3),
                                   record.by_pause, record.speech_end_wall))
                self._emit(Metrics(record.to_metrics()))
                self.finished_records.append(self._records.pop(phrase_id))

        self.worker.submit_settle(job)

    def _settle_reread(self, phrase_id: int, audio: np.ndarray):
        if self.lid_mode != "nemotron_tag":
            lang = self._lang_of(phrase_id)
            text, result = self._read(audio, lang, settle=True)
            return lang, text, result
        tagged = self.tagger.transcribe(audio, None)
        lang = tagged.lang if tagged.lang in ("ja", "en") else self._last_lang
        backend = self._backend(lang)
        if backend is self.tagger and getattr(backend, "language", None) == "auto":
            return lang, self._post_settle(tagged.text, lang), tagged
        text, result = self._read(audio, lang, settle=True)
        return lang, text, result

    def _settle_native(self, phrase_id: int, rest: np.ndarray, audio: np.ndarray):
        backend = self._native_backend()
        lang = None if self.lid_mode == "nemotron_tag" else self._lang_of(phrase_id)
        if rest.size:
            backend.push(rest, lang)
        result = backend.finalize()
        if self.lid_mode == "nemotron_tag":
            lang = result.lang
            if lang not in ("ja", "en"):
                # ストリーミングの Nemotron は、英語では文末の句点とタグを出さない（transformers の
                # generate でも同じ。docs/step5_report.md）。タグがなければ、言語だけを読み直しで決める
                lang = self.tagger.transcribe(audio, None).lang
            if lang not in ("ja", "en"):
                lang = self._last_lang
        return lang, self._post_settle(result.text, lang), result

    def _post_settle(self, text: str, lang: str) -> str:
        g = self.glossary
        return g.apply(text, lang, settle=True) if g else text

    # -- helpers ----------------------------------------------------------------

    def _record(self, phrase_id: int) -> PhraseRecord:
        return self._records.setdefault(phrase_id, PhraseRecord(phrase_id))

    def _wall_at(self, sample: int) -> float | None:
        """セッションの sample 番目の音声が入ってきた時刻。"""
        i = bisect.bisect_left(self._feed_samples, sample)
        return self._feed_walls[i] if i < len(self._feed_walls) else None

    def _emit(self, event: Event) -> None:
        for sink in self.sinks:
            sink(event)


@dataclass
class _NativeState:
    phrase_id: int
    start: int  # フレーズの開始（セッションのサンプル）
    pushed: int = 0  # ストリームに足したフレーズの音声（サンプル）
