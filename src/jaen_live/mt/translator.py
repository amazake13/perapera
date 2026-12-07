"""確定テキストを文に分け、llama-server で訳して Translation イベントを出す（ステップ6）。

パイプラインの sink の1つ。訳すのは専用のスレッド1本で、ASR の推論スレッドは止めない。文は届いた順に訳す。
- 文脈：同じ言語の直前の context_sentences 文（原文）。別の言語の文は入れない。
- 用語：その文に出てくる語彙の語だけ（Glossary.terms_in）。
- 文末のない断片は保留し、次の確定（同じ言語）につなげる。待つ長さ：
  - 間で区切れたフレーズの断片：hold_seconds（話者が文の途中で間を置いた場合。続きが来なければそれだけで訳す）
  - 最大長で切ったフレーズの断片：hold_cut_seconds（続きはすぐ後ろのフレーズにある）

計測（kind="translation" の Metrics）。時刻はパイプラインと同じ clock：
- translation_latency：その文を完成させた確定を受け取ってから、訳文を出すまで（待ち行列と保留を含む）
- translation_seconds：llama-server への要求1回の時間
- speech_to_translation：話し終わり（その文の最後のフレーズ）から訳文を出すまで
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from collections.abc import Callable

from jaen_live.core.events import Event, Metrics, Settled, Status, Translation
from jaen_live.mt.prompts import build_prompt
from jaen_live.mt.sentences import Sentence, SentenceBuffer

OTHER = {"ja": "en", "en": "ja"}


_FLUSH = object()


class Translator:
    def __init__(self, client, sinks: list[Callable[[Event], None]], glossary=None,
                 context_sentences: int = 2, hold_seconds: float = 2.0, hold_cut_seconds: float = 12.0,
                 slots: dict[str, int] | None = None, clock: Callable[[], float] = time.monotonic,
                 prompt: Callable[..., str] = build_prompt):
        self.client = client
        self.prompt = prompt
        self.sinks = sinks
        self.glossary = glossary
        self.hold_seconds = hold_seconds
        self.hold_cut_seconds = hold_cut_seconds
        self.slots = slots if slots is not None else {"ja": 0, "en": 1}
        self.clock = clock
        self._history = {lang: deque(maxlen=context_sentences) for lang in OTHER}
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._next_id = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="translator", daemon=True)
        self._thread.start()

    def __call__(self, event: Event) -> None:
        if isinstance(event, Settled) and event.text and event.lang in OTHER:
            self._queue.put((self.clock(), event))

    def flush(self, timeout: float | None = None) -> None:
        """保留中の断片も訳し終えるまで待つ（スレッドは止めない。入力の区切りに使う）。"""
        if self._thread:
            done = threading.Event()
            self._queue.put((_FLUSH, done))
            done.wait(timeout)

    def close(self) -> None:
        """保留中の断片も訳してから止める。"""
        if self._thread:
            self._queue.put(None)
            self._thread.join()
            self._thread = None

    # -- thread -----------------------------------------------------------------

    def _run(self) -> None:
        buffer = SentenceBuffer()
        held: tuple[float, Settled] | None = None  # 断片を残した確定（受け取った時刻、イベント）
        while True:
            timeout = None
            if held is not None:
                wait = self.hold_seconds if held[1].by_pause else self.hold_cut_seconds
                timeout = max(0.0, held[0] + wait - self.clock())
            try:
                item = self._queue.get(timeout=timeout)
            except queue.Empty:
                for s in buffer.flush():
                    self._translate(s, *held)
                held = None
                continue
            if item is None:
                for s in buffer.flush():
                    self._translate(s, *held)
                return
            if item[0] is _FLUSH:
                for s in buffer.flush():
                    self._translate(s, *held)
                held = None
                item[1].set()
                continue
            received, event = item
            for s in buffer.add(event.phrase_id, event.lang, event.text):
                self._translate(s, *(held if s.held else (received, event)))
            held = (received, event) if buffer.holding else None

    def _translate(self, sentence: Sentence, received: float, settled: Settled) -> None:
        src = sentence.lang
        terms = self.glossary.terms_in(sentence.text, src) if self.glossary else []
        context = list(self._history[src])
        prompt = self.prompt(sentence.text, OTHER[src], terms, context)
        started = self.clock()
        try:
            text, timings = self.client.chat(prompt, slot=self.slots.get(src))
        except Exception as e:  # noqa: BLE001  訳せなくても字幕（原文）は止めない
            self._emit(Status({"message": f"translation failed: {e}"}))
            text, timings = "", {"error": str(e)}
        done = self.clock()
        self._history[src].append(sentence.text)
        sid, self._next_id = self._next_id, self._next_id + 1
        self._emit(Translation(sid, src, sentence.text, text, list(sentence.phrase_ids)))
        spoken = settled.speech_end_clock
        self._emit(Metrics({
            "kind": "translation", "sentence_id": sid, "src_lang": src, "chars": len(sentence.text),
            "held": sentence.held, "terms": len(terms), "context": len(context),
            "translation_latency": round(done - received, 4),
            "translation_seconds": round(done - started, 4),
            "translation_queue_wait": round(started - received, 4),
            "speech_to_translation": round(done - spoken, 4) if spoken is not None else None,
            "cache_n": timings.get("cache_n"), "prompt_n": timings.get("prompt_n"),
            "predicted_n": timings.get("predicted_n"), "error": timings.get("error"),
        }))

    def _emit(self, event: Event) -> None:
        for sink in self.sinks:
            sink(event)
