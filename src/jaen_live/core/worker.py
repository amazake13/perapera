"""推論を回す専用スレッド1本。

- 確定の読み直しはキューに積み、必ず順に処理する。途中結果より先に処理する。
- 途中結果の読み直しは「最新の1件だけを置く枠」に入れる。処理が追いつかないときは古い要求を
  上書きして捨てる（遅延を溜めない）。
- モデルの読み込みや空読みも call() でこのスレッドから行う（PyTorch は毎回別のスレッドから
  呼ぶと遅くなる。Haas の公式デモの inference.py のコメントを参照）。
"""

from __future__ import annotations

import concurrent.futures
import threading
import traceback
from collections import deque
from collections.abc import Callable

Job = Callable[[], None]


class InferenceWorker:
    def __init__(self, on_error: Callable[[BaseException], None] | None = None):
        self._cond = threading.Condition()
        self._settles: deque[Job] = deque()
        self._calls: deque[tuple[Callable, concurrent.futures.Future]] = deque()
        self._pending: Job | None = None
        self._busy = False
        self._closed = False
        self.dropped = 0  # 処理する前に上書きされた途中結果の要求の数
        self.on_error = on_error or (lambda e: traceback.print_exception(e))
        self._thread = threading.Thread(target=self._run, name="asr-worker", daemon=True)
        self._thread.start()

    def call(self, fn: Callable):
        """fn をこのスレッドで実行して結果を返す（他の要求より先に処理する）。"""
        future: concurrent.futures.Future = concurrent.futures.Future()
        with self._cond:
            self._calls.append((fn, future))
            self._cond.notify()
        return future.result()

    def submit_settle(self, job: Job) -> None:
        with self._cond:
            self._settles.append(job)
            self._cond.notify()

    def submit_pending(self, job: Job) -> None:
        with self._cond:
            if self._pending is not None:
                self.dropped += 1
            self._pending = job
            self._cond.notify()

    def idle(self) -> bool:
        with self._cond:
            return not (self._busy or self._settles or self._calls or self._pending)

    def drain(self, include_pending: bool = False) -> None:
        """確定の要求（include_pending なら途中結果も）を処理し終えるまで待つ。"""
        with self._cond:
            if not include_pending:
                self._pending = None
            self._cond.wait_for(lambda: not (self._busy or self._settles or self._calls
                                              or self._pending))

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._pending = None
            self._cond.notify_all()
        self._thread.join(timeout=10)

    def _next(self):
        with self._cond:
            self._cond.wait_for(lambda: self._closed or self._calls or self._settles
                                or self._pending)
            if self._closed:
                return None
            self._busy = True
            if self._calls:
                return self._calls.popleft()
            if self._settles:
                return self._settles.popleft()
            job, self._pending = self._pending, None
            return job

    def _run(self) -> None:
        while (item := self._next()) is not None:
            try:
                if isinstance(item, tuple):
                    fn, future = item
                    try:
                        future.set_result(fn())
                    except BaseException as error:  # 呼び出し元に返す
                        future.set_exception(error)
                else:
                    item()
            except Exception as error:
                self.on_error(error)
            finally:
                with self._cond:
                    self._busy = False
                    self._cond.notify_all()
