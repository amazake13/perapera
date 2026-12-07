"""計測ログ：イベントを1行ずつ JSONL に書き、終わりに中央値と95パーセンタイルをまとめる。"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from jaen_live.core.events import Event, Metrics

SUMMARY_KEYS = ("settle_latency", "settle_seconds", "settle_queue_wait", "pending_read_median",
                "pending_delay_median", "translation_latency", "translation_seconds",
                "translation_queue_wait", "speech_to_translation")


class JsonlLog:
    def __init__(self, path: str | Path | None, clock=time.monotonic):
        self.path = Path(path) if path else None
        self.clock = clock
        self.started = clock()
        self._lock = threading.Lock()
        self._file = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.path, "w", encoding="utf-8")
        self.metrics: list[dict] = []

    def __call__(self, event: Event) -> None:
        row = {"t": round(self.clock() - self.started, 4), **event.to_dict()}
        with self._lock:
            if isinstance(event, Metrics):
                self.metrics.append(event.values)
            if self._file:
                self._file.write(json.dumps(row, ensure_ascii=False) + "\n")
                self._file.flush()

    def summary(self, kind: str = "phrase") -> dict:
        rows = [m for m in self.metrics if m.get("kind") == kind]
        out: dict = {"count": len(rows)}
        for key in SUMMARY_KEYS:
            values = [r[key] for r in rows if r.get(key) is not None]
            if key == "settle_latency":  # 無音で区切れたフレーズだけ（最大長で切ったものは除く）
                values = [r[key] for r in rows if r.get(key) is not None and r.get("by_pause")]
            if values:
                out[key] = {"median": round(float(np.median(values)), 3),
                            "p95": round(float(np.percentile(values, 95)), 3), "n": len(values)}
        return out

    def close(self, extra: dict | None = None) -> dict:
        summary = self.summary()
        if extra:
            summary.update(extra)
        with self._lock:
            if self._file:
                self._file.write(json.dumps({"t": round(self.clock() - self.started, 4),
                                             "type": "summary", **summary}, ensure_ascii=False) + "\n")
                self._file.close()
                self._file = None
        return summary
