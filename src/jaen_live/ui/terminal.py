"""ターミナルの字幕表示（rich）。コアのイベントを受け取る側の1つ。

確定は通常の色、途中は薄い色。途中結果のうち直近2回に共通する先頭部分（stable_len）は
少し濃くする。訳文は原文の下に字下げして出す。
"""

from __future__ import annotations

import threading

from rich.console import Console, Group
from rich.live import Live
from rich.text import Text

from jaen_live.core.events import Event, Pending, Settled, Status, Translation

STABLE = "grey62"
PENDING = "grey35"
BADGE = {"ja": "black on #d0a0a0", "en": "black on #a0b8d0"}


class TerminalView:
    def __init__(self, console: Console | None = None, keep: int = 14, live: bool | None = None):
        self.console = console or Console()
        self.keep = keep
        self._lock = threading.Lock()
        self._lines: list[Text] = []  # 確定した行（訳文を含む）
        self._pending: Pending | None = None
        self._status = ""
        use_live = self.console.is_terminal if live is None else live
        self._live = Live(console=self.console, auto_refresh=False, transient=False) if use_live else None

    def __enter__(self):
        if self._live:
            self._live.start()
        return self

    def __exit__(self, *exc):
        if self._live:
            self._render()
            self._live.stop()

    def __call__(self, event: Event) -> None:
        with self._lock:
            if isinstance(event, Pending):
                self._pending = event
            elif isinstance(event, Settled):
                if self._pending and self._pending.phrase_id <= event.phrase_id:
                    self._pending = None
                if event.text:
                    self._add(self._line(event.lang, Text(event.text)))
            elif isinstance(event, Translation):
                self._add(Text("    → ", style="dim") + Text(event.tgt, style="bold"))
            elif isinstance(event, Status):
                self._status = str(event.values.get("message", ""))
            else:
                return
            self._render()

    def _line(self, lang: str | None, body: Text) -> Text:
        badge = Text(f" {lang or '??'} ", style=BADGE.get(lang or "", "reverse"))
        return badge + Text(" ") + body

    def _add(self, line: Text) -> None:
        if self._live:
            self._lines.append(line)
            self._lines = self._lines[-self.keep :]
        else:
            # 折り返さない（rich は空白のない日本語の長い訳文を丸ごと次の行に送り、「→ 」だけの行が残る）
            self.console.print(line, soft_wrap=True)

    def _render(self) -> None:
        if not self._live:
            return
        parts = list(self._lines)
        if self._pending and self._pending.text:
            p = self._pending
            body = Text(p.text[: p.stable_len], style=STABLE) + Text(p.text[p.stable_len :], style=PENDING)
            parts.append(self._line(p.lang, body))
        if self._status:
            parts.append(Text(self._status, style="dim italic"))
        self._live.update(Group(*parts), refresh=True)
