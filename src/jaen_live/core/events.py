"""コアが出すイベント。形はステップ10の WebSocket プロトコルと同じ（to_json がそのまま送る中身）。

- pending:     {type, phrase_id, lang, text, stable_len}
- settled:     {type, phrase_id, lang, text}
- translation: {type, sentence_id, src_lang, src, tgt}
- metrics:     {type, ...}
- status:      {type, ...}

それ以外の項目（時刻など）は、計測用に付けてよい（クライアントは知らない項目を無視する）。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Event:
    type = "event"

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, **asdict(self)}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass
class Pending(Event):
    type = "pending"
    phrase_id: int
    lang: str | None
    text: str
    stable_len: int  # 先頭から何文字が「ほぼ確定」か（直近2回の途中結果に共通する先頭部分）
    audio_end: float = 0.0  # この読みに含めた音声の終わり（セッションの秒）


@dataclass
class Settled(Event):
    type = "settled"
    phrase_id: int
    lang: str | None
    text: str
    start: float = 0.0  # フレーズの開始・終了（セッションの秒）
    end: float = 0.0
    by_pause: bool = True  # 間で区切れたか（False なら最大長で切った。文の途中のことが多い）
    speech_end_clock: float | None = None  # 話し終わりの時刻（パイプラインの clock。計測用）


@dataclass
class Translation(Event):
    type = "translation"
    sentence_id: int
    src_lang: str
    src: str
    tgt: str
    phrase_ids: list[int] = field(default_factory=list)


@dataclass
class Metrics(Event):
    type = "metrics"
    values: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, **self.values}


@dataclass
class Status(Event):
    type = "status"
    values: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, **self.values}
