"""ASR で語彙をどう使うか（設定の glossary.asr と glossary.pending）。

- asr: none / boost / post / boost+post
  - boost：ASR 自身に語彙を渡す（Haas なら NeMo の phrase boosting。ONNX 版は asr/boosting.py の同じ計算）。
  - post：ASR の出力を読みで照合して置き換える（reading_match.py。実装に依らない）。
- pending: false なら確定の読み直しだけに使う（既定）。true なら途中結果にも使う。

いまは日本語だけ。英語（Parakeet）はステップ5で足す。
"""

from __future__ import annotations

from jaen_live.glossary.glossary import Glossary

METHODS = ("none", "boost", "post", "boost+post")


class GlossaryHook:
    def __init__(self, glossary: Glossary, method: str = "boost", pending: bool = False):
        if method not in METHODS:
            raise ValueError(f"glossary.asr must be one of {METHODS}, got {method!r}")
        self.glossary = glossary
        self.method = method
        self.pending = pending
        self._matcher = None
        if "post" in method:
            from jaen_live.glossary.reading_match import ReadingMatcher

            self._matcher = ReadingMatcher(glossary)

    def _active(self, lang: str, settle: bool) -> bool:
        return lang == "ja" and (settle or self.pending)

    def vocab(self, lang: str, settle: bool):
        if "boost" in self.method and self._active(lang, settle):
            return self.glossary.ja_vocabulary()
        return None

    def apply(self, text: str, lang: str, settle: bool) -> str:
        if self._matcher is not None and self._active(lang, settle):
            return self._matcher.apply(text)
        return text
