"""語彙ファイル（ASR と翻訳で共有する）。YAML か JSON：

    terms:
      - ja: シントラ            # 日本語の表記（字幕に出す形）
        reading: [しんとら]     # Haas が書きうる読み（かな）。省略可
        en: Sintra              # 英語の表記（英語の字幕、翻訳の用語）
      - ja: カボ・ダ・ロカ
        reading: [かぼだろか]
        en: Cabo da Roca

- 日本語 ASR には ja と reading を Vocabulary（Haas の boosting と同じ形）として渡す。
- 翻訳には、その文に出てくる語の (原語, 訳語) の組だけを渡す。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from jaen_live.glossary.vocabulary import Vocabulary


@dataclass(frozen=True)
class Term:
    ja: str
    en: str | None = None
    reading: tuple[str, ...] = field(default_factory=tuple)


# boosting の強さの既定。Haas の既定は 2 だが、FLEURS test の評価（docs/step4_report.md）で
# 2 は語の取りこぼしが 12/132 と少ない代わりに、ない語を 5 回書いた（「ニュースサイト」→「ニューオリンズ」など）。
# 1 は取りこぼし 17/132、誤挿入 0。字幕では誤った固有名詞のほうが害が大きいので 1 にする。
DEFAULT_ALPHA = 1.0


class Glossary:
    def __init__(self, terms: list[Term], alpha: float = DEFAULT_ALPHA):
        self.terms = terms
        self.alpha = alpha
        self._ja_vocab: Vocabulary | None = None

    @classmethod
    def load(cls, path: str | Path) -> Glossary:
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".json":
            data = json.loads(text)
        else:
            import yaml

            data = yaml.safe_load(text)
        return cls.from_dict(data or {})

    @classmethod
    def from_dict(cls, data: dict) -> Glossary:
        """{"terms": [{"ja", "en", "reading"}], "alpha"} から作る（ファイルと同じ形）。"""
        terms = []
        for item in data.get("terms", []):
            reading = item.get("reading") or []
            if isinstance(reading, str):
                reading = [reading]
            terms.append(Term(item["ja"], item.get("en"), tuple(reading)))
        return cls(terms, alpha=float(data.get("alpha", DEFAULT_ALPHA)))

    def __len__(self) -> int:
        return len(self.terms)

    def ja_vocabulary(self) -> Vocabulary:
        if self._ja_vocab is None:
            words: dict[str, list[str]] = {}
            for t in self.terms:
                words.setdefault(t.ja, []).extend(t.reading)
            self._ja_vocab = Vocabulary(words, alpha=self.alpha)
        return self._ja_vocab

    def terms_in(self, text: str, src_lang: str) -> list[tuple[str, str]]:
        """text（src_lang）に出てくる語の (原語, 訳語)。翻訳のプロンプトに入れる用。"""
        pairs = []
        if src_lang == "ja":
            found = {write for _, _, write in self.ja_vocabulary().find(text)}
            for t in self.terms:
                if t.en and (t.ja in found or t.ja in text):
                    pairs.append((t.ja, t.en))
        else:
            for t in self.terms:
                if t.en and re.search(rf"(?<![A-Za-z]){re.escape(t.en)}(?![A-Za-z])", text, re.I):
                    pairs.append((t.en, t.ja))
        return list(dict.fromkeys(pairs))
