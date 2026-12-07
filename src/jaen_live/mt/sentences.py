"""確定テキストを文に分ける（ステップ6）。

- 文末：日本語は「。？！?!」、英語は「.?!」（後ろに閉じ括弧・引用符が続いてもよい）。
- 英語の「.」は、後ろが空白か終わりで、前の語が略語でも1文字でもないときだけ文末とする
  （U.S. / Mr. / George W. Bush / 3.5 で切らない。Parakeet は「U. S.」と空けて書くこともある）。
- 文末のない断片は保留して、次の確定（同じ言語）につなげる。言語が変わったら、保留分を1文として出す。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

JA_END = re.compile(r"[。？！?!]+[」』）)\"']*")
EN_END = re.compile(r"[.?!]+[\"')\]]*(?=\s|$)")
EN_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "vs", "etc", "inc", "ltd", "co", "corp",
    "no", "vol", "fig", "approx", "dept", "est", "gen", "gov", "lt", "col", "sgt", "rev", "jan", "feb",
    "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "e.g", "i.e", "u.s", "u.k",
}


@dataclass
class Sentence:
    text: str
    lang: str
    phrase_ids: list[int] = field(default_factory=list)
    held: bool = False  # 文末がないまま出したもの（言語が変わった・待ちすぎた・終わり）


def split(text: str, lang: str) -> tuple[list[str], str]:
    """（文末で終わる文のリスト, 残りの断片）。"""
    if lang == "ja":
        ends = [m.end() for m in JA_END.finditer(text)]
    else:
        ends = []
        for m in EN_END.finditer(text):
            if m.group().startswith(".") and len(m.group().rstrip("\"')]")) == 1:
                word = re.search(r"(\S+)$", text[: m.start()])
                w = word.group(1).lower() if word else ""
                if len(w) <= 1 or w.rstrip(".") in EN_ABBREVIATIONS:
                    continue
            ends.append(m.end())
    out, begin = [], 0
    for end in ends:
        if s := text[begin:end].strip():
            out.append(s)
        begin = end
    return out, text[begin:].strip()


def join(a: str, b: str, lang: str) -> str:
    if not a:
        return b
    return a + b if lang == "ja" else f"{a} {b}"


class SentenceBuffer:
    def __init__(self):
        self.text = ""
        self.lang: str | None = None
        self.phrase_ids: list[int] = []

    def add(self, phrase_id: int, lang: str, text: str) -> list[Sentence]:
        out = self.flush() if self.text and lang != self.lang else []
        ids = self.phrase_ids + [phrase_id]
        sentences, rest = split(join(self.text, text.strip(), lang), lang)
        for s in sentences:
            out.append(Sentence(s, lang, ids))
            ids = [phrase_id]  # 2つ目からは、このフレーズだけでできた文
        self.text, self.lang = rest, lang
        self.phrase_ids = ids if rest else []
        return out

    def flush(self) -> list[Sentence]:
        out = [Sentence(self.text, self.lang, self.phrase_ids, held=True)] if self.text else []
        self.text, self.phrase_ids = "", []
        return out

    @property
    def holding(self) -> bool:
        return bool(self.text)
