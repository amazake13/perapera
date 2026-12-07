"""読みで照合する後処理（ASR の実装から独立。ONNX 版でも使う）。

ASR の出力を形態素に分け（fugashi + unidic-lite）、各形態素の読み（カタカナ）をつないだ列の中から
語彙の読みを探す。見つかった区間が形態素の切れ目と一致していれば、その表記に置き換える。

例：「新トラ行き」→ 読み シン|トラ|イキ → 「シントラ」が形態素の切れ目どおりに見つかる →「シントラ行き」

同音の普通の語（「方向」と語彙の「咆哮」など）を置き換えないように、置き換えるのは、区間が
2つ以上の形態素にまたがるとき（ASR が語を知らずに分けて書いた）か、区間に未知語・かなだけの語・
英数字が含まれるときだけにする。辞書にある1語だけの区間は置き換えない。

辞書に読みがない語（未知語）は、かなだけならその文字を、英数字なら小文字にしたものを読みとする。
それ以外の未知語（読めない漢字など）は照合の切れ目になる。
"""

from __future__ import annotations

from dataclasses import dataclass

from jaen_live.glossary.glossary import Glossary


def katakana(text: str) -> str:
    return "".join(chr(ord(c) + 0x60) if 0x3041 <= ord(c) <= 0x3096 else c for c in text)


def _is_kana(text: str) -> bool:
    return all("぀" <= c <= "ヿ" for c in text)


def _is_alnum(text: str) -> bool:
    return all(c.isascii() and c.isalnum() for c in text)


@dataclass
class _Token:
    start: int  # 元のテキストでの位置
    end: int
    reading: str | None
    plain_word: bool  # 辞書にある語で、かなだけでも英数字でもない


class ReadingMatcher:
    def __init__(self, glossary: Glossary, min_reading: int = 3):
        import fugashi

        self.tagger = fugashi.Tagger()
        # 読み（カタカナ）→ 表記。長い読みを先に試す
        entries: dict[str, str] = {}
        for term in glossary.terms:
            for reading in (*term.reading, term.ja):
                r = katakana(reading.replace(" ", "").replace("・", ""))
                if len(r) >= min_reading and (_is_kana(r) or _is_alnum(r.lower())):
                    entries.setdefault(r.lower() if _is_alnum(r.lower()) else r, term.ja)
        self.entries = sorted(entries.items(), key=lambda kv: -len(kv[0]))

    def _tokens(self, text: str) -> list[_Token]:
        tokens, pos = [], 0
        for word in self.tagger(text):
            surface = word.surface
            start = text.index(surface, pos)
            pos = start + len(surface)
            kana = getattr(word.feature, "kana", None)
            unknown = bool(getattr(word, "is_unk", False)) or not kana or kana == "*"
            if not unknown:
                reading = kana
            elif _is_kana(surface):
                reading = katakana(surface)
            elif _is_alnum(surface):
                reading = surface.lower()
            else:
                reading = None
            plain = not unknown and not _is_kana(surface) and not _is_alnum(surface)
            tokens.append(_Token(start, pos, reading, plain))
        return tokens

    def apply(self, text: str) -> str:
        if not self.entries or not text:
            return text
        tokens = self._tokens(text)
        out, i, last = [], 0, 0
        while i < len(tokens):
            matched = None
            for reading, write in self.entries:
                j, acc = i, ""
                while j < len(tokens) and tokens[j].reading is not None and len(acc) < len(reading):
                    acc += tokens[j].reading
                    j += 1
                    if acc == reading:
                        if j - i > 1 or not tokens[i].plain_word:
                            matched = (j, write)
                        break
                    if not reading.startswith(acc):
                        break
                if matched:
                    break
            if matched:
                j, write = matched
                span = text[tokens[i].start : tokens[j - 1].end]
                if span != write:
                    out += [text[last : tokens[i].start], write]
                    last = tokens[j - 1].end
                i = j
            else:
                i += 1
        return "".join(out) + text[last:]
