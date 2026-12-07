"""Hy-MT2 のプロンプト（モデルカードの公式テンプレートの英語版。tencent/Hy-MT2-1.8B-GGUF の README）。

- 用語：「Terminology」テンプレート（Reference the following translations: …）
- 文脈：「Structured Data 2」テンプレート（[Background Information] …）
- どちらもないとき：「Default Translation」テンプレート
- 両方あるときは、用語の参照を先に置き、続けて文脈のテンプレートにする（公式に組み合わせの例はない）。
- 文脈のテンプレートには、用語のテンプレートにある「訳文だけを出す」の一文（NOTE）を足した。公式のままだと
  en→ja の 60 文中 8 文で「提供された背景情報を考慮して、以下のように翻訳します。」のような前置きが付いた
  （足すと 0 文。docs/step6_report.md）。
言語名は英語のプロンプトなので英語で書く（カードの注記）。モデルに既定の system プロンプトはない。

プロンプトキャッシュ：llama-server は前の要求と先頭から一致する部分を使い回す。文脈も用語もないときは
指示文が先頭なので丸ごと使い回せる。文脈のあるときは公式の並び（文脈が先）のままにした：指示文を先頭に
移すと、背景情報まで訳してしまう（en→ja で 60 文中 58 文）。方向（ja→en / en→ja）ごとにスロットを分け、
方向が交互でもキャッシュが消えないようにする。
"""

from __future__ import annotations

LANGUAGE_NAMES = {"ja": "Japanese", "en": "English"}
NOTE = "Note that you must ONLY output the translated result without any additional explanation"


def build_prompt(text: str, target: str, terms: list[tuple[str, str]] = (), context: list[str] = ()) -> str:
    target_lang = LANGUAGE_NAMES[target]
    parts = []
    if terms:
        parts.append("Reference the following translations:\n"
                     + "\n".join(f"{src} translates to {tgt}" for src, tgt in terms))
    if context:
        parts.append("[Background Information]\n" + "\n".join(context))
        parts.append(f"Please translate the following text into {target_lang}, taking the provided "
                     f"background information into consideration. {NOTE}.\n\n[Source Text]\n{text}")
    elif terms:
        parts.append(f"Translate the following text into {target_lang}. {NOTE}:\n\n{text}")
    else:
        parts.append(f"Translate the following text into {target_lang}. Note that you should only output "
                     f"the translated result without any additional explanation:\n\n{text}")
    return "\n\n".join(parts)


def build_cat_prompt(text: str, target: str, terms: list[tuple[str, str]] = (), context: list[str] = ()) -> str:
    """CAT-Translate のプロンプト（モデルカードの Usage の形）。用語と文脈の書き方は公式にないので、
    まだ使わない（ステップ11）。"""
    source = "en" if target == "ja" else "ja"
    return f"Translate the following {LANGUAGE_NAMES[source]} text into {LANGUAGE_NAMES[target]}.\n\n{text}"
