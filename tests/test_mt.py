import time

from jaen_live.core.events import Metrics, Settled, Translation
from jaen_live.mt.prompts import build_cat_prompt, build_prompt
from jaen_live.mt.sentences import SentenceBuffer, split
from jaen_live.mt.translator import Translator


def test_split_japanese():
    assert split("今日は晴れ。明日は？雨かも", "ja") == (["今日は晴れ。", "明日は？"], "雨かも")
    assert split("「行く！」と言った。", "ja") == (["「行く！」", "と言った。"], "")


def test_split_english_keeps_abbreviations_and_initials():
    text = "U.S. President George W. Bush welcomed it. Mr. Smith paid 3.5 dollars! Then"
    assert split(text, "en") == (["U.S. President George W. Bush welcomed it.",
                                  "Mr. Smith paid 3.5 dollars!"], "Then")
    assert split("U. S. President spoke.", "en") == (["U. S. President spoke."], "")


def test_buffer_joins_fragment_and_flushes_on_language_change():
    b = SentenceBuffer()
    assert b.add(0, "ja", "警察によれば、運転手が") == []
    out = b.add(1, "ja", "告訴される可能性は低い。次は")
    assert [(s.text, s.phrase_ids) for s in out] == [("警察によれば、運転手が告訴される可能性は低い。", [0, 1])]
    out = b.add(2, "en", "Hello there.")
    assert [(s.text, s.lang, s.held) for s in out] == [("次は", "ja", True), ("Hello there.", "en", False)]


def test_prompt_templates():
    assert build_prompt("こんにちは", "en").startswith("Translate the following text into English. Note that "
                                                     "you should only output")
    p = build_prompt("シントラへ行く。", "en", terms=[("シントラ", "Sintra")], context=["前の文。"])
    assert p.startswith("Reference the following translations:\nシントラ translates to Sintra\n\n"
                        "[Background Information]\n前の文。\n\nPlease translate")
    assert p.endswith("[Source Text]\nシントラへ行く。")


def test_cat_prompt_is_the_model_card_form():
    assert build_cat_prompt("こんにちは。", "en") == "Translate the following Japanese text into English.\n\nこんにちは。"
    assert build_cat_prompt("Hi.", "ja", terms=[("a", "b")], context=["x"]) == (
        "Translate the following English text into Japanese.\n\nHi.")


class FakeClient:
    def __init__(self):
        self.prompts = []

    def chat(self, prompt, slot=None):
        self.prompts.append((prompt, slot))
        return f"T{len(self.prompts)}", {"cache_n": 0}


def test_translator_orders_sentences_and_uses_context():
    client, events = FakeClient(), []
    t = Translator(client, [events.append], context_sentences=1, hold_seconds=0.05)
    t.start()
    t(Settled(0, "ja", "一つ目。二つ目の途中", by_pause=True, speech_end_clock=time.monotonic()))
    t(Settled(1, "ja", "の続き。", by_pause=True))
    t(Settled(2, "en", "Short fragment", by_pause=True))
    time.sleep(0.3)  # en の断片は hold_seconds 待ってから訳す
    t.close()
    tr = [e for e in events if isinstance(e, Translation)]
    assert [(e.src, e.tgt) for e in tr] == [("一つ目。", "T1"), ("二つ目の途中の続き。", "T2"),
                                         ("Short fragment", "T3")]
    assert "[Background Information]\n一つ目。" in client.prompts[1][0]  # 直前の同じ言語の文
    assert [slot for _, slot in client.prompts] == [0, 0, 1]
    m = [e.values for e in events if isinstance(e, Metrics)]
    assert m[2]["held"] and m[2]["translation_latency"] >= 0.05
    assert m[0]["speech_to_translation"] is not None


def test_translator_uses_the_given_prompt_builder():
    client, events = FakeClient(), []
    t = Translator(client, [events.append], context_sentences=1, prompt=build_cat_prompt)
    t.start()
    t(Settled(0, "ja", "一つ目。二つ目。", by_pause=True))
    t.close()
    assert [p for p, _ in client.prompts] == [build_cat_prompt("一つ目。", "en"), build_cat_prompt("二つ目。", "en")]


def test_onnx_model_name_resolves_under_models_dir():
    from pathlib import Path

    from jaen_live.core.app import onnx_mt_path

    config = {"models_dir": "/m", "mt": {"onnx": {"model": "CAT-Translate-0.8b-onnx-int4"}}}
    assert onnx_mt_path(config) == Path("/m/cat-translate/CAT-Translate-0.8b-onnx-int4")
    config["mt"]["onnx"]["model"] = "/x/y"
    assert onnx_mt_path(config) == Path("/x/y")
