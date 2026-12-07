from jaen_live.glossary.glossary import Glossary, Term
from jaen_live.glossary.reading_match import ReadingMatcher

GLOSSARY = Glossary([Term("シントラ", "Sintra", ("しんとら",)), Term("咆哮", "roar", ("ほうこう",)),
                     Term("NHK", "NHK", ("えぬえいちけー",))])


def test_reading_match_fixes_split_words_only():
    m = ReadingMatcher(GLOSSARY)
    assert m.apply("新トラ行きのバス") == "シントラ行きのバス"
    assert m.apply("nhkは報道した") == "NHKは報道した"
    assert m.apply("方向を変える") == "方向を変える"  # 辞書にある1語の同音語は置き換えない


def test_vocabulary_and_terms():
    vocab = GLOSSARY.ja_vocabulary()
    assert vocab.format("しんとらに行く") == "シントラに行く"
    assert GLOSSARY.terms_in("シントラ行きのバス", "ja") == [("シントラ", "Sintra")]
    assert GLOSSARY.terms_in("The bus to Sintra.", "en") == [("Sintra", "シントラ")]
    assert GLOSSARY.terms_in("Sintrax", "en") == []


def test_load_yaml(tmp_path):
    p = tmp_path / "g.yaml"
    p.write_text("terms:\n  - ja: シントラ\n    reading: しんとら\n    en: Sintra\n", encoding="utf-8")
    g = Glossary.load(p)
    assert g.terms == [Term("シントラ", "Sintra", ("しんとら",))]


class _EchoASR:
    """語彙を受け取ったかを記録し、決まった文字列を返す。"""

    def __init__(self):
        self.vocabs = []

    def transcribe(self, audio, lang=None, vocab=None):
        from jaen_live.asr.base import ASRResult

        self.vocabs.append(vocab)
        return ASRResult("新トラ行きのバス", lang, 0.001)


def test_hook_settle_only_by_default():
    from jaen_live.glossary.hook import GlossaryHook

    hook = GlossaryHook(GLOSSARY, "boost+post")
    assert hook.vocab("ja", settle=True) is GLOSSARY.ja_vocabulary()
    assert hook.vocab("ja", settle=False) is None
    assert hook.vocab("en", settle=True) is None
    assert hook.apply("新トラ行き", "ja", settle=True) == "シントラ行き"
    assert hook.apply("新トラ行き", "ja", settle=False) == "新トラ行き"
    both = GlossaryHook(GLOSSARY, "post", pending=True)
    assert both.vocab("ja", settle=True) is None
    assert both.apply("新トラ行き", "ja", settle=False) == "シントラ行き"


def test_pipeline_uses_glossary_on_settle():
    import time

    import numpy as np

    from jaen_live.audio.segmenter import PhraseSegmenter, SegmenterConfig
    from jaen_live.audio.vad import RmsGate
    from jaen_live.core.events import Pending, Settled
    from jaen_live.core.pipeline import Pipeline
    from jaen_live.core.worker import InferenceWorker
    from jaen_live.glossary.hook import GlossaryHook

    asr, events, worker = _EchoASR(), [], InferenceWorker()
    seg = PhraseSegmenter(RmsGate(0.012), SegmenterConfig())
    pipe = Pipeline(seg, {"ja": asr}, worker, [events.append], interval=0.25,
                    glossary=GlossaryHook(GLOSSARY, "boost+post"))
    t = np.arange(int(2.0 * 16000)) / 16000
    audio = np.concatenate([0.1 * np.sin(2 * np.pi * 220 * t), np.zeros(16000)]).astype(np.float32)
    for i in range(0, audio.size, 320):
        pipe.feed(audio[i : i + 320])
        time.sleep(0.004)
    pipe.finish()
    worker.close()
    assert [e.text for e in events if isinstance(e, Settled)] == ["シントラ行きのバス"]
    assert all(e.text == "新トラ行きのバス" for e in events if isinstance(e, Pending))
    assert asr.vocabs[-1] is GLOSSARY.ja_vocabulary()
    assert all(v is None for v in asr.vocabs[:-1])
