"""語彙のブースト（jaen_live/asr/boosting.py）と、ONNX のデコードでの使い方のテスト。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from jaen_live.asr import boosting
from jaen_live.asr.onnx.tdt import greedy_tdt
from jaen_live.glossary.vocabulary import Vocabulary
from jaen_live.config import MODELS_DIR

BLANK = 4
DURATIONS = (0, 1, 2)


def test_tree_scores_follow_nemo_rules():
    tree = boosting.BoostingTree([[0, 1, 2]], vocab_size=BLANK)
    scores, nexts = tree.advance(tree.START)
    assert scores.tolist() == [1.0, 0.0, 0.0, 0.0]  # 語の頭だけ context_score
    s1 = int(nexts[0])
    scores, nexts = tree.advance(s1)
    assert scores[1] == pytest.approx(1 + math.log(2))  # 2つめは context_score＋log 2
    assert scores[0] == pytest.approx(0.0) and int(nexts[0]) == s1  # 外れたら足した点数を返して、頭から
    assert scores[3] == pytest.approx(-1.0) and int(nexts[3]) == tree.START
    s3 = int(tree.advance(int(tree.advance(s1)[1][1]))[1][2])
    scores, _ = tree.advance(s3)
    assert scores[0] == pytest.approx(1.0) and scores[3] == 0.0  # 語を言い終えたら点数は返さない


def test_tree_falls_back_to_a_shorter_word():
    tree = boosting.BoostingTree([[0, 1], [1, 2]], vocab_size=BLANK)
    after_01 = int(tree.advance(int(tree.advance(tree.START)[1][0]))[1][1])
    scores, _ = tree.advance(after_01)
    assert scores[2] == pytest.approx(1 + math.log(2))  # 「1」から始まる語の続きとして点数がつく


class SoftDecoderJoint:
    """(時刻, 直前のトークン) → {ラベル: 点数}。書いていないラベルは -10。長さは 1。"""

    def __init__(self, table):
        self.table = table
        self.calls = 0

    def initial_state(self):
        return ()

    def __call__(self, frame, token, state):
        self.calls += 1
        logits = np.full(BLANK + 1 + len(DURATIONS), -10.0, np.float32)
        for label, score in self.table.get((int(frame[0]), token), {BLANK: 0.0}).items():
            logits[label] = score
        logits[BLANK + 1 + 1] = 0.0
        return logits, state + (token,)


def frames(n):
    return np.arange(n, dtype=np.float32)[:, None]


TABLE = {
    (0, BLANK): {0: 0.0, 1: -0.5},  # 0 が勝つが、1 が近い
    (1, 0): {2: 0.0},
    (1, 1): {2: 0.0},
    (2, 2): {BLANK: 0.0, 3: -0.2},  # blank が勝つ。3 をブーストしても blank のまま
}


def test_boost_changes_only_non_blank_choices():
    booster = boosting.Booster(boosting.BoostingTree([[1], [3]], vocab_size=BLANK), alpha=1.0)
    assert greedy_tdt(SoftDecoderJoint(TABLE), frames(3), BLANK, DURATIONS)[0] == [0, 2]
    assert greedy_tdt(SoftDecoderJoint(TABLE), frames(3), BLANK, DURATIONS, booster=booster)[0] == [1, 2]


def test_replay_gives_the_same_tokens_with_fewer_calls():
    booster = boosting.Booster(boosting.BoostingTree([[1]], vocab_size=BLANK), alpha=1.0)
    fresh = SoftDecoderJoint(TABLE)
    expected = greedy_tdt(fresh, frames(3), BLANK, DURATIONS, booster=booster)[0]
    record = []
    greedy_tdt(SoftDecoderJoint(TABLE), frames(3), BLANK, DURATIONS, record=record)
    replayed = SoftDecoderJoint(TABLE)
    assert greedy_tdt(replayed, frames(3), BLANK, DURATIONS, booster=booster, replay=record)[0] == expected
    assert replayed.calls < fresh.calls  # 最初のステップは記録を使い、選びが変わってから呼ぶ
    unchanged = SoftDecoderJoint(TABLE)
    weak = boosting.Booster(boosting.BoostingTree([[1]], vocab_size=BLANK), alpha=0.1)
    assert greedy_tdt(unchanged, frames(3), BLANK, DURATIONS, booster=weak, replay=record)[0] == [0, 2]
    assert unchanged.calls == 0  # 何も変わらなければ呼ばない


def test_guard_keeps_only_changes_with_a_listed_word():
    vocab = Vocabulary({"Haas": ["ハース"]})
    assert boosting.guarded("ハスの話です", "ハースの話です", vocab) == "ハースの話です"
    assert boosting.guarded("今日は晴れ", "今日はハース晴れ", vocab) == "今日はハース晴れ"
    assert boosting.guarded("今日は晴れ", "今日は春", vocab) == "今日は晴れ"
    assert not boosting.has_speech(np.zeros(16000, np.float32))
    assert boosting.has_speech(np.r_[np.zeros(16000), 0.1 * np.ones(480)].astype(np.float32))


HAAS_ONNX = Path(MODELS_DIR) / "haas" / "Haas-ja-v1.0-onnx"
GLOSSARY = Path(__file__).resolve().parents[1] / "glossary" / "fleurs_test_eval.yaml"


@pytest.mark.skipif(not (HAAS_ONNX / "tokenizer.model").exists(), reason="Haas の ONNX のフォルダがない")
def test_tree_matches_nemo():
    """NeMo の GPUBoostingTreeModel（Haas の boosting.py と同じ作り方）と、全状態の点数と次の状態が同じ。"""
    pytest.importorskip("nemo")
    hb = pytest.importorskip("haas_asr.boosting")
    import sentencepiece as spm
    import torch
    from nemo.collections.asr.parts.context_biasing.boosting_graph_batched import (
        BoostingTreeModelConfig,
        GPUBoostingTreeModel,
    )
    from nemo.collections.asr.parts.context_biasing.context_graph_universal import ContextGraph
    from nemo.collections.common.tokenizers.sentencepiece_tokenizer import SentencePieceTokenizer

    from jaen_live.glossary.glossary import Glossary

    nemo_tok = SentencePieceTokenizer(str(HAAS_ONNX / "tokenizer.model"))
    sp = spm.SentencePieceProcessor(model_file=str(HAAS_ONNX / "tokenizer.model"))
    spellings = Glossary.load(GLOSSARY).ja_vocabulary().spellings
    forms = [f for s in spellings for f in hb.word_forms(nemo_tok, s)]
    assert forms == [f for s in spellings for f in boosting.word_forms(sp, s)]
    graph = ContextGraph(context_score=hb.CONTEXT_SCORE, depth_scaling=hb.DEPTH_SCALING)
    graph.build(token_ids=forms, phrases=[""] * len(forms), scores=[0.0] * len(forms))
    d = BoostingTreeModelConfig()
    model = GPUBoostingTreeModel.from_context_graph(
        context_graph=graph, vocab_size=nemo_tok.vocab_size, unk_score=d.unk_score,
        final_eos_score=d.final_eos_score, use_triton=False, uniform_weights=d.uniform_weights)
    tree = boosting.build_tree(sp, spellings, sp.get_piece_size())
    assert tree.num_states == model.num_states
    with torch.no_grad():
        scores, nexts = model.advance(torch.arange(model.num_states))
    for s in range(tree.num_states):
        mine_scores, mine_nexts = tree.advance(s)
        assert (mine_nexts == nexts[s].numpy()).all()
        np.testing.assert_allclose(mine_scores, scores[s].numpy(), atol=1e-5)
