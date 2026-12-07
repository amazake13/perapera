# Ported from NVIDIA NeMo 2.7.3 (Copyright (c) 2025, NVIDIA CORPORATION), Apache License 2.0
# (third_party/NeMo-LICENSE), and from Haas-ASR rev acc614f, Apache License 2.0
# (third_party/Haas-ASR-LICENSE). Changes: rewritten with numpy for one stream, without PyTorch;
# the scores and the order of the states are the same (tests/test_boosting.py compares them with NeMo).
"""語彙のブースト（phrase boosting）を、PyTorch なしで（numpy で）行う。ONNX 版の Haas 用。

NeMo の GPU phrase boosting と同じ計算にしてある（ソースを読んで合わせた。NeMo 2.7）：
- 語のトークン列から木を作る：collections/asr/parts/context_biasing/context_graph_universal.py の
  ContextGraph.build と _fill_fail_output（Aho-Corasick の失敗の矢印つきの木）。
- 木を状態と矢印の表にする：boosting_graph_batched.py の BoostingTreeStorage と
  GPUBoostingTreeModel.from_context_graph。状態の番号の振り方も同じ。
- 各状態から全トークンの点数と次の状態を引く：submodules/ngram_lm/ngram_lm_batched.py の
  NGramGPULanguageModel._advance_pytorch（矢印がなければ、戻りの重みを足して失敗の先へ戻る）。
- デコードでの使い方（tdt.py の greedy_tdt）は transducer_decoding/tdt_label_looping.py と同じ：
  blank か否かはブーストなしで決め、blank でなければ「joint の出力＋α×点数」の最大のトークンを出す。

語の綴りをトークン列にする方法（word_forms）、音声に声があるか（has_speech）、ブーストで変わった所を
語ごとに採るガード（guarded）は、Haas-ASR（https://github.com/third-intelligence/Haas-ASR、rev acc614f）の
src/haas_asr/boosting.py から写した（Apache License 2.0、third_party/Haas-ASR-LICENSE）。
変えたこと：NeMo のトークナイザーの代わりに SentencePiece を直接使う（NeMo の SentencePieceTokenizer も
encode_as_ids・id_to_piece・piece_to_id を呼ぶだけ）。ロジックは変えていない。
"""

from __future__ import annotations

import difflib
import math
from collections import deque

import numpy as np

CONTEXT_SCORE = 1.0  # Haas の boosting.py と同じ
DEPTH_SCALING = 1.0
UNK_SCORE = 0.0  # NeMo の BoostingTreeModelConfig の既定
WORD_START = "▁"
SAMPLE_RATE = 16000
SPEECH_RMS = 0.012
SPEECH_FRAME = int(0.03 * SAMPLE_RATE)


class _Node:
    __slots__ = ("id", "token", "token_score", "node_score", "is_end", "level", "next", "fail")

    def __init__(self, id: int, token: int, token_score: float, node_score: float, is_end: bool, level: int):
        self.id = id
        self.token = token
        self.token_score = token_score
        self.node_score = node_score
        self.is_end = is_end
        self.level = level
        self.next: dict[int, _Node] = {}
        self.fail: _Node | None = None


def _build_graph(token_ids: list[list[int]], context_score: float, depth_scaling: float) -> tuple[_Node, int]:
    """ContextGraph.build と _fill_fail_output（uniform_weights=False、語ごとの点数なし）。"""
    root = _Node(0, -1, 0.0, 0.0, False, 0)
    root.fail = root
    num_nodes = 0
    for tokens in token_ids:
        node = root
        for i, token in enumerate(tokens):
            if token not in node.next:
                token_score = context_score * depth_scaling + math.log(i + 1) if i > 0 else context_score
                num_nodes += 1
                node.next[token] = _Node(num_nodes, token, token_score, node.node_score + token_score,
                                         i == len(tokens) - 1, i + 1)
            else:
                child = node.next[token]
                child.token_score = max(context_score, child.token_score)
                child.node_score = node.node_score + child.token_score
                child.is_end = i == len(tokens) - 1 or child.is_end
            node = node.next[token]
    queue = deque()
    for node in root.next.values():
        node.fail = root
        queue.append(node)
    while queue:
        current = queue.popleft()
        for token, node in current.next.items():
            fail = current.fail
            if token in fail.next:
                fail = fail.next[token]
            else:
                fail = fail.fail
                while token not in fail.next:
                    fail = fail.fail
                    if fail.token == -1:
                        break
                if token in fail.next:
                    fail = fail.next[token]
            node.fail = fail
            queue.append(node)
    return root, num_nodes


class BoostingTree:
    """語のトークン列の木。advance(state) で、全トークンの点数と次の状態を返す。"""

    START = 0

    def __init__(self, token_ids: list[list[int]], vocab_size: int,
                 context_score: float = CONTEXT_SCORE, depth_scaling: float = DEPTH_SCALING,
                 unk_score: float = UNK_SCORE):
        self.vocab_size = vocab_size
        root, num_nodes = _build_graph(token_ids, context_score, depth_scaling)
        # BoostingTreeStorage と同じ順（深さごと、(元の節の id, トークン) の順）で状態に番号を振る
        branches: dict[int, list[tuple[_Node, int, _Node]]] = {}
        queue, seen = deque([root]), {0}
        while queue:
            current = queue.popleft()
            for token, node in current.next.items():
                if node.id not in seen:
                    branches.setdefault(node.level, []).append((current, token, node))
                    queue.append(node)
        state_of = {0: self.START}
        self.arcs: list[dict[int, tuple[float, int]]] = [{}]  # 状態 → {トークン: (重み, 次の状態)}
        self.backoff_to = [self.START]
        self.backoff_w = [0.0]
        for level in sorted(branches):
            for start, token, node in sorted(branches[level], key=lambda b: (b[0].id, b[1])):
                state = len(self.arcs)
                state_of[node.id] = state
                self.arcs.append({})
                self.arcs[state_of[start.id]][token] = (node.token_score, state)
                self.backoff_to.append(state_of[node.fail.id])
                # 語の終わりからは戻りの重みを引かない（NeMo の uniform_weights=False のとき）
                self.backoff_w.append(0.0 if node.is_end else node.fail.node_score - node.node_score)
        self.unk_score = unk_score
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def num_states(self) -> int:
        return len(self.arcs)

    def advance(self, state: int) -> tuple[np.ndarray, np.ndarray]:
        """state から各トークンへ進んだときの (点数 [V], 次の状態 [V])。"""
        cached = self._cache.get(state)
        if cached is not None:
            return cached
        scores = np.zeros(self.vocab_size, np.float32)
        nexts = np.full(self.vocab_size, -1, np.int64)
        backoff = 0.0
        current = state
        while True:
            for token, (weight, to) in self.arcs[current].items():
                if nexts[token] < 0:
                    scores[token] = backoff + weight
                    nexts[token] = to
            if current == self.START:
                break
            backoff += self.backoff_w[current]
            current = self.backoff_to[current]
        # 始めの状態から語の頭でないトークンへは、点数 unk_score で始めの状態に留まる
        missing = nexts < 0
        scores[missing] = backoff + self.unk_score
        nexts[missing] = self.START
        self._cache[state] = (scores, nexts)
        return scores, nexts


class Booster:
    """デコードに渡すもの：木と強さ α。"""

    def __init__(self, tree: BoostingTree, alpha: float):
        self.tree = tree
        self.alpha = alpha

    def start(self) -> int:
        return BoostingTree.START

    def advance(self, state: int) -> tuple[np.ndarray, np.ndarray]:
        scores, nexts = self.tree.advance(state)
        return scores * self.alpha, nexts


def word_forms(sp, word: str) -> list[list[int]]:
    """語をブーストするトークン列：発話の途中の形（語頭の印なし）と、発話の頭の形（印あり）。
    印は単独のピース（▁ ハ ー ス）か、最初のピースにくっついている（▁大 和）。くっついていれば、印を除いた
    同じ文字のピース1つか、1文字ずつのピースに置き換える。"""
    ids = sp.encode_as_ids(word)
    first = sp.id_to_piece(ids[0]) if ids else ""
    if not first.startswith(WORD_START):
        return [ids]
    rest = first[len(WORD_START):]
    inside = _pieces(sp, [rest]) or _pieces(sp, list(rest)) if rest else []
    if inside is None or not inside + ids[1:]:
        return [ids]
    return [inside + ids[1:], ids]


def _pieces(sp, pieces: list[str]) -> list[int] | None:
    ids = [sp.piece_to_id(p) for p in pieces]
    return ids if [sp.id_to_piece(i) for i in ids] == pieces else None


def build_tree(sp, spellings, vocab_size: int) -> BoostingTree:
    """Haas の _compiled と同じく、各綴りを2つの形（word_forms）で木に入れる。"""
    contexts = [tokens for spelling in spellings for tokens in word_forms(sp, spelling)]
    return BoostingTree(contexts, vocab_size)


def has_speech(audio: np.ndarray, rms: float = SPEECH_RMS) -> bool:
    """30 ms の区切りのどれかが rms 以上の大きさか。"""
    audio = np.asarray(audio, dtype=np.float32).ravel()
    if not audio.size:
        return False
    padded = np.pad(audio, (0, -audio.size % SPEECH_FRAME))
    frames = padded.reshape(-1, SPEECH_FRAME)
    return bool((np.sqrt((frames**2).mean(axis=1)) >= rms).any())


def guarded(plain: str, boosted: str, vocabulary) -> str:
    """boosted（語彙あり）のうち、plain（語彙なし）と同じ所と、語彙の語を丸ごと含む変更だけを採る。
    それ以外は plain に戻す（音声の裏付けなしにブーストが始めた語や、語のあとで飛ばされた音声を戻す）。"""
    found = [(start, end) for start, end, _ in vocabulary.find(boosted)]
    matcher = difflib.SequenceMatcher(None, plain, boosted, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal" or (
            tag in ("replace", "insert") and any(s < j2 and e > j1 for s, e in found)
        ):
            out.append(boosted[j1:j2])
        elif tag == "delete" and i2 - i1 <= 1 and any(j1 in (s, e) for s, e in found):
            continue  # 語の綴りが1文字を吸い込むことがある（「ハスの」→「ハース」）
        else:
            out.append(plain[i1:i2])
    return "".join(out)
