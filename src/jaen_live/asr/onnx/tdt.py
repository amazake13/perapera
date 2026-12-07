"""TDT（Token-and-Duration Transducer）の貪欲デコード、バッチ1、numpy。

NeMo の既定（greedy_batch の label looping、tdt_label_looping.py）と同じ規則で動かす：
- 予測ネットワークの初期入力は blank（blank_as_pad なので埋め込みは 0）、状態は 0。
- joint の出力をトークン（blank を含む）と長さに分けて、それぞれ argmax。
- blank なら長さが 0 でも 1 進める。予測ネットワークの状態はそのまま。
- blank 以外なら出力し、そのトークンを入れたあとの状態に進める。長さだけ時刻を進める。
- 同じ時刻で max_symbols 個出したら、時刻を1つ進める。
onnx-asr（MIT）の TDT デコードも同じ形（onnx_asr/asr.py の _decoding）。

予測ネットワークと joint は NeMo の model.export() の decoder_joint 形式の ONNX で計算する：
入力 encoder_outputs [1, D, 1]、targets [1, 1]、target_length [1]、input_states_1/2 [L, 1, W]、
出力 outputs [1, 1, 1, V+1+len(durations)]、prednet_lengths、output_states_1/2。
状態の形はモデルで違う（Parakeet は LSTM の (h, c) で W=640、Haas は KDA の状態を詰めて W=20480）が、
ループは同じ。
"""

from __future__ import annotations

import numpy as np


class DecoderJoint:
    def __init__(self, session):
        self.session = session
        shapes = {i.name: i.shape for i in session.get_inputs()}
        types = {i.name: i.type for i in session.get_inputs()}
        self.state_shapes = [(shapes[n][0], 1, shapes[n][2]) for n in ("input_states_1", "input_states_2")]
        self.target_dtype = np.int64 if "int64" in types["targets"] else np.int32
        self.length_dtype = np.int64 if "int64" in types["target_length"] else np.int32
        self._one = np.ones(1, self.length_dtype)

    def initial_state(self) -> tuple[np.ndarray, np.ndarray]:
        return tuple(np.zeros(s, np.float32) for s in self.state_shapes)

    def __call__(self, frame: np.ndarray, token: int, state):
        out, s1, s2 = self.session.run(
            ["outputs", "output_states_1", "output_states_2"],
            {"encoder_outputs": frame[None, :, None], "targets": np.array([[token]], self.target_dtype),
             "target_length": self._one, "input_states_1": state[0], "input_states_2": state[1]})
        return out.reshape(-1), (s1, s2)


def greedy_tdt(decoder_joint: DecoderJoint, encoded: np.ndarray, blank: int,
               durations: tuple[int, ...], max_symbols: int | None = 10, booster=None,
               record: list | None = None, replay: list | None = None) -> tuple[list[int], list[int]]:
    """encoded [T, D] → (トークン列, 各トークンの時刻（エンコーダのフレーム）)。

    booster（jaen_live.asr.boosting.Booster）を渡すと語彙をブーストする。NeMo の label looping と同じく、
    blank か否かはブーストなしで決め、blank でなければ「joint の出力＋α×点数」の最大のトークンを出す
    （joint の出力が log_softmax の前か後かは、トークンの間の大小を変えないので結果に関わらない）。

    record に空のリストを渡すと、各ステップの joint の出力（と、トークンを出したときの状態）を残す。
    同じ encoded をブーストして読み直すとき、それを replay に渡すと、選ぶトークンが前と同じ間は
    ONNX を呼ばずに使い回す（ブーストで何も変わらない発話では、2回目はほぼただになる）。
    decoder_joint の返す状態は、入力の last を読んだあとの状態で、出すトークンには依らない。
    blank か否かもブーストで変わらないので、blank のステップの状態は残さなくてよい。
    """
    tokens: list[int] = []
    stamps: list[int] = []
    state = decoder_joint.initial_state()
    last = blank
    t = 0
    at_t = 0  # いまの時刻で出したトークンの数
    step_i = 0
    in_sync = replay is not None
    if booster is not None:
        boost_state = booster.start()
        boost_scores, boost_next = booster.advance(boost_state)
    while t < len(encoded):
        if in_sync and step_i < len(replay):
            logits, new_state = replay[step_i]
        else:
            in_sync = False
            logits, new_state = decoder_joint(encoded[t], last, state)
        step_i += 1
        label = int(np.argmax(logits[: blank + 1]))
        if record is not None:
            record.append((logits, new_state if label != blank else None))
        step = durations[int(np.argmax(logits[blank + 1:]))]
        if label == blank:
            t += max(step, 1)
            at_t = 0
            continue
        if booster is not None:
            boosted = int(np.argmax(logits[:blank] + boost_scores))
            if boosted != label:
                in_sync = False  # 次からは入力のトークンが前と違う
                label = boosted
        tokens.append(label)
        stamps.append(t)
        last, state = label, new_state
        if booster is not None:
            boost_state = int(boost_next[label])
            boost_scores, boost_next = booster.advance(boost_state)
        if step > 0:
            t += step
            at_t = 0
        else:
            at_t += 1
            if max_symbols is not None and at_t >= max_symbols:
                t += 1
                at_t = 0
    return tokens, stamps
