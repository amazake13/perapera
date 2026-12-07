"""ONNX 実装の部品（モデルを使わない部分）のテスト。"""

from __future__ import annotations

import numpy as np
import pytest

from jaen_live.asr.onnx.tdt import greedy_tdt

BLANK = 3
DURATIONS = (0, 1, 2)


class FakeDecoderJoint:
    """時刻と直前のトークンから決まる出力を返す。状態は「入れたトークンの列」。"""

    def __init__(self, table):
        self.table = table  # (t, 直前のトークン) -> (ラベル, 長さの番号)
        self.calls = []

    def initial_state(self):
        return ()

    def __call__(self, frame, token, state):
        t = int(frame[0])
        self.calls.append((t, token, state))
        label, d = self.table.get((t, token), (BLANK, 1))
        logits = np.full(BLANK + 1 + len(DURATIONS), -10.0, np.float32)
        logits[label] = 0.0
        logits[BLANK + 1 + d] = 0.0
        return logits, state + (token,)


def frames(n):
    return np.arange(n, dtype=np.float32)[:, None]


def test_blank_with_zero_duration_advances_one_frame():
    dj = FakeDecoderJoint({(0, BLANK): (BLANK, 0), (1, BLANK): (1, 1)})
    tokens, stamps = greedy_tdt(dj, frames(3), BLANK, DURATIONS)
    assert tokens == [1] and stamps == [1]


def test_state_is_kept_on_blank_and_advanced_on_token():
    dj = FakeDecoderJoint({(0, BLANK): (2, 0), (0, 2): (BLANK, 2)})
    tokens, _ = greedy_tdt(dj, frames(4), BLANK, DURATIONS)
    assert tokens == [2]
    # 2 を出したあとは「blank, 2 を入れた状態」で、blank のあとも同じ状態のまま
    assert [c[2] for c in dj.calls] == [(), (BLANK,), (BLANK,), (BLANK,)]


def test_duration_jumps_frames():
    dj = FakeDecoderJoint({(0, BLANK): (0, 2), (2, 0): (1, 1)})
    tokens, stamps = greedy_tdt(dj, frames(4), BLANK, DURATIONS)
    assert tokens == [0, 1] and stamps == [0, 2]


def test_max_symbols_forces_next_frame():
    dj = FakeDecoderJoint({(0, BLANK): (1, 0), (0, 1): (1, 0)})
    tokens, stamps = greedy_tdt(dj, frames(2), BLANK, DURATIONS, max_symbols=3)
    assert tokens == [1, 1, 1] and stamps == [0, 0, 0]


def test_numpy_mel_matches_nemo(tmp_path):
    torch = pytest.importorskip("torch")
    features = pytest.importorskip("nemo.collections.asr.parts.preprocessing.features")
    from jaen_live.asr.onnx.features import NemoMel

    f = features.FilterbankFeatures(sample_rate=16000, n_window_size=400, n_window_stride=160, n_fft=512,
                                    nfilt=128, normalize="per_feature", dither=0.0).eval()
    np.savez(tmp_path / "features.npz", fb=f.fb.squeeze(0).numpy(), window=f.window.numpy(), n_fft=f.n_fft,
             hop_length=f.hop_length, preemph=f.preemph, log_zero_guard_value=float(f.log_zero_guard_value),
             pad_to=f.pad_to, normalize=f.normalize)
    mel = NemoMel(tmp_path / "features.npz")
    rng = np.random.default_rng(0)
    for n in (16000, 23456, 40001):
        audio = (rng.normal(0, 0.05, n) * np.sin(np.arange(n) / 300)).astype(np.float32)
        with torch.no_grad():
            ref, ref_len = f(torch.from_numpy(audio)[None], torch.tensor([n]))
        got, length = mel(audio)
        assert got.shape == tuple(ref.shape) and length == int(ref_len[0])
        assert np.abs(got - ref.numpy()).max() < 1e-3
