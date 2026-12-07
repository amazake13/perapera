"""shims/fla-torch の KDA を、fla 0.5.2 自身の純 PyTorch 参照実装（tests/_fla_naive.py）と突き合わせる。

参照実装は g・beta を活性化済みで受け取り、q/k を正規化せず、状態を [K, V] で持つ。
そこで、fla の fused_recurrent カーネルがカーネル内でやる前処理をこちらで済ませてから渡す。
"""

import pytest

torch = pytest.importorskip("torch")  # onnx だけの環境（Windows）では飛ばす
pytest.importorskip("fla")
pytest.importorskip("einops")
import torch.nn.functional as F  # noqa: E402

from fla.layers.kda import KimiDeltaAttention, recurrent_kda  # noqa: E402
from tests._fla_naive import naive_chunk_kda, naive_recurrent_kda  # noqa: E402

torch.manual_seed(0)
B, H, K = 2, 5, 64


def _inputs(steps, dtype=torch.float32):
    q = torch.randn(B, steps, H, K, dtype=dtype)
    k = torch.randn(B, steps, H, K, dtype=dtype)
    v = torch.randn(B, steps, H, K, dtype=dtype)
    g = torch.randn(B, steps, H, K, dtype=dtype)
    beta = torch.randn(B, steps, H, dtype=dtype)
    A_log = torch.log(torch.empty(H).uniform_(1, 16))
    dt_bias = torch.randn(H * K) * 0.5
    return q, k, v, g, beta, A_log, dt_bias


def _preprocessed(q, k, g, beta, A_log, dt_bias):
    """The kernel's in-kernel steps, done outside for the naive reference."""
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    gk = -A_log.exp().view(H, 1) * F.softplus(g + dt_bias.view(H, K), threshold=20.0)
    return q, k, gk, beta.sigmoid()


@pytest.mark.parametrize("steps", [1, 7, 64])
def test_matches_naive_recurrent(steps):
    q, k, v, g, beta, A_log, dt_bias = _inputs(steps)
    init = torch.randn(B, H, K, K)  # [B, HV, V, K]
    o, state = recurrent_kda(q, k, v, g, beta, A_log, dt_bias, initial_state=init,
                             output_final_state=True)
    qn, kn, gk, b = _preprocessed(q, k, g, beta, A_log, dt_bias)
    o_ref, s_ref = naive_recurrent_kda(qn, kn, v, gk, b, initial_state=init.transpose(-1, -2),
                                       output_final_state=True)
    torch.testing.assert_close(o, o_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(state, s_ref.transpose(-1, -2), atol=1e-5, rtol=1e-5)


def test_matches_naive_chunk():
    """The chunked form is a different algorithm: agreeing with it checks the recurrence."""
    q, k, v, g, beta, A_log, dt_bias = _inputs(128)
    o, state = recurrent_kda(q, k, v, g, beta, A_log, dt_bias, output_final_state=True)
    qn, kn, gk, b = _preprocessed(q, k, g, beta, A_log, dt_bias)
    o_ref, s_ref = naive_chunk_kda(qn, kn, v, gk, b, output_final_state=True, chunk_size=64)
    torch.testing.assert_close(o, o_ref, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(state, s_ref.transpose(-1, -2), atol=2e-4, rtol=2e-4)


class _Cache:
    """Haas's _LayerCache protocol (len, getitem, update)."""

    def __init__(self):
        self.states = []

    def __len__(self):
        return len(self.states)

    def __getitem__(self, i):
        return self.states[i]

    def update(self, layer_idx=0, offset=None, **state):
        while len(self.states) <= layer_idx:
            self.states.append({})
        self.states[layer_idx].update(state)


def _layer():
    layer = KimiDeltaAttention(hidden_size=640, num_heads=5, head_dim=64, expand_v=1.0,
                               conv_size=4, mode="chunk", use_short_conv=True, layer_idx=0)
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(0, 0.05)
        layer.A_log.copy_(torch.log(torch.empty(5).uniform_(1, 16)))
    return layer.eval()


def test_layer_steps_match_full_sequence():
    """Feeding one token at a time through the cache equals one pass over the sequence."""
    layer = _layer()
    x = torch.randn(2, 9, 640)
    with torch.no_grad():
        full, _, _ = layer(x, past_key_values=_Cache(), use_cache=True)
        cache, steps = _Cache(), []
        for t in range(x.shape[1]):
            out, _, cache = layer(x[:, t : t + 1], past_key_values=cache, use_cache=True)
            steps.append(out)
    torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=1e-5)


def test_layer_attributes_and_parameter_names():
    layer = _layer()
    assert (layer.num_v_heads, layer.head_k_dim, layer.head_v_dim) == (5, 64, 64)
    assert (layer.key_dim, layer.value_dim, layer.conv_size) == (320, 320, 4)
    shapes = {name: tuple(p.shape) for name, p in layer.state_dict().items()}
    assert shapes == {
        "q_proj.weight": (320, 640), "k_proj.weight": (320, 640), "v_proj.weight": (320, 640),
        "q_conv1d.weight": (320, 1, 4), "k_conv1d.weight": (320, 1, 4),
        "v_conv1d.weight": (320, 1, 4),
        "f_proj.0.weight": (64, 640), "f_proj.1.weight": (320, 64), "b_proj.weight": (5, 640),
        "A_log": (5,), "dt_bias": (320,),
        "g_proj.0.weight": (64, 640), "g_proj.1.weight": (320, 64), "g_proj.1.bias": (320,),
        "o_norm.weight": (64,), "o_proj.weight": (640, 320),
    }


def test_haas_prednet_state_round_trip():
    """Haas's prednet, stepping with its packed NeMo state, equals one pass over the labels."""
    from haas_asr.prednet import KDAConfig, KDAPredictionNetwork

    config = KDAConfig(num_heads=5, head_dim=64, expand_v=1.0, conv_size=4, final_norm=True)
    net = KDAPredictionNetwork(hidden_size=640, num_layers=2, config=config).eval()
    with torch.no_grad():
        for layer in net.layers:
            for p in layer.parameters():
                p.normal_(0, 0.05)
        y = torch.randn(6, 3, 640)  # time-first, as NeMo calls it
        full, _ = net(y)
        state, steps = None, []
        for t in range(y.shape[0]):
            out, state = net(y[t : t + 1], state)
            steps.append(out)
    torch.testing.assert_close(torch.cat(steps, dim=0), full, atol=1e-5, rtol=1e-5)
    assert state[0].shape == (2, 3, 20480) and state[1].shape == (2, 3, 20480)
