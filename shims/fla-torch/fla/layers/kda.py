# Pure-PyTorch stand-in for flash-linear-attention 0.5.2's Kimi Delta Attention layer.
#
# Derived from flash-linear-attention (https://github.com/fla-org/flash-linear-attention),
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li, MIT License.
# The math follows fla 0.5.2's fla/layers/kda.py and the fused_recurrent_kda kernel
# (fla/ops/kda/fused_recurrent.py) with the arguments the layer passes:
# use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel, state_v_first.
"""KimiDeltaAttention without Triton, for CPU / MPS inference.

In eval mode fla runs every call of up to 64 tokens through its recurrent kernel; Haas
decodes one token at a time, so a step-by-step loop is all that is needed. Longer inputs
(and training mode) run through the same loop, which is mathematically the same as
fla's chunked kernel. Nothing is updated in place, so the layer can be traced for ONNX.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

L2NORM_EPS = 1e-6  # added to the sum of squares inside the sqrt, as in the kernel
SOFTPLUS_THRESHOLD = 20.0


class ShortConvolution(nn.Conv1d):
    """Depthwise causal convolution with a SiLU, and a cache of the last W inputs.

    The cache is ``[B, D, W]`` with the newest input last, as fla's decoding step keeps it:
    each step shifts it left, appends the input and sums it against the kernel.
    """

    def __init__(self, hidden_size: int, kernel_size: int, bias: bool = False,
                 activation: str | None = "silu", **_kwargs):
        super().__init__(hidden_size, hidden_size, kernel_size, groups=hidden_size,
                         bias=bias, padding=kernel_size - 1)
        if activation not in (None, "silu", "swish"):
            raise ValueError(f"activation {activation!r} is not supported")
        self.hidden_size = hidden_size
        self.activation = activation

    def forward(self, x: torch.Tensor, cache: torch.Tensor | None = None,
                output_final_state: bool = False, cu_seqlens=None, **_kwargs):
        if cu_seqlens is not None:
            raise NotImplementedError("variable-length batches are not supported")
        batch, _, dim = x.shape
        width = self.kernel_size[0]
        if cache is None:
            cache = x.new_zeros(batch, dim, width)
        # The W-1 previous inputs, then the new ones: [B, D, W-1+T].
        seq = torch.cat([cache[..., 1:].to(x.dtype), x.transpose(1, 2)], dim=-1)
        # Shifted multiply-adds instead of F.conv1d(groups=dim): PyTorch without oneDNN
        # (macOS arm64) runs a grouped conv one channel at a time, 20x slower here.
        steps = seq.shape[-1] - width + 1
        weight = self.weight[:, 0].to(seq.dtype)
        y = seq[..., :steps] * weight[:, :1]
        for k in range(1, width):
            y = y + seq[..., k : k + steps] * weight[:, k : k + 1]
        if self.bias is not None:
            y = y + self.bias.to(seq.dtype)[:, None]
        if self.activation is not None:
            y = F.silu(y)
        final = seq[..., -width:] if output_final_state else None
        return y.transpose(1, 2), final


class FusedRMSNormGated(nn.Module):
    """``rmsnorm(x) * weight * act(g)`` over the last dimension, computed in float32."""

    def __init__(self, hidden_size: int, elementwise_affine: bool = True, eps: float = 1e-5,
                 activation: str = "swish", **_kwargs):
        super().__init__()
        if activation not in ("swish", "silu", "sigmoid"):
            raise ValueError(f"Unsupported activation: {activation}")
        self.hidden_size = hidden_size
        self.eps = eps
        self.activation = activation
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(hidden_size))
        else:
            self.register_parameter("weight", None)
        self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor, g: torch.Tensor, **_kwargs) -> torch.Tensor:
        dtype = x.dtype
        x32, g32 = x.float(), g.float()
        y = x32 / torch.sqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * self.weight.float()
        if self.activation == "sigmoid":
            y = y * torch.sigmoid(g32)
        else:
            y = y * g32 * torch.sigmoid(g32)
        return y.to(dtype)


def recurrent_kda(q, k, v, g, beta, A_log, dt_bias, scale=None, initial_state=None,
                  output_final_state=False):
    """fused_recurrent_kda with the layer's options, as a loop over time.

    q, k: [B, T, H, K]; v: [B, T, HV, V]; g (raw, before the gate): [B, T, HV, K];
    beta (raw, before the sigmoid): [B, T, HV]. The state is [B, HV, V, K] (value first).
    Returns ``(o [B, T, HV, V] in v's dtype, final state in float32 or None)``.
    """
    dtype = v.dtype
    _, steps, num_heads, head_k = q.shape
    num_v_heads = v.shape[2]
    if scale is None:
        scale = head_k ** -0.5
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + L2NORM_EPS) * scale
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + L2NORM_EPS)
    if num_v_heads != num_heads:  # grouped value heads share their q/k head
        q = q.repeat_interleave(num_v_heads // num_heads, dim=2)
        k = k.repeat_interleave(num_v_heads // num_heads, dim=2)
    decay = -A_log.float().exp().view(num_v_heads, 1) * F.softplus(
        g + dt_bias.float().view(num_v_heads, head_k), threshold=SOFTPLUS_THRESHOLD)
    beta = torch.sigmoid(beta)

    if initial_state is None:
        state = q.new_zeros(q.shape[0], num_v_heads, v.shape[-1], head_k)
    else:
        state = initial_state.float()
    outputs = []
    for t in range(steps):
        k_t = k[:, t].unsqueeze(-2)  # [B, HV, 1, K]
        state = state * decay[:, t].exp().unsqueeze(-2)
        delta = (v[:, t] - (state * k_t).sum(-1)) * beta[:, t].unsqueeze(-1)  # [B, HV, V]
        state = state + delta.unsqueeze(-1) * k_t
        outputs.append((state * q[:, t].unsqueeze(-2)).sum(-1))
    o = torch.stack(outputs, dim=1).to(dtype)
    return o, (state if output_final_state else None)


class KimiDeltaAttention(nn.Module):
    """Same constructor, parameters, attributes and call contract as fla 0.5.2's layer."""

    def __init__(self, hidden_size: int = 2048, expand_v: float = 1, head_dim: int = 128,
                 num_heads: int = 16, num_v_heads: int | None = None, mode: str = "chunk",
                 use_short_conv: bool = True, allow_neg_eigval: bool = False,
                 safe_gate: bool = False, lower_bound: float | None = None,
                 conv_size: int = 4, conv_bias: bool = False, layer_idx: int | None = None,
                 norm_eps: float = 1e-5, **_kwargs):
        super().__init__()
        if allow_neg_eigval or safe_gate or lower_bound is not None:
            raise NotImplementedError(
                "allow_neg_eigval, safe_gate and lower_bound are not implemented in this shim")
        if mode not in ("chunk", "fused_recurrent"):
            raise ValueError(f"Not supported mode `{mode}`.")
        self.mode = mode
        self.allow_neg_eigval = allow_neg_eigval
        self.safe_gate = safe_gate
        self.lower_bound = lower_bound
        self.hidden_size = hidden_size
        self.expand_v = expand_v
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_v_heads = num_v_heads if num_v_heads is not None else num_heads
        self.head_k_dim = head_dim
        self.head_v_dim = int(head_dim * expand_v)
        self.key_dim = int(num_heads * self.head_k_dim)
        self.value_dim = int(self.num_v_heads * self.head_v_dim)
        self.layer_idx = layer_idx
        if not math.isclose(head_dim * expand_v, self.head_v_dim, rel_tol=1e-5):
            raise ValueError(f"expand_v={expand_v} does not give an integer head_v_dim")
        if self.num_v_heads % num_heads != 0:
            raise ValueError("num_v_heads must be divisible by num_heads")

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        if use_short_conv:
            self.q_conv1d = ShortConvolution(self.key_dim, conv_size, bias=conv_bias)
            self.k_conv1d = ShortConvolution(self.key_dim, conv_size, bias=conv_bias)
            self.v_conv1d = ShortConvolution(self.value_dim, conv_size, bias=conv_bias)
        self.gate_dim = int(self.num_v_heads * self.head_k_dim)
        self.f_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.gate_dim, bias=False),
        )
        self.b_proj = nn.Linear(hidden_size, self.num_v_heads, bias=False)
        # Values are overwritten by the checkpoint; fla's random init is not reproduced.
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.gate_dim))
        self.g_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.value_dim, bias=True),
        )
        self.o_norm = FusedRMSNormGated(self.head_v_dim, activation="sigmoid", eps=norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, attention_mask=None, past_key_values=None,
                use_cache: bool | None = False, output_attentions: bool | None = False,
                **kwargs):
        if attention_mask is not None or kwargs.get("cu_seqlens") is not None:
            raise NotImplementedError("padding masks and variable-length batches are not supported")
        batch, steps, _ = hidden_states.shape

        last_state = None
        if past_key_values is not None:
            if self.layer_idx is None:
                raise ValueError("layer_idx is required when a cache is passed")
            if len(past_key_values) > self.layer_idx:
                last_state = past_key_values[self.layer_idx]

        conv_states = (None, None, None)
        if self.use_short_conv:
            if last_state is not None and last_state.get("conv_state") is not None:
                conv_states = last_state["conv_state"]
            q, cq = self.q_conv1d(self.q_proj(hidden_states), conv_states[0], use_cache)
            k, ck = self.k_conv1d(self.k_proj(hidden_states), conv_states[1], use_cache)
            v, cv = self.v_conv1d(self.v_proj(hidden_states), conv_states[2], use_cache)
            conv_states = (cq, ck, cv)
        else:
            q = F.silu(self.q_proj(hidden_states))
            k = F.silu(self.k_proj(hidden_states))
            v = F.silu(self.v_proj(hidden_states))

        g = self.f_proj(hidden_states).view(batch, steps, self.num_v_heads, self.head_k_dim)
        beta = self.b_proj(hidden_states)
        q = q.view(batch, steps, self.num_heads, self.head_k_dim)
        k = k.view(batch, steps, self.num_heads, self.head_k_dim)
        v = v.view(batch, steps, self.num_v_heads, self.head_v_dim)

        recurrent_state = last_state.get("recurrent_state") if last_state is not None else None
        o, recurrent_state = recurrent_kda(
            q, k, v, g, beta, self.A_log, self.dt_bias,
            initial_state=recurrent_state, output_final_state=bool(use_cache))

        if past_key_values is not None:
            past_key_values.update(
                layer_idx=self.layer_idx,
                recurrent_state=recurrent_state,
                conv_state=conv_states if self.use_short_conv else None,
                offset=steps,
            )

        gate = self.g_proj(hidden_states).view(batch, steps, self.num_v_heads, self.head_v_dim)
        o = self.o_norm(o, gate).reshape(batch, steps, self.value_dim)
        return self.o_proj(o), None, past_key_values
