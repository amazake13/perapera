"""PyTorch の CPU 実行を速くする差し替え。oneDNN（mkldnn）がない環境（macOS arm64 の
公式ビルドなど）でだけ当てる。

oneDNN がないと、groups=チャネル数の depthwise 畳み込みが1チャネルずつの遅い経路
（`_slow_conv2d_forward`）で計算され、Haas のエンコーダの24層ぶんで1回数百 ms かかる。
同じ計算をずらして掛けて足す形に置き換える（float32 の和の順序だけが変わる）。
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F
from torch import nn


def needs_depthwise_patch(device: str | torch.device) -> bool:
    return torch.device(device).type == "cpu" and not torch.backends.mkldnn.is_available()


def _depthwise_conv1d(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):
    pad = self.padding[0]
    if pad:
        x = F.pad(x, (pad, pad))
    width = weight.shape[-1]
    steps = x.shape[-1] - width + 1
    w = weight[:, 0]
    y = x[..., :steps] * w[:, :1]
    for k in range(1, width):
        y = y + x[..., k : k + steps] * w[:, k : k + 1]
    if bias is not None:
        y = y + bias[:, None]
    return y


def _depthwise_conv2d(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):
    batch, channels, height, width = x.shape
    kh, kw = weight.shape[-2:]
    (ph, pw), (sh, sw) = self.padding, self.stride
    out_h = (height + 2 * ph - kh) // sh + 1
    out_w = (width + 2 * pw - kw) // sw + 1
    patches = F.unfold(x, (kh, kw), padding=(ph, pw), stride=(sh, sw))  # [B, C*kh*kw, L]
    patches = patches.view(batch, channels, kh * kw, out_h * out_w)
    y = (patches * weight.reshape(channels, kh * kw, 1)).sum(2)
    if bias is not None:
        y = y + bias[:, None]
    return y.view(batch, channels, out_h, out_w)


def _is_depthwise(module: nn.Module, kind: type, dims: int) -> bool:
    return (
        isinstance(module, kind)
        and module.groups > 1
        and module.groups == module.in_channels == module.out_channels
        and module.dilation == (1,) * dims
        and module.padding_mode == "zeros"
        and not isinstance(module.padding, str)
    )


def speed_up_depthwise_convs(model: nn.Module) -> int:
    """model の中の depthwise 畳み込み（Conv1d は stride 1、Conv2d は stride 任意。dilation 1・
    ゼロ埋め）を差し替える。差し替えた数を返す。"""
    count = 0
    for module in model.modules():
        if _is_depthwise(module, nn.Conv1d, 1) and module.stride == (1,):
            module._conv_forward = types.MethodType(_depthwise_conv1d, module)
        elif _is_depthwise(module, nn.Conv2d, 2):
            module._conv_forward = types.MethodType(_depthwise_conv2d, module)
        else:
            continue
        count += 1
    return count
