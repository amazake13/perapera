import pytest

torch = pytest.importorskip("torch")  # onnx だけの環境（Windows）では飛ばす

from jaen_live.asr.nemo.torch_cpu import speed_up_depthwise_convs  # noqa: E402


def test_depthwise_patch_matches_conv1d():
    torch.manual_seed(0)
    for conv in (torch.nn.Conv1d(64, 64, 9, groups=64, padding=4, bias=False),
                 torch.nn.Conv1d(32, 32, 4, groups=32, padding=0)):
        x = torch.randn(2, conv.in_channels, 40)
        ref = conv(x)
        assert speed_up_depthwise_convs(conv) == 1
        torch.testing.assert_close(conv(x), ref, atol=1e-5, rtol=1e-5)


def test_depthwise_patch_matches_conv2d():
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16)
    x = torch.randn(2, 16, 33, 20)
    ref = conv(x)
    assert speed_up_depthwise_convs(conv) == 1
    torch.testing.assert_close(conv(x), ref, atol=1e-5, rtol=1e-5)


def test_depthwise_patch_skips_other_convs():
    convs = torch.nn.Sequential(torch.nn.Conv1d(8, 16, 3), torch.nn.Conv1d(8, 8, 3, groups=8, stride=2),
                                torch.nn.Conv2d(8, 8, 3, groups=2))
    assert speed_up_depthwise_convs(convs) == 0
