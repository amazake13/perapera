"""NeMo の TDT モデル（Haas、Parakeet）を ONNX 実装（asr/onnx/transducer.py）用のフォルダにする（ステップ8）。

1. features.npz（前処理の定数）、tokenizer.model、decoding.json を書く。
2. --export：NeMo の model.export() でエンコーダと decoder_joint を書き出す（Haas は fla の代わりの
   shims/fla-torch を入れた状態で。ONNX 版が既にある Parakeet では使わない）。
   エンコーダは 2 GB を超えるので、重みを encoder-model.onnx.data の1ファイルにまとめ直す。
3. --quantize：onnxruntime の動的量子化でエンコーダを INT8 にした encoder-model.int8.onnx を作る。

使い方：
  uv run --extra nemo python tools/export_onnx.py --model haas --out "$MODELS/haas/Haas-ja-v1.0-onnx" --export --quantize
  uv run --extra nemo python tools/export_onnx.py --model parakeet --out "$MODELS/parakeet/parakeet-tdt-0.6b-v2-onnx"
  uv run --extra nemo python tools/export_onnx.py --model nemotron \
      --out "$MODELS/nemotron/nemotron-3.5-asr-streaming-0.6b-onnx-int4"

Nemotron（onnx-community の int4 版を使う）では、asr/onnx/nemotron.py が使う features.npz（transformers の
特徴量抽出の定数）、prompts.json（言語プロンプトの番号）、tokenizer.hf.json（transformers 版の
tokenizer.json。ONNX 版に付いている tokenizer.json は tokenizers 0.23 で読めない）を書くだけ。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jaen_live.config import DEFAULTS  # noqa: E402


def load(model: str, path: str):
    if model == "haas":
        import haas_asr
        import torch

        return haas_asr.load_model(path, device="cpu", dtype=torch.float32)
    from nemo.collections.asr.models import ASRModel

    return ASRModel.restore_from(path, map_location="cpu").float().eval()


def write_assets(asr, nemo_path: str, out: Path) -> None:
    f = asr.preprocessor.featurizer
    if f.exact_pad or f.stft_pad_amount is not None or f.mag_power != 2.0 or f.log_zero_guard_type != "add":
        raise SystemExit("この前処理の設定は features.py が対応していない")
    np.savez(out / "features.npz", fb=f.fb.squeeze(0).numpy(), window=f.window.numpy(), n_fft=f.n_fft,
             hop_length=f.hop_length, preemph=f.preemph or 0.0, log_zero_guard_value=float(f.log_zero_guard_value),
             pad_to=f.pad_to if isinstance(f.pad_to, int) else 0, normalize=str(f.normalize))
    with tarfile.open(nemo_path) as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith("tokenizer.model"))
        with tar.extractfile(member) as src, open(out / "tokenizer.model", "wb") as dst:
            shutil.copyfileobj(src, dst)
    decoding = asr.cfg.decoding
    config = {"blank": int(asr.decoder.blank_idx), "durations": [int(d) for d in decoding.durations],
              "max_symbols": decoding.greedy.get("max_symbols")}
    (out / "decoding.json").write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    print("assets:", config, f"pad_to={f.pad_to}", f"normalize={f.normalize}")


def _functional_from_cache(self, cache, num_layers, batch_size, device, dtype):
    """haas_asr.prednet._StateLayout.from_cache と同じ値を、in-place の書き込みなしで作る（書き出し用）。

    元の実装は torch.empty に copy_ で書き込む。旧来の（TorchScript の）ONNX 書き出しではこの書き込みが
    グラフから落ち、出力の状態が全部 0 になった（docs/step8_report.md）。
    """
    import torch

    recurrent, conv = [], []
    for i in range(num_layers):
        layer_state = cache[i] if i < len(cache) else {}
        src = layer_state.get("recurrent_state")
        r = (torch.zeros(batch_size, self.recurrent_size, device=device, dtype=dtype) if src is None
             else src.reshape(batch_size, -1).to(dtype))
        srcs = layer_state.get("conv_state")
        c = (torch.zeros(batch_size, self.conv_total, device=device, dtype=dtype) if srcs is None
             else torch.cat([x.reshape(batch_size, -1).to(dtype) for x in srcs], dim=-1))
        pad = lambda t: torch.cat([t, t.new_zeros(batch_size, self.width - t.shape[-1])], dim=-1)  # noqa: E731
        recurrent.append(pad(r) if self.width > self.recurrent_size else r)
        conv.append(pad(c) if self.width > self.conv_total else c)
    return torch.stack(recurrent), torch.stack(conv)


def check_decoder_joint(asr, path: Path, steps: int = 6) -> float:
    """書き出した decoder_joint を torch（decoder.predict + joint）と数ステップ比べ、差の最大を返す。"""
    import onnxruntime as ort
    import torch

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    blank = int(asr.decoder.blank_idx)
    state_t = asr.decoder.initialize_state(torch.zeros(1, 1))
    state_o = tuple(s.numpy() for s in state_t)
    worst = 0.0
    for step in range(steps):
        token = blank if step == 0 else int(rng.integers(0, blank))
        frame = rng.normal(size=(1, asr.joint.encoder_hidden, 1)).astype(np.float32)
        with torch.no_grad():
            g, state_t = asr.decoder.predict(torch.tensor([[token]]), state_t, add_sos=False, batch_size=1)
            ref = asr.joint.joint(torch.from_numpy(frame).transpose(1, 2), g).reshape(-1).numpy()
        out, _, s1, s2 = sess.run(None, {"encoder_outputs": frame, "targets": np.array([[token]], np.int32),
                                         "target_length": np.array([1], np.int32),
                                         "input_states_1": state_o[0], "input_states_2": state_o[1]})
        out = out.reshape(-1)
        diffs = [np.abs((ref - ref.max()) - (out - out.max())).max(),
                 np.abs(state_t[0].numpy() - s1).max(), np.abs(state_t[1].numpy() - s2).max()]
        worst = max(worst, *map(float, diffs))
        state_o = (s1, s2)
    return worst


def export(asr, out: Path, model: str) -> None:
    import onnx

    tmp = out / "_export"
    tmp.mkdir(exist_ok=True)
    started = time.perf_counter()
    if model == "haas":
        from haas_asr import prednet

        original = prednet._StateLayout.from_cache
        prednet._StateLayout.from_cache = _functional_from_cache
        try:
            asr.export(str(tmp / "model.onnx"))
        finally:
            prednet._StateLayout.from_cache = original
    else:
        asr.export(str(tmp / "model.onnx"))
    print(f"export: {time.perf_counter() - started:.0f}s", sorted(p.name for p in tmp.iterdir())[:6], flush=True)
    for name in ("encoder-model.onnx", "decoder_joint-model.onnx"):
        proto = onnx.load(str(tmp / name))  # 外部データも読み込む
        target = out / name
        data = name + ".data"
        large = sum(t.ByteSize() for t in proto.graph.initializer) > 1.8e9
        (out / data).unlink(missing_ok=True)  # onnx は既存の .data の後ろに足していくので、書き直す前に消す
        onnx.save_model(proto, str(target), save_as_external_data=large, all_tensors_to_one_file=True,
                        location=data if large else None)
        print(f"  {name}: {'external ' + data if large else 'inline'}")
        del proto
    shutil.rmtree(tmp)
    worst = check_decoder_joint(asr, out / "decoder_joint-model.onnx")
    print(f"decoder_joint vs torch（logits と状態、6 ステップ）: 差の最大 {worst:.2e}")
    if worst > 1e-3:
        raise SystemExit("decoder_joint が torch と合わない")


def quantize(out: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    started = time.perf_counter()
    quantize_dynamic(out / "encoder-model.onnx", out / "encoder-model.int8.onnx", weight_type=QuantType.QInt8)
    size = (out / "encoder-model.int8.onnx").stat().st_size / 1e6
    print(f"quantize: {time.perf_counter() - started:.0f}s, encoder-model.int8.onnx {size:.0f} MB")


def write_nemotron_assets(hf_dir: str, out: Path) -> None:
    from transformers import AutoProcessor

    p = AutoProcessor.from_pretrained(hf_dir)
    fe = p.feature_extractor
    import torch

    window = torch.hann_window(fe.win_length, periodic=False).numpy()
    np.savez(out / "features.npz", fb=fe.mel_filters.numpy(), window=window, n_fft=fe.n_fft,
             hop_length=fe.hop_length, preemph=fe.preemphasis, log_zero_guard_value=2.0 ** -24, pad_to=0,
             normalize="none")
    (out / "prompts.json").write_text(json.dumps(p.prompt_dictionary, indent=1) + "\n", encoding="utf-8")
    shutil.copyfile(Path(hf_dir) / "tokenizer.json", out / "tokenizer.hf.json")
    print("nemotron assets:", fe.mel_filters.shape, fe.n_fft, fe.hop_length, fe.preemphasis)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=["haas", "parakeet", "nemotron"], required=True)
    ap.add_argument("--nemo", help="既定は設定の asr.<model>.model")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--quantize", action="store_true")
    args = ap.parse_args()
    nemo_path = args.nemo or DEFAULTS["asr"][args.model]["model"]
    args.out.mkdir(parents=True, exist_ok=True)
    if args.model == "nemotron":
        write_nemotron_assets(nemo_path, args.out)
        return
    if args.export or not (args.out / "features.npz").exists() or args.model == "parakeet":
        import torch

        with torch.inference_mode(False), torch.no_grad():
            asr = load(args.model, nemo_path)
            write_assets(asr, nemo_path, args.out)
            if args.export:
                export(asr, args.out, args.model)
            del asr
    if args.quantize:
        quantize(args.out)


if __name__ == "__main__":
    main()
