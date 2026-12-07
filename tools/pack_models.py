"""runtime: onnx で使うモデルだけを、同じ並びのまま別の場所に写す（Windows の PC に持っていく用）。

写した先を環境変数 JAEN_LIVE_MODELS に指定すれば、そのまま `jaen-live --runtime onnx` で読める。
既定は INT8 のエンコーダだけ。--fp32 で fp32 のエンコーダ（Haas と Parakeet、各 2.5 GB）も写す。

  uv run python tools/pack_models.py --dest "/Volumes/USB/jaen-live-models" --dry-run
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jaen_live.config import MODELS_DIR  # noqa: E402

TRANSDUCER = ["encoder-model.int8.onnx", "decoder_joint-model.onnx", "features.npz", "tokenizer.model",
              "decoding.json", "README.md"]
FILES = {
    "haas/Haas-ja-v1.0-onnx": TRANSDUCER,
    "parakeet/parakeet-tdt-0.6b-v2-onnx": TRANSDUCER,
    "nemotron/nemotron-3.5-asr-streaming-0.6b-onnx-int4": [
        "encoder.onnx", "encoder.onnx.data", "decoder.onnx", "decoder.onnx.data", "joint.onnx", "joint.onnx.data",
        "genai_config.json", "features.npz", "prompts.json", "tokenizer.hf.json", "README.md"],
    "ecapa/lang-id-voxlingua107-ecapa-onnx": ["ecapa.onnx", "fbank.npz", "labels.json"],
    "silero-vad": ["silero_vad.onnx", "LICENSE", "SOURCE.txt"],
    "hy-mt2/Hy-MT2-1.8B-GGUF": ["Hy-MT2-1.8B-Q4_K_M.gguf", "LICENSE.txt", "README.md"],
    # Windows の既定の翻訳（configs/win-onnx.yaml の mt.engine: onnx）
    "cat-translate/CAT-Translate-0.8b-onnx-int4": [
        "model.onnx", "model.onnx.data", "genai_config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
        "special_tokens_map.json", "chat_template.jinja", "LICENSE"],
}
FP32 = {
    "haas/Haas-ja-v1.0-onnx": ["encoder-model.onnx", "encoder-model.onnx.data"],
    "parakeet/parakeet-tdt-0.6b-v2-onnx": ["encoder-model.onnx", "encoder-model.onnx.data"],
}
OPTIONAL = {"README.md", "LICENSE", "LICENSE.txt", "SOURCE.txt"}  # 無くてもよいもの（それ以外が無ければエラー）


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, default=Path(MODELS_DIR))
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--fp32", action="store_true", help="fp32 のエンコーダも写す")
    ap.add_argument("--no-mt", action="store_true",
                    help="翻訳モデル（Hy-MT2 の GGUF 1.1 GB と CAT-Translate 0.8b の ONNX 1.1 GB）を写さない")
    ap.add_argument("--dry-run", action="store_true", help="写すものと大きさだけを出す")
    args = ap.parse_args()
    plan = []
    for folder, names in FILES.items():
        if args.no_mt and folder.startswith(("hy-mt2", "cat-translate")):
            continue
        for name in names + (FP32.get(folder, []) if args.fp32 else []):
            src = args.source / folder / name
            if not src.exists():
                if name in OPTIONAL:
                    continue
                raise SystemExit(f"見つからない: {src}")
            plan.append((src, args.dest / folder / name))
    total = sum(src.stat().st_size for src, _ in plan)
    for src, dst in plan:
        size = src.stat().st_size
        same = dst.exists() and dst.stat().st_size == size
        print(f"{size / 1e6:9.1f} MB  {dst.relative_to(args.dest)}{'（写し済み）' if same else ''}")
        if not args.dry_run and not same:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    print(f"計 {total / 1e9:.2f} GB → {args.dest}")


if __name__ == "__main__":
    main()
