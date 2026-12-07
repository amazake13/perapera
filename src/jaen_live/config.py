"""設定：YAML ファイルとコマンドライン引数。引数が YAML より優先する。

YAML の例（configs/default.yaml）：

    runtime: nemo            # nemo | mlx | onnx
    device: auto             # auto | cpu | mps | cuda（onnx は cpu | cuda | dml | coreml）
    lang: ja                 # 言語判定を使わないときの言語
    asr:
      ja: haas               # haas | nemotron
      en: parakeet           # parakeet | nemotron
      nemotron: {mode: reread, chunk_ms: 560, language: fixed}
    pending:
      source: reread         # reread | nemotron_native | none
      interval_ms: 350
    lid: none                # none | ecapa | nemotron_tag
    segmenter: {pause_seconds: 0.7, max_phrase_seconds: 10, ...}
    vad: {kind: silero, threshold: 0.5, model: ...}
"""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
from typing import Any

import yaml

# モデルの置き場所。環境変数 JAEN_LIVE_MODELS で変えられる（中の並びは同じにする）。
# 既定はリポジトリ直下の models/（git には入れない。外付けのドライブなどへのリンクでよい）
MODELS_DIR = os.environ.get("JAEN_LIVE_MODELS", str(Path(__file__).resolve().parents[2] / "models")).replace("\\", "/")

DEFAULTS: dict[str, Any] = {
    "runtime": "onnx",  # Mac も ONNX（ステップ10でユーザーが決めた）。nemo（PyTorch）は --runtime nemo で使える
    "device": "auto",
    "lang": "ja",
    "models_dir": MODELS_DIR,
    "asr": {
        "ja": "haas",
        "en": "parakeet",
        "nemotron": {"model": f"{MODELS_DIR}/nemotron/nemotron-3.5-asr-streaming-0.6b",
                     "mode": "reread", "chunk_ms": 560, "language": "fixed", "encoder_dtype": "auto"},
        "haas": {"model": f"{MODELS_DIR}/haas/Haas-ja-v1.0/Haas-ja-v1.0.nemo",
                 "encoder_dtype": "auto"},
        "parakeet": {"model": f"{MODELS_DIR}/parakeet/parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2.nemo",
                     "encoder_dtype": "auto"},
    },
    # runtime: onnx のとき（ステップ8）。quantization: null（float32）/ int8（エンコーダだけ INT8）
    "onnx": {
        "haas": {"model": f"{MODELS_DIR}/haas/Haas-ja-v1.0-onnx", "quantization": None},
        "parakeet": {"model": f"{MODELS_DIR}/parakeet/parakeet-tdt-0.6b-v2-onnx", "quantization": None},
        "nemotron": {"model": f"{MODELS_DIR}/nemotron/nemotron-3.5-asr-streaming-0.6b-onnx-int4"},
        "threads": None,
    },
    "pending": {"source": "reread", "interval_ms": 350},
    "lid": "none",
    "lid_seconds": 1.0,  # ecapa：フレーズの発話（VAD の判定）がこの秒数たまったら判定する
    "ecapa": {"model": f"{MODELS_DIR}/ecapa/lang-id-voxlingua107-ecapa", "device": "cpu",
              "onnx_model": f"{MODELS_DIR}/ecapa/lang-id-voxlingua107-ecapa-onnx"},  # runtime: onnx のとき
    "segmenter": {"pause_seconds": 0.7, "max_phrase_seconds": 10.0, "cut_search_seconds": 3.0,
                  "pause_search_seconds": 6.0, "min_audio_seconds": 0.8, "min_speech_seconds": 0.3,
                  "pre_roll_seconds": 0.5},
    "vad": {"kind": "silero", "threshold": 0.35, "neg_threshold": None,
            "model": f"{MODELS_DIR}/silero-vad/silero_vad.onnx", "silence_rms": 0.012},
    "glossary": {"path": None, "asr": "boost", "pending": False},
    "mt": {
        "enabled": False,
        # llama-server（Hy-MT2 の GGUF）| onnx（CAT-Translate の ONNX int4 を onnxruntime-genai で。ステップ11）
        "engine": "llama-server",
        # engine: onnx のとき。device：cpu | cuda（Linux + NVIDIA。onnxruntime-genai-cuda が要る）| dml
        # model：フォルダ（名前だけなら models_dir/cat-translate/ の下）
        "onnx": {"model": "CAT-Translate-0.8b-onnx-int4", "device": "cpu", "threads": None},
        "url": None,  # 起動済みの llama-server を使うとき（例 http://127.0.0.1:8091）。None なら自分で起動する
        "server": {"binary": "llama-server",
                   "model": f"{MODELS_DIR}/hy-mt2/Hy-MT2-1.8B-GGUF/Hy-MT2-1.8B-Q4_K_M.gguf",
                   "host": "127.0.0.1", "port": 8091, "ctx_size": 2048, "parallel": 2,
                   "gpu_layers": "auto", "threads": None, "log": None},
        "sampling": {"temperature": 0.7, "top_p": 0.6, "top_k": 20, "repeat_penalty": 1.05},
        "max_tokens": 256,
        "context_sentences": 2,
        "hold_seconds": 0.0,
        "hold_cut_seconds": 12.0,
    },
    "metrics": None,  # JSONL の書き出し先
}


def merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def set_path(config: dict, dotted: str, value) -> None:
    node = config
    *parents, last = dotted.split(".")
    for key in parents:
        node = node.setdefault(key, {})
    node[last] = value


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--config", type=Path, help="YAML の設定ファイル")
    ap.add_argument("--runtime", choices=["nemo", "mlx", "onnx"])
    ap.add_argument("--device", help="auto / cpu / mps / cuda")
    ap.add_argument("--lang", choices=["ja", "en"], help="言語判定を使わないときの言語")
    ap.add_argument("--asr-ja", choices=["haas", "nemotron"])
    ap.add_argument("--asr-en", choices=["parakeet", "nemotron"])
    ap.add_argument("--quantization", choices=["none", "int8"],
                    help="onnx のとき、Haas と Parakeet のエンコーダの版")
    ap.add_argument("--nemotron-mode", choices=["reread", "native"])
    ap.add_argument("--nemotron-chunk-ms", type=int, choices=[80, 320, 560, 1120])
    ap.add_argument("--nemotron-language", choices=["fixed", "auto"])
    ap.add_argument("--pending", choices=["reread", "nemotron_native", "none"])
    ap.add_argument("--interval-ms", type=int, help="途中結果を読み直す間隔 Δ")
    ap.add_argument("--max-phrase", type=float, help="フレーズの最大長（秒）")
    ap.add_argument("--lid", choices=["none", "ecapa", "nemotron_tag"])
    ap.add_argument("--vad", choices=["silero", "rms"])
    ap.add_argument("--glossary", type=Path, help="語彙ファイル（YAML / JSON）")
    ap.add_argument("--glossary-asr", choices=["none", "boost", "post", "boost+post"],
                    help="ASR での語彙の使い方")
    ap.add_argument("--glossary-pending", action="store_const", const=True,
                    help="語彙を途中結果にも使う（既定は確定だけ）")
    ap.add_argument("--translate", action="store_const", const=True, dest="mt_enabled",
                    help="確定した文を訳す（llama-server + Hy-MT2）")
    ap.add_argument("--mt-url", help="起動済みの llama-server の URL（省略すると自分で起動する）")
    ap.add_argument("--mt-engine", choices=["llama-server", "onnx"],
                    help="翻訳の動かし方（llama-server：Hy-MT2、onnx：CAT-Translate）")
    ap.add_argument("--metrics", type=Path, help="計測ログ（JSONL）の書き出し先")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="任意の項目を上書きする（例: --set segmenter.pause_seconds=0.6）")


_FLAGS = {
    "runtime": "runtime", "device": "device", "lang": "lang", "asr_ja": "asr.ja",
    "asr_en": "asr.en", "nemotron_mode": "asr.nemotron.mode",
    "nemotron_chunk_ms": "asr.nemotron.chunk_ms", "nemotron_language": "asr.nemotron.language",
    "pending": "pending.source", "interval_ms": "pending.interval_ms",
    "max_phrase": "segmenter.max_phrase_seconds", "lid": "lid", "vad": "vad.kind",
    "glossary": "glossary.path", "glossary_asr": "glossary.asr",
    "glossary_pending": "glossary.pending", "metrics": "metrics", "mt_enabled": "mt.enabled",
    "mt_url": "mt.url", "mt_engine": "mt.engine",
}


def load(args: argparse.Namespace) -> dict:
    config = copy.deepcopy(DEFAULTS)
    if getattr(args, "config", None):
        config = merge(config, yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {})
    for attr, dotted in _FLAGS.items():
        value = getattr(args, attr, None)
        if value is not None:
            set_path(config, dotted, str(value) if isinstance(value, Path) else value)
    quantization = getattr(args, "quantization", None)
    if quantization is not None:
        for model in ("haas", "parakeet"):
            config["onnx"][model]["quantization"] = None if quantization == "none" else quantization
    for item in getattr(args, "set", []) or []:
        key, _, raw = item.partition("=")
        set_path(config, key.strip(), yaml.safe_load(raw))
    return config


def resolve_device(device: str, runtime: str = "nemo") -> str:
    if device != "auto":
        return device
    if runtime == "onnx":  # torch を入れない環境（Windows の onnx だけの構成）でも決められるように
        import onnxruntime as ort

        return "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
