"""翻訳モデルを onnxruntime-genai で動かす（CAT-Translate の ONNX int4。ステップ11）。

LlamaClient と同じ chat(prompt, slot) -> (訳文, timings) を持つので、Translator はそのまま使える。
API は onnxruntime-genai 0.20.0 の Python バインディングの定義（docstring）と、書き出しに使う
models/builder.py（genai_config.json の search の項目）で確かめた：
- og.Config(フォルダ) → og.Model(config)
- og.GeneratorParams(model).set_search_options(...)：キーは genai_config.json の search と同じ
- og.Generator(model, params).append_tokens(ids) のあと、is_done() まで generate_next_token() → get_next_tokens()

トークン化は og.Tokenizer を使わず、元の tokenizer.json を tokenizers で読む。og 0.20 の Tokenizer は、この
モデルの tokenizer.json で文を細かく分けすぎる（24 トークンの文が 58 トークン）。tokenizers は sentencepiece と
同じ 24 トークンになる（docs/step11_report.md）。transformers 5.26 の AutoTokenizer は1文字ずつに分けてしまい、
書き出し（builder）もその形の tokenizer.json を保存するので、モデルのフォルダには元の tokenizer.json を置く
（.github/workflows/export-cat.yml）。

デコードは貪欲。CAT-Translate の generation_config に do_sample がなく、カードの例も既定（貪欲）のまま。
チャットの形は CAT-Translate（sarashina2.2 と同じテンプレート）：<|user|>{本文}</s><|assistant|>。
BOS は付けない（tokenizer_config の add_bos_token が false で、テンプレートにも bos_token がない）。
この形の文字列が transformers の apply_chat_template と同じになることは、tools/check_cat_onnx.py で確かめる。

device：cpu（既定）/ cuda（Linux + NVIDIA。onnxruntime-genai-cuda と、-e cuda で書き出したモデルが要る。
未確認）/ dml（Windows の DirectML。未確認）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

CAT_CHAT = "<|user|>{}</s><|assistant|>"


def load_model(path: str | Path, device: str = "cpu", threads: int | None = None):
    import onnxruntime_genai as og

    config = og.Config(str(path))
    if device in ("cuda", "dml"):
        config.clear_providers()
        config.append_provider(device)
    if threads:
        config.overlay(json.dumps({"model": {"decoder": {"session_options": {"intra_op_num_threads": threads}}}}))
    return og.Model(config)


class GenaiClient:
    """モデルは start() で読む（LlamaServer と同じ順に、ASR を読み終えてから読めるように）。"""

    pid = None  # 別のプロセスではない（メモリはサイドカー自身に入る）

    def __init__(self, model: str | Path, max_tokens: int = 256, device: str = "cpu", threads: int | None = None,
                 chat_format: str = CAT_CHAT):
        self.path, self.device, self.threads = Path(model), device, threads
        self.max_tokens = max_tokens
        self.chat_format = chat_format
        self.model = None

    def start(self) -> None:
        import onnxruntime_genai as og
        from tokenizers import Tokenizer

        config = self.path / "genai_config.json"
        if not config.exists():
            raise FileNotFoundError(f"translation model not found: {self.path}")
        self.og = og
        self.tokenizer = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        eos = json.loads(config.read_text(encoding="utf-8"))["model"]["eos_token_id"]
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.model = load_model(self.path, self.device, self.threads)

    def stop(self) -> None:
        self.model = self.tokenizer = None

    def encode(self, prompt: str) -> np.ndarray:
        ids = self.tokenizer.encode(self.chat_format.format(prompt), add_special_tokens=False).ids
        return np.array(ids, dtype=np.int32)

    def generate(self, ids: np.ndarray, max_tokens: int | None = None) -> tuple[list[int], dict]:
        og = self.og
        params = og.GeneratorParams(self.model)
        params.set_search_options(max_length=len(ids) + (max_tokens or self.max_tokens), do_sample=False)
        generator = og.Generator(self.model, params)
        started = time.perf_counter()
        generator.append_tokens(ids)
        prefilled = time.perf_counter()
        out: list[int] = []
        while not generator.is_done():
            generator.generate_next_token()
            token = int(generator.get_next_tokens()[0])
            if token in self.eos:
                break
            out.append(token)
        done = time.perf_counter()
        return out, {"prompt_n": int(len(ids)), "predicted_n": len(out), "cache_n": 0,
                     "prompt_seconds": round(prefilled - started, 4), "predicted_seconds": round(done - prefilled, 4)}

    def chat(self, prompt: str, slot: int | None = None) -> tuple[str, dict]:
        out, timings = self.generate(self.encode(prompt))
        return self.tokenizer.decode(out, skip_special_tokens=True).strip(), timings
