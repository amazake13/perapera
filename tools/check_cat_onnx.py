"""CAT-Translate の ONNX（onnxruntime-genai）を、元の transformers 版と突き合わせる（CI の export-cat.yml）。

1. チャットの形：transformers の apply_chat_template の文字列が、アプリの形（onnx_genai.CAT_CHAT）と同じか。
   トークン列はどちらも元の tokenizer.json を tokenizers で読んで作る（og.Tokenizer は使わない。onnx_genai の説明）。
   transformers 5.26 の AutoTokenizer は、このモデルの tokenizer を1文字ずつに分けてしまう（"Translate" が
   T・r・a…。tokenizers と sentencepiece はどちらも 24 トークンで一致）ので、トークン列は transformers で作らない。
2. 訳文：同じプロンプトを両方で貪欲に訳し、一致した数と、文字の一致率（difflib）を出す。
   int4 は元と少し違ってよい。fp32 で書き出したもの（--expect-exact）は全部一致するはず（グラフの確認）。

アプリと同じコード（src/jaen_live/mt）を通す。文は自分で書いた会話の文（データセットは使わない）。
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jaen_live.mt.onnx_genai import CAT_CHAT, GenaiClient  # noqa: E402
from jaen_live.mt.prompts import build_cat_prompt  # noqa: E402

SENTENCES = {
    "ja": [
        "明日の会議は十時からに変更になりました。",
        "駅の近くに新しいラーメン屋ができたらしいよ。",
        "このアプリは日本語と英語の会話を同時に訳します。",
        "すみません、もう一度ゆっくり言ってもらえますか。",
        "来週の金曜日までに資料を送ってください。",
        "雨が降りそうなので、傘を持っていったほうがいいと思います。",
    ],
    "en": [
        "Could you tell me where the nearest station is?",
        "We decided to move the meeting to next Thursday.",
        "I've been learning Japanese for about two years now.",
        "The battery lasts much longer than I expected.",
        "Let me know if you have any questions about the schedule.",
        "It was raining so hard that we stayed inside all day.",
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hf", required=True, help="元のモデルのフォルダ（safetensors）")
    ap.add_argument("--onnx", required=True, help="書き出したフォルダ（genai_config.json のあるところ）")
    ap.add_argument("--dtype", default="float32", help="transformers の dtype（3.3b は CI のメモリに合わせて bfloat16）")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--expect-exact", action="store_true", help="訳文が全部一致しなければ失敗にする")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from tokenizers import Tokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.hf)  # テンプレートの文字列と decode に使う
    fast = Tokenizer.from_file(str(Path(args.hf) / "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(args.hf, dtype=getattr(torch, args.dtype)).eval()
    params = sum(p.numel() for p in model.parameters())
    dtype = str(next(model.parameters()).dtype)
    client = GenaiClient(args.onnx, max_tokens=args.max_tokens)
    client.start()

    rows = []
    for src, target in (("ja", "en"), ("en", "ja")):
        for text in SENTENCES[src]:
            prompt = build_cat_prompt(text, target)
            chat = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                                 tokenize=False)
            if chat != CAT_CHAT.format(prompt):
                sys.exit(f"chat template differs: {chat!r}")
            ref_ids = fast.encode(chat, add_special_tokens=False).ids
            ids = client.encode(prompt)
            with torch.no_grad():
                started = time.perf_counter()
                out = model.generate(torch.tensor([ref_ids]), max_new_tokens=args.max_tokens, do_sample=False,
                                     eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
                hf_seconds = time.perf_counter() - started
            hf_text = fast.decode(out[0, len(ref_ids):].tolist(), skip_special_tokens=True).strip()
            started = time.perf_counter()
            onnx_text, timings = client.chat(prompt)
            onnx_seconds = time.perf_counter() - started
            row = {"dir": f"{src}-{target}", "src": text, "tokens_equal": [int(t) for t in ids] == ref_ids,
                   "prompt_tokens": len(ref_ids), "onnx_prompt_tokens": len(ids), "transformers": hf_text, "onnx": onnx_text,
                   "exact": hf_text == onnx_text,
                   "similarity": round(difflib.SequenceMatcher(None, hf_text, onnx_text).ratio(), 3),
                   "transformers_seconds": round(hf_seconds, 2), "onnx_seconds": round(onnx_seconds, 3),
                   "onnx_tokens": timings["predicted_n"]}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    summary = {"hf": args.hf, "onnx": args.onnx, "transformers_dtype": dtype, "params": params, "n": len(rows),
               "tokens_equal": sum(r["tokens_equal"] for r in rows), "exact": sum(r["exact"] for r in rows),
               "similarity_mean": round(sum(r["similarity"] for r in rows) / len(rows), 3),
               "onnx_tokens_per_second": round(sum(r["onnx_tokens"] for r in rows)
                                               / sum(r["onnx_seconds"] for r in rows), 2)}
    print(json.dumps(summary), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
    if summary["tokens_equal"] != len(rows) or (args.expect_exact and summary["exact"] != len(rows)):
        sys.exit("mismatch")


if __name__ == "__main__":
    main()
