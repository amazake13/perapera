"""翻訳のプロンプトの比べ方（ステップ6）：FLEURS の ja と en を文の番号（sent_id）で対にし、
各方向を訳して chrF・はみ出し（説明や文脈の訳が混ざる）・時間を比べる。

文脈は、sent_id の1つ前・2つ前（あれば）の原文を使う。FLEURS では番号が続いていても別の記事の文
（確かめた）なので、文脈で訳がよくなるかは測れない。測れるのは、関係のない文脈を入れたときの害と時間。
試すプロンプト：
- plain：公式の「Default Translation」（文脈なし）
- ctx：公式の「背景情報」テンプレートそのまま
- ctx+note：ctx の指示文に「訳文だけを出す」の一文を足したもの（比べたあと prompts.build_prompt に採用）
- ctx-first：指示文（固定部分）を先頭に置き、背景・原文を後ろに置いたもの（プロンプトキャッシュが効く形）

--engine onnx（ステップ11）：CAT-Translate の ONNX を onnxruntime-genai で動かし、カードの形のプロンプト（cat）
だけで訳す。文脈の書き方は公式にないので、文脈ありのプロンプトは試さない。
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

NOTE = "Note that you must ONLY output the translated result without any additional explanation"
MARKERS = re.compile(r"背景|翻訳|訳文|以下|background|translat|source text|\*\*", re.I)


def prompts(text: str, target: str, context: list[str]) -> dict[str, str]:
    from jaen_live.mt.prompts import LANGUAGE_NAMES, build_prompt

    lang = LANGUAGE_NAMES[target]
    ctx = "\n".join(context)
    out = {"plain": build_prompt(text, target)}
    if context:
        out["ctx"] = (f"[Background Information]\n{ctx}\n\nPlease translate the following text into {lang}, "
                      f"taking the provided background information into consideration.\n\n[Source Text]\n{text}")
        out["ctx+note"] = (f"[Background Information]\n{ctx}\n\nPlease translate the following text into {lang}, "
                           f"taking the provided background information into consideration. {NOTE}.\n\n"
                           f"[Source Text]\n{text}")
        out["ctx-first"] = (f"Translate the [Source Text] into {lang}, taking the [Background Information] into "
                            f"consideration. {NOTE}.\n\n[Background Information]\n{ctx}\n\n[Source Text]\n{text}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ja", type=Path, required=True)
    ap.add_argument("--en", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--url", help="起動済みの llama-server（省略すると設定の既定で起動する）")
    ap.add_argument("--engine", choices=["llama-server", "onnx"], default="llama-server")
    ap.add_argument("--onnx-model", help="engine onnx のときのモデルのフォルダ（省略すると設定の既定）")
    ap.add_argument("--threads", type=int, help="engine onnx のときの onnxruntime のスレッド数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import sacrebleu

    from jaen_live.config import DEFAULTS
    from jaen_live.mt.llama_server import LlamaClient, LlamaServer

    def load(path):
        rows = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows.setdefault(int(r["sent_id"]), r["raw"])
        return rows

    text = {"ja": load(args.ja), "en": load(args.en)}
    common = sorted(set(text["ja"]) & set(text["en"]))
    mt = DEFAULTS["mt"]
    server = None
    if args.engine == "onnx":
        from jaen_live.mt.onnx_genai import GenaiClient
        from jaen_live.mt.prompts import build_cat_prompt

        client = server = GenaiClient(args.onnx_model or mt["onnx"]["model"], mt["max_tokens"],
                                      threads=args.threads)
        server.start()

        def make_prompts(text, target, context):
            return {"cat": build_cat_prompt(text, target)}
    else:
        if not args.url:
            server = LlamaServer(**{**mt["server"], "log": str(args.out / "llama-server.log")})
            args.out.mkdir(parents=True, exist_ok=True)
            server.start()
        client = LlamaClient(args.url or server.url, {**mt["sampling"], "seed": args.seed}, mt["max_tokens"])
        make_prompts = prompts
    rows, summary = [], {}
    try:
        for src, tgt in (("ja", "en"), ("en", "ja")):
            picked = [s for s in common if s - 1 in text[src]][: args.limit]  # 文脈のある文だけ
            results: dict[str, list] = {}
            for sid in picked:
                context = [text[src][s] for s in (sid - 2, sid - 1) if s in text[src]]
                for name, prompt in make_prompts(text[src][sid], tgt, context).items():
                    started = time.perf_counter()
                    out, timings = client.chat(prompt, slot=0 if src == "ja" else 1)
                    seconds = time.perf_counter() - started
                    ref = text[tgt][sid]
                    leak = bool(MARKERS.search(out)) or len(out) > 1.8 * len(ref)
                    results.setdefault(name, []).append((out, ref, seconds, leak, timings))
                    rows.append({"dir": f"{src}-{tgt}", "sent_id": sid, "prompt": name, "src": text[src][sid],
                                 "context": context, "out": out, "ref": ref, "seconds": round(seconds, 3),
                                 "leak": leak, "cache_n": timings.get("cache_n"),
                                 "prompt_n": timings.get("prompt_n"), "predicted_n": timings.get("predicted_n")})
            summary[f"{src}-{tgt}"] = {
                name: {"n": len(r),
                       "chrf": round(sacrebleu.corpus_chrf([x[0] for x in r], [[x[1] for x in r]]).score, 2),
                       "leaks": sum(x[3] for x in r),
                       "seconds_median": round(float(np.median([x[2] for x in r])), 3),
                       "prompt_tokens_median": float(np.median([x[4].get("prompt_n", 0) for x in r])),
                       "cached_tokens_median": float(np.median([x[4].get("cache_n", 0) for x in r])),
                       "tokens_per_second": round(sum(x[4].get("predicted_n", 0) for x in r)
                                                  / sum(x[2] for x in r), 2)}
                for name, r in results.items()}
            for name, v in summary[f"{src}-{tgt}"].items():
                print(f"{src}->{tgt} {name:10} {json.dumps(v)}", flush=True)
    finally:
        if server:
            server.stop()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    with open(args.out / "outputs.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
