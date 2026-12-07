# assets/models の出どころとライセンス

モデル本体（大きな重み）は入れていない。ここにあるのは、こちらの onnx 実装が読む小さなファイルだけ
（前処理の定数・トークナイザ・デコード設定）。並びはモデルフォルダ（JAEN_LIVE_MODELS）と同じで、
アプリ（app/）は重みを落としたあとに、ここから同じフォルダへ写す。CI も Parakeet のぶんをここから写す。

| フォルダ | 元のモデル | ライセンス | 作り方 |
|---|---|---|---|
| parakeet/parakeet-tdt-0.6b-v2-onnx | [nvidia/parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)（.nemo） | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) | `tools/export_onnx.py --model parakeet` |
| haas/Haas-ja-v1.0-onnx | [third-intelligence/Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0)（.nemo） | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | `tools/export_onnx.py --model haas` |
| nemotron/nemotron-3.5-asr-streaming-0.6b-onnx-int4 | [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)（transformers 版） | OpenMDW-1.1（全文は [third_party/OpenMDW-1.1.txt](../../third_party/OpenMDW-1.1.txt)） | `tools/export_onnx.py --model nemotron`（tokenizer.hf.json は元の tokenizer.json の写し） |
| ecapa/lang-id-voxlingua107-ecapa-onnx | [speechbrain/lang-id-voxlingua107-ecapa](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | `tools/export_ecapa_onnx.py` |

- features.npz：前処理の窓・mel フィルタなど。decoding.json：blank・長さの候補・max_symbols。prompts.json：言語の番号。
- tokenizer.model と tokenizer.hf.json は元のモデルのものをそのまま写した。features.npz・decoding.json・prompts.json は、元のモデルの設定から値を取り出して形を変えたもの。
- Parakeet TDT 0.6B v2 は NVIDIA の作品で、CC-BY-4.0 で公開されている。
- Nemotron 3.5 ASR streaming は NVIDIA の作品で、OpenMDW-1.1 で公開されている。
- Haas と ECAPA の ONNX の重みは HF に公開した：amazake13/Haas-ja-v1.0-onnx、amazake13/lang-id-voxlingua107-ecapa-onnx（どちらも Apache-2.0）。
