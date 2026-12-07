# ステップ8 報告：ONNX 化

## 結果（nemo 実装との比較、`tools/onnx_check.py`、Mac M1 の CPU）

| モデル（評価セット） | 実装 | 誤り率 | nemo とトークン列が違った件数 | 実時間比（RTF） | 1件の中央値 |
|---|---|---:|---:|---:|---:|
| Haas（FLEURS ja test 650件） | nemo CPU fp32 | CER 3.69 | – | 0.045 | 0.55 s |
| | onnx fp32 | CER 3.69 | **0 / 650（完了条件を満たした）** | 0.074 | 0.92 s |
| | onnx int8（エンコーダ） | CER 4.14 | 340 / 650 | 0.033 | 0.40 s |
| Parakeet（FLEURS en_us dev 394件） | nemo CPU fp32 | WER 6.17 | – | 0.049 | 0.44 s |
| | onnx fp32（istupakov 版） | WER 6.18 | 12 / 394 | 0.073 | 0.65 s |
| | onnx int8（istupakov 版） | WER 6.41 | 137 / 394 | 0.031 | 0.28 s |

- Haas の ONNX（fp32）は 650 件すべてで nemo とトークン列が完全に一致した。
- INT8 は CER +0.45 で、ONNX fp32 より 2.3 倍速い。
  - トークン列が違った 340 件を正解と比べた（句読点を除く文字の編集距離）：
    - 悪くなった 126 件
    - 良くなった 53 件
    - 同じ 161 件
- Parakeet の fp32 で 12 件ずれたのは、こちらで書き出したものではない istupakov 版を使ったため（書き出し時の設定の違いか丸めの差。原因は未確認）。WER の差は +0.01。
- Mac では onnx fp32 が nemo の CPU より遅い。この torch は BLAS に Apple Accelerate を使う（`BLAS_INFO=accelerate`）のが理由だと思うが、確かめていない。Windows（x86）での速さはステップ9で測る。
- 結果：`runs/step8/check-haas/`、`runs/step8/check-parakeet/`（summary.json と1件ごとの items.jsonl。ずれた件には切り分けの結果も入れてある）。

## 通しの確認（`--runtime onnx`、Mac M1 の CPU、fp32）
日英が混ざった 180 秒の WAV（stream_jaen.wav）を、VAD → 言語判定（ECAPA の ONNX）→ Haas / Parakeet の ONNX → Hy-MT2 の翻訳まで実時間で流した。
torch は読み込んでいない。同じ WAV のステップ6（nemo、MPS）と比べた。

| | onnx（CPU fp32） | nemo（MPS、ステップ6） |
|---|---:|---:|
| 言語の判定ミス | 1/26 | 1/26 |
| 日本語 CER / 英語 WER | 1.67 / 5.94 | 1.67 / 5.94 |
| 途中の読み 中央値 | 0.625 s | 0.192 s |
| 話し終わり→確定 中央値 / p95 | 2.37 / 3.23 s | 0.96 / 1.08 s |
| 話し終わり→訳文 中央値 / p95 | 3.47 / 4.51 s | 1.87 / 2.67 s |
| 捨てた途中 | 197 | 0 |
| ピークメモリ（本体） | 5.08 GB | 7.55 GB |

- 確定の文字列は nemo と同じ（誤り率が全く同じ）。判定ミスの1件もステップ6と同じ区間（6.5〜14.1 秒の英語を日本語と判定し、「全ワッハシング、ツイストイインストーシャンズ」と読んだ）。
- 遅いのは、CPU の fp32 では途中の読み直し1回（0.63 秒）が Δ（350 ms）より長く、確定の読みが途中の読みの後ろで待つため（確定の待ち 中央値 0.37 秒）。
  CPU では reread がほぼ間に合わないというステップ9の想定どおり。Windows では INT8 と nemotron_native も含めて測って既定を決める。
- 結果：`runs/step8/e2e/`（jaen.log、jaen.settled.jsonl、jaen.metrics.jsonl）。

## Nemotron ONNX（int4）と transformers 版の比較（`tools/nemotron_onnx_check.py`、FLEURS dev 各50件）
| | 日本語 CER | 英語 WER | transformers 版と同じ文字列 |
|---|---:|---:|---:|
| transformers（ステップ5、reread） | 11.01 | 10.14 | – |
| onnx int4 reread | 12.55 | 13.65 | ja 5/50、en 16/50 |
| onnx int4 native560 | 12.55 | 13.65 | ja 4/50、en 0/50 |
| onnx int4 auto（言語タグ） | 12.51 | 13.46 | – |

- ONNX 版は transformers 版より ja +1.5、en +3.5 悪い。int4 の量子化のせいだと思うが、float の ONNX がないので切り分けていない。
- ONNX の reread と native560 は同じ文字列になる。こちらの reread は「新しいストリームで全体をチャンクごとに読む」ので、計算が native と同じため。
- 言語タグ（auto）：ja 43 件正しく・7 件タグなし、en 48 件正しく・2 件タグなし。違う言語のタグは 0 件。
- 1件の時間の中央値：ja 1.89 秒（音声 12.2 秒）、en 1.36 秒（音声 8.2 秒）。560 ms のチャンク1つは 0.08〜0.09 秒（最大 0.12 秒）。
- **最初のチャンクの切り方**：transformers 版は最初のチャンクが 49 mel フレーム（`1 + subsampling_factor × num_lookahead_tokens`、`generation_nemotron_asr_streaming.py` の `_required_stream_chunk_frames` で確認）、2つ目から 56 フレーム。前の 0 埋めは、サブサンプリングの畳み込みのキャッシュの中で行う（`init_pad`）。
  ONNX のグラフは入力が 65 フレーム固定なので同じ形にはできない。最初を 49 フレームにして前の 16 フレームを mel の 0 で埋めた近い版（FirstShort）と、いまの版（NeMo の `CacheAwareStreamingAudioBuffer` と同じ、最初も 56 フレーム）を各200件で比べた：

  | | いまの版 | FirstShort |
  |---|---:|---:|
  | 日本語 CER | 12.15 | 12.30 |
  | 英語 WER | 14.63 | 13.83 |

  言語によって向きが逆で、差も小さいので、いまの版のままにした。onnxruntime-genai のソースが読めれば、どちらが正しいかを確かめられる。
- 結果：`runs/step8/nemotron-onnx/`（outputs.jsonl、summary）。FirstShort の試しは記録用のスクリプトだけで、コードには入れていない。

## 書き出しの不具合（直した）
- 書き直したときに、Haas の `encoder-model.onnx.data` が 4.87 GB に増えていた（本来 2.44 GB）。
  - onnx の `save_external_data` は、既存の .data の後ろに足していく（`seek(0, 2)`）。オフセットは新しい後半を指すので、モデルは正しく動く。前半は使われないまま残っていた。
  - `tools/export_onnx.py` で、保存の前に .data を消すようにした。
  - 外付けのファイルは読み込んで書き直し、出力が全く同じ（`np.array_equal`）こと、アプリから読んで最初の10件の文字列が前の結果と同じことを確かめてから、古いほうを消した。

## 比較表の ONNX の行（Mac M1、CPU、ステップ7と同じ WAV・同じ指標）
全体の表は `runs/step7/compare.md`（ステップ7の nemo / hf の行と並べてある）。時間の単位は秒。

| モデル | 実装 | 精度 | モード | 誤り率 | 確定の読み 中央値/最大 | 話し終わり→確定 中央値/p95 | ピークメモリ | 捨てた途中 |
|---|---|---|---|---|---|---|---|---|
| haas | nemo（MPS） | fp16-enc | reread | CER 4.13 | 0.186 / 0.258 | 0.904 / 1.004 | 4.38 GB | 0 |
| haas | onnx | fp32 | reread | CER 4.13 | 0.405 / 0.608 | 1.294 / 1.538 | 2.66 GB | 36 |
| haas | onnx | int8-enc | reread | CER 4.70 | 0.175 / 0.245 | 0.881 / 0.983 | 1.28 GB | 1 |
| parakeet | nemo（MPS） | fp16-enc | reread | WER 4.30 | 0.200 / 0.273 | 0.932 / 1.130 | 5.72 GB | 3 |
| parakeet | onnx | fp32 | reread | WER 4.30 | 0.433 / 0.678 | 1.377 / 1.586 | 2.52 GB | 53 |
| parakeet | onnx | int8-enc | reread | WER 4.52 | 0.182 / 0.268 | 0.910 / 1.124 | 1.14 GB | 2 |
| nemotron | hf（MPS） | fp16-enc | native 560 | CER 11.47 / WER 7.92 | 0.197 / 0.448（ja） | 0.895 / 0.952（ja） | 2.84 GB | 0 |
| nemotron | onnx | int4 | reread 560 | CER 13.76 / WER 10.18 | 0.953 / 1.549（ja） | 1.914 / 3.219（ja） | 0.69 GB | 161（ja）/ 240（en） |
| nemotron | onnx | int4 | native 560 | CER 13.76 / WER 10.18 | 0.143 / 1.145（ja） | 0.839 / 0.989（ja） | 0.69 GB | 0 |

- ONNX fp32 は誤り率が nemo と同じ（Haas・Parakeet とも）。ただし M1 の CPU では確定の読みが 0.4 秒を超え、間に合わない途中の読みを捨てている（36・53 回）。
- ONNX INT8（エンコーダーだけ）は、誤り率が Haas で +0.57、Parakeet で +0.22。確定の読みは MPS の nemo と同じくらい速く、メモリは 1/3 以下。**CPU で動かすなら INT8 の reread にする**（`configs/win-onnx.yaml` の既定と同じ）。
- Nemotron の ONNX（int4）は、reread だと確定の読みが中央値 0.95 秒で遅すぎる（フレーズ全体を毎回エンコードし直すため）。native なら 0.14 秒。**ONNX の Nemotron は native にする**。確定テキストは reread と native で同じ（誤り率が同じ）。
- Nemotron の ONNX は hf より誤り率が高い（ja +2.3、en +2.3）。量子化（int4）のせいと考えているが、確かめていない。
- Windows の CPU では速さが違うので、Windows で測り直す必要がある（ステップ9）。
- 測定中に外付けの USB ドライブが外れ、Parakeet と Nemotron の 6 組が「ファイルがない」で落ちた。ドライブが戻ってから流し直した（表の値は流し直したもの）。

## やったこと
### Haas
- shims/fla-torch（fla の純 PyTorch 版）を入れた状態で、NeMo の `model.export()` がそのまま通った（31 秒、書き出しのプロセスの最大 RSS 6.3 GB）。
  - 部品ごとの書き出しへの切り替えは要らなかった。
  - 出力は2つ：
    - `encoder-model.onnx`：重みは `.onnx.data` 2.44 GB。opset 17。
    - `decoder_joint-model.onnx`：予測ネットワーク＋joint、27.8 MB。
  - decoder_joint の入出力は Parakeet と同じ名前で、状態の幅だけ違う（`input_states_1/2 [2, B, 20480]`、出力 `[B, 1, 1, 3078]` = トークン 3072 + blank + 長さ 5）。
- **はまりどころ（解決済み）**：最初に書き出した decoder_joint は、出力の状態が常に 0 だった。
  - 原因：haas_asr の `_StateLayout.from_cache` は、`torch.empty` で作ったテンソルに `copy_` で各層の状態を書き込む。旧来の（TorchScript の）ONNX 書き出しでは、この in-place の書き込みがグラフから落ちた。
  - 症状：その時点の logits は torch と合う（差 3e-5）ので、そのステップの判定は正しい。ただし次のステップは状態 0 から始まるため、トークンが抜けたり変わったりした（最初の6件中3件でずれた）。
  - 切り分けた手順：
    1. mel の差 6e-5、エンコーダ出力の差 2e-5 で、どちらも小さい。
    2. nemo のエンコーダ出力を ONNX のデコーダに入れてもずれる。
    3. 自前のデコードのループに torch の decoder.predict + joint を入れると、nemo と完全に一致する。よってループは正しく、ONNX のグラフが原因。
    4. 状態を層ごとに比べると、ONNX の出力の状態は全部 0 だった。
  - 対処：書き出しのときだけ、同じ値を cat / stack で作る版（`tools/export_onnx.py` の `_functional_from_cache`）に差し替える。haas_asr 自体は変えない。
  - 書き出しのあとに、decoder_joint を torch と6ステップ比べる確認を足した（logits と状態の差の最大 2.7e-5）。
- 前処理：numpy（`asr/onnx/features.py`）。
  - nemo の FilterbankFeatures と同じ手順。Haas の設定にない `pad_to` は既定の 16 が効く（Parakeet の設定は 0）。
  - 窓と mel フィルタは書き出しのときにモデルから `features.npz` に保存する。
  - nemo の前処理との差は 1e-3 未満（テスト）。実音声では最大 6e-5〜1.5e-4。
- TDT の貪欲デコード：numpy（`asr/onnx/tdt.py`）。NeMo の label looping（`tdt_label_looping.py`）と同じ規則。
  - blank は長さ 0 でも 1 進め、状態はそのまま。
  - 同じ時刻で max_symbols（10）個出したら1進める。
  - onnx-asr の TDT デコードも同じ形。Haas と Parakeet で共通に使い、違うのは状態の幅だけ。
- INT8：onnxruntime の `quantize_dynamic`（重み QInt8）でエンコーダだけを量子化した（24 秒、652 MB）。
  - 量子化されたのは MatMulInteger 217、ConvInteger 77。
  - アテンションの活性どうしの MatMul 72 は float のまま。
  - decoder_joint は float32 のまま。
- 語彙のブースト（NeMo の phrase boosting）は ONNX にない。`runtime: onnx` のときは `glossary.asr` の boost を post（読みで照合する後処理）に読み替える。

### Parakeet
- 既存の ONNX 版（istupakov/parakeet-tdt-0.6b-v2-onnx、CC-BY-4.0、rev 0bbb45a）を使う。
  - fp32 2.51 GB と int8 0.66 GB の両方を落とした。
  - デコードは Haas と同じ `tdt.py`。
- こちらの実装が使う features.npz・tokenizer.model・decoding.json は、.nemo から作って同じフォルダに足した（`tools/export_onnx.py --model parakeet`）。

### Nemotron
- 既存の ONNX 版（onnx-community/nemotron-3.5-asr-streaming-0.6b-onnx-int4、rev 8364d9e、0.79 GB）を使う。
  - キャッシュが入力と出力にあるので、onnxruntime だけでキャッシュを持ち越すストリーミングが回る（`asr/onnx/nemotron.py`）。
  - 形はバッチ1・チャンク 560 ms に固定。320 ms など他のチャンクは、自分で書き出さないと使えない（今回は作っていない）。
- チャンクの切り方は、グラフの入出力と NeMo のソースから決めた。
  - グラフの入出力：audio_signal [1, 65, 128]（時間が先）、出力 7 フレーム。
  - NeMo のソース：`CacheAwareStreamingAudioBuffer` の `pad_and_drop_preencoded=True`。最初のチャンクも 56 フレームで、前処理キャッシュ 9 フレームは 0 で埋める。
  - genai_config.json の値とも一致する（chunk_samples 8960、pre_encode_cache_size 9）。
  - **onnxruntime-genai のソースは読めていない**（GitHub の microsoft/onnxruntime-genai が API で 404 を返した）。正しさは transformers 版の結果と比べて確かめる（下の表）。
- 入力：
  - mel：transformers の特徴量抽出と同じ（正規化なし、log の guard 2^-24）。
  - lang_id：transformers の prompt_dictionary の番号。グラフでは `Equal(lang_id, arange)` の one-hot になっている。ja-JP 10、en-US 0、auto 101。
- トークン：ONNX 版に付いている tokenizer.json は tokenizers 0.23 で読めない。transformers 版の tokenizer.json を `tokenizer.hf.json` として写して使う。
  - トークン番号 0〜13086 が vocab.txt と全部一致することを確かめた。
  - blank は 13087。

### Silero VAD・ECAPA
- Silero VAD は元から ONNX（onnxruntime）。
- ECAPA：埋め込み＋分類器だけを ONNX にした（85 MB）。Fbank と文ごとの平均引きは numpy（`lid/ecapa_onnx.py`）。
  - speechbrain の STFT は複素数のテンソルを通るので、ONNX に入れなかった。
  - FLEURS の ja / en 各100件を、1 秒と全長の2通りで torch 版と比べた（400 回）。
    - 判定は 400/400 一致。
    - 特徴量の差の最大は 7.7e-4、スコアの差の最大は 3.8e-5。
  - そのため、onnx 実装でも言語判定の既定は ECAPA のままでよい（nemotron_tag に替える必要はない）。
