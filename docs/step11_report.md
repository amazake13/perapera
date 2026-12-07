# ステップ11 報告：CAT-Translate を ONNX で組み込む

ユーザーの依頼：「組み込んで / Onnxだけでよい / いけたら3.3bとかも気になるしそれが本命かも / 量子化は必要だろうが」

## 結論（2026-12-08 時点）
- 翻訳の動かし方を2つから選べるようにした：`mt.engine: llama-server`（これまでの Hy-MT2、GGUF）と `mt.engine: onnx`
  （CAT-Translate の ONNX INT4 を onnxruntime-genai でサイドカーの中で動かす。llama-server が要らない）。既定は llama-server のまま。
- 0.8b・1.4b は書き出し・確認・Mac と Windows の計測まで済んだ。3.3b は CI で書き出し直し中（下の「3.3b」）。
- FLEURS の chrF では 0.8b・1.4b とも Hy-MT2 とほぼ同じ。Mac では 0.8b が Hy-MT2（Metal）より速い。

## モデルとライセンス
| モデル | 元 | ライセンス | INT4 の大きさ |
|---|---|---|---|
| CAT-Translate-0.8b | cyberagent/CAT-Translate-0.8b @ b555f93e | MIT | 1.07 GB |
| CAT-Translate-1.4b | cyberagent/CAT-Translate-1.4b @ 25412094 | MIT | 1.73 GB |
| CAT-Translate-3.3b | cyberagent/CAT-Translate-3.3b @ 47e38233 | MIT | 3.47 GB（前の書き出しの artifact） |

- 実行に足したもの：onnxruntime-genai 0.20.0（MIT。onnxruntime>=1.32.0 が要る。Mac arm64・Windows amd64・Linux の wheel あり）。
  トークン化は tokenizers（Apache-2.0。もとから依存にある）。どちらも uv.lock で固定。
- Linux + NVIDIA は onnxruntime-genai-cuda と `-e cuda` で書き出したモデルが要る（`mt.onnx.device: cuda`。コードの分岐だけで未確認）。

## 書き出し（`.github/workflows/export-cat.yml`）
- 16 GB の Mac では書き出せない（int4 の途中で fp32 の重みを全部メモリに広げる。3.3b は 13.4 GB）ので、ubuntu-latest の CI で書き出す。
- `python -m onnxruntime_genai.models.builder -p int4 -e cpu --extra_options algo_config=k_quant_mixed`。
  k_quant_mixed は lm_head と一部の層を int8 にする混ぜ方（llama.cpp の Q4_K_M に近い）。埋め込みは fp32 のまま。
- 依存は `tools/export/cat-requirements.txt`（ハッシュ付き。torch 2.15.0+cpu、transformers 5.26.0、onnxruntime 1.32.0、onnxruntime-genai 0.20.0）。
- できたものは下書き（draft）のリリースに置く。1.9 GB を超えるファイルは `.partNN` に分ける。SHA256SUMS 付き。
- 0.8b を2回書き出したら、全ファイルの sha256 が同じだった（再現できる）。
- 書き出しのピークのメモリ（`/usr/bin/time -v`）：0.8b 11.8 GB、1.4b 15.2 GB、3.3b 15.5 GB（スワップ込み）。時間は 2 / 3.7 / 16 分。

## 元のモデル（transformers）との突き合わせ（`tools/check_cat_onnx.py`、会話の 12 文、貪欲）
| | プロンプトのトークン一致 | 訳文が完全一致 | 文字の類似度の平均 |
|---|---|---|---|
| 0.8b fp32 で書き出したグラフ（グラフの確認） | 12/12 | **12/12** | 1.0 |
| 0.8b INT4 | 12/12 | 5/12 | 0.81 |
| 1.4b INT4 | 12/12 | 3/12 | 0.88 |

- fp32 で全部一致するので、グラフとチャットの形・トークン化は正しい。INT4 の違いは量子化による言い回しの違い（見た範囲では、意味が変わったものはなかった）。

## 訳の質と速さ（FLEURS dev、60 文ずつ、chrF。`tools/mt_eval.py --engine onnx`。Mac M1）
| | 日→英 chrF | 英→日 chrF | 1文の秒（中央値）日→英 / 英→日 |
|---|---|---|---|
| Hy-MT2 1.8B Q4_K_M（llama-server、Metal） | 54.27 | 39.19 | 0.893 / 1.198 |
| CAT 0.8b INT4（CPU） | 53.58 | 39.81 | 0.631 / 0.432 |
| CAT 1.4b INT4（CPU） | 53.71 | 38.29（はみ出し1件） | 0.753 / 0.674 |
| CAT 3.3b INT4（CPU） | 未 | 未 | 未 |

- 会話の 12 文（`tools/bench_cat_onnx.py`、最初の1文は温め）：

| | 読み込み | 1文の秒（中央値 / 最大） | prefill（中央値） | 生成の速さ |
|---|---|---|---|---|
| Mac M1、0.8b | 1.2 秒 | 0.28 / 0.70 | 0.10 秒 | 57 tok/s |
| Mac M1、1.4b | 13.0 秒（外付けからの初回） | 0.41 / 0.71 | 0.14 秒 | 39 tok/s |
| Windows（CI、AMD EPYC 7763）、0.8b | 1.5 秒 | 0.60 / 0.84 | 0.31 秒 | 36 tok/s |
| Windows（CI、同）、1.4b | 2.2 秒 | 1.07 / 1.63 | 0.53 秒 | 21 tok/s |

## 文字起こしと一緒に流したとき（`data/stream/stream_jaen.wav`、180 秒、onnx fp32 の ASR、ECAPA。Mac M1）
| 翻訳 | 確定の遅れ（中央値 / p95） | 捨てた pending | 訳す時間（中央値 / p95） | 話し終わり→訳（中央値 / p95） | ピークのメモリ |
|---|---|---|---|---|---|
| Hy-MT2（llama-server、Metal） | 1.422 / 1.853 | 15 | 0.913 / 1.683 | 2.369 / 3.215 | サイドカー 5.12 GB ＋ llama-server 0.44 GB（RSS。Metal の分は入らない） |
| CAT 0.8b（サイドカーの中、CPU） | 1.369 / 1.669 | 33 | 0.654 / 0.991 | 2.034 / 2.618 | サイドカー 6.01 GB |
| CAT 1.4b（同） | 1.314 / 1.751 | 36 | 0.885 / 1.332 | 2.215 / 3.303 | サイドカー 6.56 GB |

- どれも 26 文すべて訳が出た。常駐の合計は 10 GB より下。
- CAT は ASR と同じプロセスで CPU を取り合うので、捨てた pending（話している途中の表示の更新）が倍ほどになった。確定の遅れは変わらない。
- Windows（CI）で `tests/assets/en_short.wav` を Parakeet INT8 と一緒に流すと、0.8b で訳す時間の中央値 1.41 秒、1.4b で 2.24 秒（訳は2文）。WER は 15.91 で Mac と同じ。

## 使い方
```sh
uv run jaen-live --mic --lid ecapa --translate --mt-engine onnx                                  # 既定は 3.3b
uv run jaen-live --mic --lid ecapa --translate --mt-engine onnx --set mt.onnx.model=CAT-Translate-0.8b-onnx-int4
```
- `mt.onnx.model` がフォルダの名前だけなら `models_dir/cat-translate/` の下を見る。パスも書ける。
- アプリ：設定の「翻訳の動かし方」を onnx にし、「翻訳（onnx）のモデル」を選ぶ。変えるとサイドカーを起動し直す（llama-server は起動しない）。
- プロンプトはモデルカードのとおり：`Translate the following {Japanese|English} text into {English|Japanese}.\n\n{本文}`。
  用語集と前の文脈は CAT には渡さない（公式の書き方がないため）。

## 3.3b
- 前の書き出し（artifact）は 3.47 GB で、transformers 版の訳では3つの中でいちばん良かった（1.4b は日→英で日本語をそのまま返したものが1件）。
- その artifact は元の tokenizer に戻す前のもの。手元に落とすのも遅い（artifact は 0.3〜0.45 MB/s）。直した書き出しをやり直したら、
  ランナーが応答しなくなって落ちた（「The hosted runner lost communication with the server」）。書き出しの処理だけ
  `systemd-run --scope -p MemoryMax=13G` で実メモリを抑え、超えたぶんをスワップに出すようにしてやり直している。

## 行き止まりとはまりどころ
- **トークン化が3通り**：同じ tokenizer.json でも、transformers 5.26 の AutoTokenizer（LlamaTokenizer）は1文字ずつ（76 トークン）、
  onnxruntime-genai 0.20 の og.Tokenizer は細かすぎ（58）、tokenizers ライブラリは 24 で sentencepiece と同じ。
  og.Tokenizer だと訳が崩れる。→ GenaiClient は tokenizers で encode / decode する。突き合わせの基準も tokenizers で作る。
- **builder が tokenizer.json を壊して保存する**（transformers で保存し直すため、1文字ずつの形の 2.6 MB のファイルになる）。
  → 書き出しのあとで元の tokenizer のファイル（tokenizer.json・tokenizer.model・tokenizer_config.json・special_tokens_map.json）を戻す。
- **GitHub Actions の artifact は手元に落とすのが遅い**（0.3〜0.45 MB/s）。下書きのリリースなら 12.5 MB/s。HF の CDN は 15.7 MB/s。
- **onnxruntime と onnxruntime-genai を同じプロセスで読むと**、Mac で objc の重複クラスの警告（MATStreamingSessionDelegate）が出る。
  ASR と翻訳を一緒に流しても落ちなかった。
- **plain の表示で訳が「→ 」だけに見えた**：rich が空白のない長い日本語を丸ごと次の行に送っていた（訳は出ていた）。
  plain では折り返さないようにした。
- **3.3b の書き出しでランナーが落ちた**（上）。

## Hugging Face
- `amazake13/CAT-Translate-0.8b-onnx-int4`・`amazake13/CAT-Translate-1.4b-onnx-int4` を作り、重み・元の tokenizer・LICENSE・カードを置いた（**非公開**）。
  カードの使い方のコードは手元の 0.8b でそのまま動くことを確かめた。
- 公開に切り替えるのは、ユーザーの確認を待っている。

## まだのこと
- 3.3b：書き出し → 突き合わせ → Mac の FLEURS・ストリーミング（メモリ 10 GB の確認）→ HF。
- アプリのモデルの一覧（`assets/models/manifest.json`）に CAT を足す（HF の公開のあと。URL は revision で固定する）。
- 既定をどうするか（Mac は 3.3b の結果を見て決める。Windows の CPU は 0.8b か 1.4b）。
- 下書きのリリースを消す（HF に置いたあと）。
