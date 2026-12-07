# ステップ7 報告：計測ログと比較スクリプト（Mac）

## 比較表（Mac M1 16GB、`runs/step7/compare.md` / `compare.csv`）

同じ WAV を組み合わせごとに別のプロセスで実時間で流した（モデルは1つずつ読み込み、終われば解放）。
日本語は `stream_ja.wav`（159.3 秒、FLEURS ja の24発話）、英語は `stream_en.wav`（182.4 秒、FLEURS en_us の24発話）。
言語判定なし・語彙なし・翻訳なし、途中結果の間隔 Δ = 350 ms、フレーズの最大長 10 秒。

| モデル | 実装 | 精度 | モード | チャンク | デバイス | 言語 | 誤り率 | 途中の読み 中央値/最大 (s) | 確定の読み 中央値/最大 (s) | 話し終わり→確定 中央値/p95 (s) | ピークメモリ | 捨てた途中 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| haas | nemo | fp16-enc | reread | - | mps | ja | CER 4.13 | 0.194 / 0.273 | 0.186 / 0.258 | 0.904 / 1.004 | 4.38 GB | 0 |
| haas | nemo | fp32 | reread | - | cpu | ja | CER 4.13 | 0.289 / 0.441 | 0.350 / 0.421 | 1.157 / 1.336 | 5.59 GB | 15 |
| parakeet | nemo | fp16-enc | reread | - | mps | en | WER 4.30 | 0.205 / 0.519 | 0.200 / 0.273 | 0.932 / 1.130 | 5.72 GB | 3 |
| parakeet | nemo | fp32 | reread | - | cpu | en | WER 4.30 | 0.302 / 0.457 | 0.377 / 0.518 | 1.152 / 1.517 | 5.57 GB | 24 |
| nemotron | hf | fp16-enc | reread | 560 | mps | ja | CER 11.70 | 0.239 / 0.514 | 0.298 / 0.383 | 1.027 / 1.137 | 3.42 GB | 10 |
| nemotron | hf | fp16-enc | native | 560 | mps | ja | CER 11.47 | 0.124 / 0.543 | 0.197 / 0.448 | 0.895 / 0.952 | 2.84 GB | 0 |
| nemotron | hf | fp16-enc | native | 320 | mps | ja | CER 12.96 | 0.112 / 1.528 | 0.179 / 0.425 | 0.884 / 1.013 | 2.84 GB | 0 |
| nemotron | hf | fp16-enc | reread | 560 | mps | en | WER 7.69 | 0.284 / 1.701 | 0.329 / 0.447 | 1.126 / 1.460 | 3.66 GB | 23 |
| nemotron | hf | fp16-enc | native | 560 | mps | en | WER 7.92 | 0.128 / 0.685 | 0.188 / 0.445 | 0.842 / 0.914 | 2.89 GB | 0 |
| nemotron | hf | fp16-enc | native | 320 | mps | en | WER 8.37 | 0.113 / 1.109 | 0.163 / 0.503 | 0.871 / 1.244 | 2.90 GB | 0 |

ONNX の行（ステップ8）は `docs/step8_report.md` に足す。mlx は使わない方針（ユーザー判断）なので列はない。

### 列の意味
- 精度：fp16-enc はエンコーダだけ float16（MPS の既定）、前処理とデコードは CPU・float32。
- 誤り率：確定テキストを全部つないだものと、正解の発話を全部つないだものを比べる。
  - 日本語：jacer の cer_strict。
  - 英語：whisper-normalizer の EnglishTextNormalizer で両方を正規化してから単語の編集距離（WER）。
- 途中の読み：reread では途中結果の読み直し1回、native では push 1回（届いたチャンクを読む）の時間。
- 確定の読み：フレーズを閉じてから確定テキストを出すまでの推論の時間。native では、残りの push と finalize の時間。
- 話し終わり→確定：VAD が話し終わりとした時刻から確定を出すまで。間で区切れたフレーズだけを数える。
  間の判定待ち（pause_seconds 0.7 秒）を含むので、0.7 秒が下限になる。
- ピークメモリ：プロセスの物理フットプリント（MPS に置いた分を含む）。
- 捨てた途中：推論が追いつかず、捨てた途中結果の読み直しの回数。

## 読み取れること
- Haas と Parakeet の誤り率は、MPS（エンコーダ fp16）と CPU（fp32）で同じだった。CPU は読み直しが約 1.5 倍遅い。
  そのため途中結果を捨てる回数が増え（Haas 15、Parakeet 24）、確定も 0.25 秒ほど遅れる。
- Nemotron は native のほうが速い。読み直しの代わりに続きだけを足すので途中結果を捨てず、確定も 0.1〜0.3 秒早い。
  誤り率も reread とほぼ同じ（ja 11.47 vs 11.70、en 7.92 vs 7.69）。
  320 ms チャンクは 560 ms より誤りが増え（ja +1.5、en +0.45）、確定の速さはほとんど変わらない。
- 誤り率は Haas（ja 4.13）と Parakeet（en 4.30）が Nemotron（ja 11.5、en 7.7）よりはっきり低い。
  既定（Haas / Parakeet の reread）はこのままにする。
- 途中の読みの最大値が大きい行（Nemotron reread en 1.70 s、native320 ja 1.53 s）がある。中央値は 0.1〜0.3 秒。
  遅い回はフレーズの最初とは限らず、途中にも散らばっている（reread en で 0.45 秒を超えたのは 25 フレーズ中 10 回）。
  原因は確かめていない（MPS で入力の長さが変わるたびに起きる再コンパイルを疑っている）。
- メモリは 1 モデルあたり 2.8〜5.7 GB。ステップ5の常駐の山（ECAPA＋Haas＋Parakeet＋llama-server で約 9.2 GB）を超えるものはない。

## 計測ログ（フレーズごとの JSONL、`--metrics`）
1行が1フレーズ（`kind: "phrase"`）：
- 音声上の時刻：start / end / speech_end。
- by_pause、settle_latency（話し終わり→確定）、settle_queue_wait、settle_seconds。
- pending_reads（途中の読み直しを全部）、pending_read_median / max、pending_delay_median。
- lid_seconds / lid_scores、memory_gb（確定した時点のフットプリント）。

1行が1文（`kind: "translation"`、ステップ6）：
- translation_latency、translation_seconds、translation_queue_wait。
- speech_to_translation（話し終わり→訳文表示）。

終わりの `summary` に各項目の中央値と p95、捨てた途中の数、ピークメモリ、設定を出す。

## 作ったもの
- `tools/compare.py`：組み合わせ（YAML）ごとに `jaen-live --plain --input WAV` を別プロセスで流し、表を作る。
  - `--only NAME`：その組み合わせだけ流す。
  - `--skip-existing`：結果のあるものは流さない。
  - `--table-only`：流さずに表だけ作る。
  - `--merge 他の環境の compare.csv`：Windows の列（ステップ9）を同じ表に入れる。
- `configs/compare_mac.yaml`：Mac の組み合わせ。ステップ8の ONNX も含む。
- `pipeline.py`：フレーズの記録に pending_reads（全部）と memory_gb を足した。
- `pyproject.toml`：eval に whisper-normalizer（MIT）と sacrebleu（Apache-2.0）。
- テストの WAV：`data/stream/stream_en.wav`（＋ .json。tools/make_stream_wav.py）。

## 再現
```bash
uv run --extra nemo --extra eval python tools/compare.py --config configs/compare_mac.yaml --out runs/step7
```
組み合わせ1つは 3〜4.5 分（実時間で流すため）。10 組で約 32 分。
