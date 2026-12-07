# ステップ5 報告：英語 ASR、Nemotron、言語判定

## 結論

- 完了条件「日英が交互に話されるテスト音声で、ecapa と nemotron_tag それぞれの判定ミス率と、ミスした例を報告する」を満たした（下の「結果1」）。
- 誤判定の数（テスト音声 `stream_jaen.wav` は 180 秒、25 フレーズ）：

  | 方法 | 誤判定 |
  |---|---|
  | **ecapa**（発話 1 秒の時点で判定） | **1/25** |
  | nemotron_tag（フレーズ全体のタグ） | 2/25 |

  - nemotron_tag の誤りは2つとも、タグが**出なかった**ことによる。タグが出たときは、すべて正しかった。
- 推す組み合わせ：**ecapa + Haas（ja）+ Parakeet（en）**。
  - 精度は Nemotron より明らかに高い：Haas の CER 3.27 に対し Nemotron 11.01（ja）、Parakeet の WER 4.27 に対し Nemotron 10.14（en）。FLEURS dev 各 50 件。
  - ECAPA の判定にかかる時間は 37 ms（中央値）。
  - 既定の `lid` は `none`（日本語だけ）のまま。日英を混ぜるときは `--lid ecapa` を付ける。
- 実装したもの：
  - Nemotron：reread と native の両方。`pending.source = nemotron_native` も動く。
  - Parakeet：NeMo で読む。仕様の parakeet-mlx の代わりで、MLX は不要というユーザーの決定による。
  - Nemotron：transformers で読む。仕様の MLX 版の代わり（同じ理由）。
- 途中で見つけて直したもの：**小さい声で語頭が落ちる**。
  - FLEURS en_us は、元の録音の多くが -50〜-60 dBFS と非常に小さい。
  - 対策として、VAD が発話と判定する前の 0.5 秒もフレーズに含めるようにした（`segmenter.pre_roll_seconds`）。
  - 効果（日英交互の音声）：ja CER 2.86 → 1.67、en WER 8.68 → 5.94。
- **メモリ（10 GB の目安に近い）**：
  - ecapa + Haas + Parakeet は、読み込んだあと 5.6 GB で落ち着く。
  - ただし Parakeet を読み込む途中に、一時的に **8.8 GB** まで上がる。
  - 翻訳（ステップ6の llama-server）を先に起動すると、起動中に 10 GB を超えるおそれがある（下の「結果4」）。

## 結果1：言語判定（`runs/step5/lid/`、`runs/step5/*.settled.jsonl`）

### テスト音声で、判定だけを比べたもの（`tools/lid_eval.py`）

- 区切りは、パイプラインと同じ設定で行った（この計測は pre_roll なし）。
- フレーズの正解の言語は、重なりが一番長い発話の言語とした。

| 判定 | 誤り | タグなし |
|---|---|---|
| ecapa@1s（発話 1 秒。足りなければ直前の言語） | **1/25** | – |
| ecapa@all（フレーズ全体） | 0/25 | – |
| tag@1s（発話 1 秒の時点の Nemotron の出力） | 10/25 | 19 |
| tag@all（フレーズ全体。タグなしは直前の言語） | **2/25** | 2 |

### FLEURS dev の発話を1つずつ判定したもの（ja 100 件、en 100 件）

| 判定 | ja の誤り | en の誤り |
|---|---|---|
| ecapa@1s | 3（うち1件は区切れず） | 2 |
| ecapa@all | 0 | 0 |
| tag@1s | 98（うち 97 件はタグなし） | 45（すべてタグなし） |
| tag@all | 26（すべてタグなし） | 11（すべてタグなし） |

- Nemotron のタグは、**文末の句点の後ろにしか出ない**。
  - そのため、1 秒の時点ではほぼ出ない。
  - 句点で終わらない発話（読み上げの文末が途切れた発話、英語の native。結果2）でも出ない。
  - タグが出たときに言語を間違えた例は、0 件だった。
- ecapa は、フレーズ全体なら 0 件。1 秒の時点で誤るのは、次のような場合だった。

### 誤判定の例

| 方法 | 正解 | 判定 | 音声の内容（正解） | 判定に使った出力・スコア |
|---|---|---|---|---|
| ecapa | en | ja | Then, Lakkha Singh took the lead in singing the bhajans.（7.0〜14.1 秒） | logp ja -4.07 / en -8.41。Haas で読み「バッハシン、ツートゥンシインダーハージャンズ」 |
| nemotron_tag | ja | en | 警察によると、その遺体は1日ほど前からそこにあったという。（31.3 秒） | 出力「警察によるとその遺体は一日ほど前からそこにあったという」：句点がなくタグなし → 直前の en を引き継いだ |
| nemotron_tag | en | ja | U.S. President George W. Bush welcomed the announcement.（96.4 秒） | 出力が空（語頭が落ちていた。下の「結果3」）→ 直前の ja を引き継いだ |
| ecapa（発話単位） | ja | en | NPWSとオーストラリアのスポーツ射撃協会（NSW）の…（同じ文の2つの録音） | 頭の 1 秒が英字の略語 |
| ecapa（発話単位） | en | ja | Across the United States of America, there are approximately… | logp ja -9.57 / en -14.01 |
| ecapa（発話単位） | ja | – | まもなく暴動鎮圧用の装備を… | 録音が -61 dBFS で、VAD が発話と判定せず、フレーズができなかった |

- ecapa のスコアは、107 言語の対数確率から ja と en の2つだけを取り出したもの。両方とも低いのは、モデルが他の言語のほうが近いと見ているため。
- 英語の固有名詞の多い文（Lakkha Singh、bhajans）は、ecapa に ja と取られやすい。
  1 秒で決めるため、取り違えたフレーズは確定までそのまま。

## 結果2：Nemotron（transformers、`runs/step5/nemotron-check/`）

FLEURS dev 各 50 件。エンコーダは MPS fp16、デコーダと joint は CPU。

| 読み方 | ja CER | en WER | 1発話の時間（中央値） | reread と同じ文字列 |
|---|---|---|---|---|
| reread | 11.01 | 10.14 | ja 0.51 s / en 0.41 s | – |
| native 560 ms | 11.09 | 10.14 | ja 1.60 s / en 1.13 s（チャンク1つ 64 ms） | ja 45/50、en 7/50 |
| native 320 ms | 11.09 | 11.28 | ja 2.53 s / en 1.65 s | ja 12/50、en 1/50 |
| 参考：Haas / Parakeet | 3.27 | 4.27 | ja 0.31 s / en 0.22 s | – |

- 音声の長さの中央値は ja 12.2 秒、en 8.2 秒。
- native の時間は、発話全体をチャンクに分けて流した合計。実際は話している間に進むので、待ち時間にはならない。
  チャンク1つは 64 ms で、560 ms の音声に対して 0.11 倍の時間。
- 自前の貪欲デコードが、transformers の `generate` とトークン列まで一致することを確かめた（CPU fp32、ja 5 / en 5 件、10/10）。
- **英語の native は、文末の句点とタグを出さない**。
  - native 560 と reread の違い（en 43 件）は、すべて文末の「.」だけだった。
  - transformers 自身のストリーミング（`generate` に音声のジェネレータを渡す、モデルカードの方法）でも同じだった。こちらの実装の誤りではない。
  - 日本語は「。」と `<ja-JP>` が出る。
  - そのため、native で nemotron_tag を使うときは、finalize の結果にタグがなければ、フレーズを auto で読み直してタグを得るようにした（`pipeline.py` の `_settle_native`）。
- Nemotron の日本語の誤りは、数字の書き方の違い（「2時間」と「二時間」）では説明できない：CER strict 11.01、flex 10.46、kana 6.61。
  多くは固有名詞と漢字の選び方の誤りだった（例：ラッカ・シン → 落下進、先頭 → 戦闘、生態圏 → 生体系）。
- 単語ブースト：
  - **Nemotron**：transformers の実装にはない（mlx-audio にもない。ステップ0）。英語の語彙は、仕様どおり保留にする。
  - **Parakeet**：NeMo の boosting（ステップ4と同じ登録の仕方）が効くことは確かめた。
    - α=20 では、出力が「bushlakkha singh lakkha singh…」に変わる。
    - α=1〜5 では、「George W. Booth」→「Bush」のような直しは起きなかった。
    - 使うには、α の調整と英語向けのガード（大文字・小文字など）が要るので、保留とする。

## 結果3：実時間で流したもの（`stream_jaen.wav`、`runs/step5/run_stream.sh`）

- 最後の行以外は、pre_roll なしで測ったもの（pre_roll は結果4）。
- 時間は秒、中央値 / p95。「話し終わり→確定」には 0.7 秒の間を含む。

| 構成 | 判定ミス | ja CER | en WER | 話し終わり→確定 | 確定の読み | 途中結果1回 | ピークメモリ |
|---|---|---|---|---|---|---|---|
| **ecapa + Haas / Parakeet** | **1/25** | **2.86** | 8.68 | **0.948 / 1.078** | 0.192 | 0.190 | 7.68 GB |
| nemotron_tag + Haas / Parakeet | 2/25 | 9.31 | 7.76 | 1.349 / 1.601 | 0.506 | 0.232 | 7.55 GB |
| nemotron_tag + Nemotron（reread） | 2/25 | 7.88 | 14.61 | 1.144 / 1.356 | 0.300 | 0.218 | 3.08 GB |
| nemotron_tag + Nemotron（native、途中結果も native） | 2/25 | 7.88 | 15.53 | 1.152 / 1.282 | 0.451 | 0.126 | 2.91 GB |
| ecapa + Haas / Parakeet、**pre_roll 0.5**（既定） | 1/26 | **1.67** | **5.94** | 0.932 / 1.091 | 0.197 | 0.186 | 7.55 GB |

- 判定を誤ったフレーズは、別の言語の ASR で読まれ、その文が丸ごと崩れる。例：
  - 英語を Haas で読むと「バッハシン、ツートゥンシインダーハージャンズ」。
  - 日本語を Parakeet で読むと空になる。
- そのため、判定ミスが1つ増えるだけで、CER と WER は大きく動く（tag + Haas / Parakeet の ja 9.31 は、1フレーズが空になった分）。
- nemotron_tag + Haas / Parakeet は、Nemotron で読んでから Haas / Parakeet で読み直すので、確定の読みが 2.6 倍になる。
- native：
  - 途中結果は 0.126 秒で、reread の 0.218 秒より軽い。更新は 560 ms ごと（reread は 350 ms ごと）。
  - 確定は 0.451 秒かかった。日本語でも 0.44 秒なので、タグが出ずに読み直したフレーズが多いと考えられる（**未確認**。タグの有無はメトリクスに残していない）。
  - 1フレーズは長さで切れ、途中までの push が切れ目を越えていたので、reread に戻った（`settle_mode` が native 24、reread 1）。
- 確定テキストは入力の速さに依らないことを確かめた：`--speed 0` で流した結果が、実時間の結果と同じ CER・WER になった（下の pre_roll の表の「なし」の行）。

## 結果4：小さい声の語頭落ちと pre_roll（`runs/step5/preroll/`）

- 結果3の表で、96.4 秒の英語のフレーズが「George W. Booth welcomed the announcement.」となり、「U.S. President」が落ちていた。
- 原因：
  - この発話は RMS 0.0004（約 -68 dBFS）。Silero の確率が 0.35 に届くまで 0.5 秒かかった。
  - フレーズは、発話と判定された最初の窓から始まっていた（公式デモと同じで、その前の無音は捨てる）。
- FLEURS en_us dev は、元の録音のほうが小さい：RMS の中央値 0.0010、200 件中 138 件が 0.003 未満。
  - 元の tar.gz の音声とこちらの FLAC の RMS が一致することを確かめた。変換の誤りではない。
  - ja_jp は中央値 0.076 と、ふつうの大きさ。
  - 公式デモの音量しきい値（フレームの RMS 0.012）では、ピークが 0.012 に届かない発話（stream_jaen の英語 12 発話のうち 10）は、どのフレームも発話と判定されない（RMS はピークを超えないため）。
- 対策：`segmenter.pre_roll_seconds: 0.5`。
  - 発話と判定される前の直近 0.5 秒を、フレーズの頭に足す。
  - 「読む価値があるか」の長さの判定には数えない。そのため、途中結果を読み始めるタイミングと、雑音を捨てる規則は変わらない。
  - テスト2件を追加した。

効果（`--speed 0`、ecapa + Haas / Parakeet。確定は速さに依らない）：

| 音声 | pre_roll なし | pre_roll 0.5 秒 |
|---|---|---|
| stream_ja（日本語だけ） | CER 4.59 | **4.13** |
| stream_ja_noise10db（ピンクノイズ SNR 10 dB） | CER 9.98 | 10.09 |
| stream_jaen（日英交互） | ja CER 2.86 / en WER 8.68 | **ja 1.67 / en 5.94** |

- 戻った例：
  - 「George W. Booth…」→「U. S. President George W. Booth…」
  - 「Angry care products…」→「Handicraft products…」
  - 「similar mass-produced goods.」→「than similar mass-produced goods.」
- 悪くなった例：1フレーズが長くなり、10 秒の上限で文の途中（「運転手が / 刑事告訴される」の間の短い間）で切れた。2つに分かれても文字は落ちていない。
- stream_ja は、言語判定 ecapa でも日本語の25フレーズをすべて ja と判定した。CER 4.59 は、ステップ3の最終値（言語を ja に固定）と同じ。
- -61 dBFS のような極端に小さい入力は、pre_roll では救えない（VAD がそもそも発話と判定しない）。
  入力の音量を揃える処理（AGC）は、マイク入力を試すときに検討する。

## メモリ（`tools/memory_budget.py`、`runs/step5/memory_budget.jsonl`）

- 1つずつ読み込み、各モデルで 10 秒の音声を1回読んだあとに、プロセスの物理フットプリントを測った。
- ピークは 0.05 秒ごとに見た値。

| 足したもの | 増えた分 | 合計 | そこまでのピーク |
|---|---|---|---|
| Python + torch | – | 0.16 GB | – |
| Silero VAD | 0.02 GB | 0.18 GB | 0.18 GB |
| ECAPA | 0.34 GB | 0.52 GB | 0.52 GB |
| Haas | 3.66 GB | 4.17 GB | 4.63 GB |
| Parakeet | 1.41 GB | **5.59 GB** | **8.80 GB** |
| Nemotron | 1.27 GB | 6.86 GB | 8.80 GB |

- 推す構成（ecapa + Haas + Parakeet）は、読み込んだあと 5.6 GB で落ち着く。
- Parakeet の読み込み中だけ、8.8 GB まで上がる。
  - NeMo の `restore_from` が、fp32 の重み（2.4 GB）を読んだうえでモデルにも持つためと考えられる（**未確認**）。
  - 実時間の計測（0.25 秒ごと）の 7.68 GB は、この山を取り逃したもの。
- 翻訳（Hy-MT2-1.8B Q4_K_M、llama-server。ステップ6）は別プロセスで、まだ測っていない。
  - 重みのファイルは約 1.1 GB。
  - **ASR の読み込み中に llama-server も動いていると、合計で 10 GB 前後になるおそれがある。**
- ステップ6での手当て：
  - llama-server は ASR を読み込み終えてから起動する。
  - 足りなければ、Parakeet を fp16 で保存し直して、読み込み中の山を下げる。

## 作ったもの・変えたもの

- `src/jaen_live/asr/nemo/`
  - `transducer.py`：Haas と Parakeet に共通の部分。読み込みは CPU で行い、エンコーダだけ MPS fp16 に移す。boosting の登録もここ。
  - `haas.py`：これの子クラスにした。
  - `parakeet.py`：新規。
- `src/jaen_live/asr/hf/nemotron.py`：Nemotron を transformers で読む。
  - reread（`transcribe`）と native（`push` / `finalize` / `reset`）がある。
  - `language: fixed | auto`。auto のときは、出力末尾のタグを `ASRResult.lang` に入れ、本文からは除く。
- `src/jaen_live/lid/ecapa.py`：ECAPA。speechbrain のモジュールを直接組み、重みを `weights_only=True` で読む。ja と en の2択。
- `src/jaen_live/core/pipeline.py`：
  - 言語判定 ecapa / nemotron_tag。発話が 1 秒たまった時点で判定し、たまらないフレーズは直前の言語を引き継ぐ。
  - `pending.source = nemotron_native`：push は捨てずに順に処理し、間で区切れたら finalize する。
    長さで切れて push が切れ目を越えたら、ストリームを捨てて reread に戻る。雑音として捨てたら、ストリームも捨てる。
  - native のタグがないときは、読み直してタグを得る。
- `src/jaen_live/core/app.py`：モデルは種類ごとに1回だけ読む（tagger と ASR が同じ Nemotron なら共有する）。
- `src/jaen_live/audio/segmenter.py`：`pre_roll_seconds` を追加。
- 設定：
  - `asr.parakeet`、`asr.nemotron`（mode、chunk_ms、language、encoder_dtype）
  - `lid_seconds`、`ecapa`、`segmenter.pre_roll_seconds: 0.5`
  - CLI：`--lid`、`--asr-ja`、`--asr-en`、`--nemotron-mode`、`--nemotron-language`、`--pending`
- `pyproject.toml`：extra `lid = ["speechbrain>=1.1.2,<1.2"]`。
- `tools/`
  - `lid_eval.py`：判定だけの比較。
  - `nemotron_check.py`：reread と native の比較。`--reference` で generate との一致も見る。
  - `check_lid.py`：確定テキストの判定ミスと、言語ごとの CER・WER。
  - `memory_budget.py`：モデルごとのメモリ。
- テスト：合計 29 件、すべて通る。
  - `tests/test_lid_native.py`（4件）：ecapa の振り分けと短いフレーズの引き継ぎ、nemotron_tag の読み直し、native の途中結果と finalize、native が長さで切れたときの reread への戻り。
  - `tests/test_streaming_core.py`：pre_roll の2件を追加。

## 未確認・保留

- マイク入力：macOS のマイクの許可が要るので、まだ試していない。
- native の確定で、タグがなく読み直したフレーズの数（メトリクスに残していない）。
- 英語の語彙：Nemotron は不可。Parakeet は α の調整が要るので、保留。
- -60 dBFS 前後の入力に対する音量の揃え（AGC）。

## 再現

```bash
cd ~/Repos/jaen-live
runs/step5/run_eval.sh        # Nemotron の比較（FLEURS dev 各 50 件）と、言語判定だけの比較
runs/step5/run_stream.sh      # 実時間4通り（約 13 分）
S="data/stream"
uv run --no-sync --extra eval python tools/check_lid.py "$S/stream_jaen.json" runs/step5/*.settled.jsonl
runs/step5/run_preroll.sh CONFIG_WITHOUT_PREROLL.yaml   # pre_roll なし／あり（configs/default.yaml の pre_roll_seconds を 0.0 にしたもの）
uv run --no-sync --extra nemo --extra lid python tools/memory_budget.py vad ecapa haas parakeet nemotron
```
