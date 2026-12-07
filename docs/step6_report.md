# ステップ6 報告：翻訳

## 結論

- 完了条件「確定から訳文が表示されるまでの遅延を測って報告する」は、2つの音声を実時間で流して測った。
  - 日英交互の音声：180 秒、26 文。
  - 語彙つきの日本語の音声：146 秒、20 文。
- 確定→訳文の遅延（秒、中央値 / p95。`runs/step6/*.metrics.jsonl`）：

  | 音声 | 方向 | 確定→訳文 | うち llama-server への要求 | 話し終わり→訳文 |
  |---|---|---|---|---|
  | 日英交互（`stream_jaen`、ecapa） | 全体 | **0.88 / 1.63** | 0.88 / 1.34 | **1.87 / 2.67** |
  | | ja→en | 0.73 / 1.03 | 0.73 / 1.03 | 1.71 / 2.08 |
  | | en→ja | 1.18 / 1.80 | 1.12 / 1.58 | 2.09 / 2.83 |
  | 日本語＋語彙（`stream_ja_terms`、boost） | ja→en | 1.03 / 1.49 | 1.01 / 1.23 | 2.12 / 4.69 |

  - en→ja が遅いのは、出力のトークンが多いため（日本語の訳文のほうが長い）。
  - 話し終わり→訳文の p95 4.69 秒は、最大長（10 秒）で切ったフレーズの中の文によるもの（下の「遅延の内訳」）。
- 構成：
  - llama-server（llama.cpp）で Hy-MT2-1.8B Q4_K_M を動かし、HTTP（`/v1/chat/completions`）で呼ぶ。Mac・Windows・Linux で同じ呼び方。
  - サーバーは jaen-live が自分で起動する。起動済みのものを使うときは `--mt-url`。
  - Mac では Metal で動かす。
- サンプリングは公式の推奨値：temperature 0.7、top_p 0.6、top_k 20、repeat_penalty 1.05。
- プロンプトは公式テンプレートを使い、**公式どおりの並び**とした。
  - ただし文脈のテンプレートには「訳文だけを出す」の一文を足した。
  - 仕様の「固定部分を先頭に置く」は、文脈を入れるときには採らなかった。指示文を先頭に移すと、文脈まで訳してしまったため（下の表）。
- メモリ：
  - llama-server は物理フットプリント 0.2〜0.4 GB。これに加えて、重み 1.1 GB がファイルの割り当て（mmap）として常駐する（RSS 1.4 GB）。
  - ASR（ピーク 7.55 GB）と合わせて、**約 9 GB**。10 GB 未満だが近い。
  - llama-server は ASR を読み込み終えてから起動する。ASR の読み込み中の山（8.8 GB）と重ならないようにするため。

## 作り

- `src/jaen_live/mt/sentences.py`：確定テキストを文に分ける。
  - 文末：日本語は「。？！?!」、英語は「.?!」。
  - 英語の「.」は、後ろが空白か終わりで、前の語が略語でも1文字でもないときだけ文末とする。
    「U.S.」「U. S.」「George W. Bush」「Mr.」「3.5」で切らない。
  - 文末のない断片は保留し、次の確定（同じ言語）につなげる。言語が変わったら、保留分を1文として出す。
- `src/jaen_live/mt/translator.py`：パイプラインの sink の1つ。
  - 訳すのは専用のスレッド1本で、ASR の推論スレッドを止めない。文は届いた順に訳す。
  - 文脈：同じ言語の直前の 2 文（原文）。別の言語の文は入れない。
  - 用語：その文に出てくる語彙の語だけ（`Glossary.terms_in`。ステップ4の語彙ファイルの `en`）。
  - スロット：ja→en はスロット 0、en→ja はスロット 1。llama-server のプロンプトキャッシュを方向ごとに残すため。
  - 断片を待つ長さ：
    - 最大長で切ったフレーズの断片：12 秒（`mt.hold_cut_seconds`）。続きは次のフレーズにある。
    - 間で区切れたフレーズの断片：**0 秒**（`mt.hold_seconds`。すぐ訳す）。理由は下の「断片の扱い」。
- `src/jaen_live/mt/prompts.py`：プロンプト（下）。
- `src/jaen_live/mt/llama_server.py`：llama-server の起動・停止と、HTTP の呼び出し。
  - 標準ライブラリ（urllib）だけで書いた。
  - `gpu_layers: auto` は、Mac と、nvidia-smi のある環境（CUDA 版の llama.cpp を想定）では 99、それ以外（Windows CPU）では 0。
  - API の項目は、インストール済みの llama-server（build 12110、commit cd959bae9）の `tools/server/README.md` で確かめた（`research/llama-server/README.md`）：
    - llama.cpp 独自の項目（top_k、repeat_penalty、cache_prompt、id_slot）を、OpenAI 形式の本文にそのまま書ける。
    - 応答の `timings.cache_n` に、キャッシュから使い回したトークン数が入る。
- `Settled` イベントに `by_pause` と `speech_end_clock`（計測用）を足した。
- 計測：`kind: "translation"` のメトリクス（`translation_latency`、`translation_seconds`、`translation_queue_wait`、`speech_to_translation`、`cache_n` など）。終わりの要約に `translation` として中央値と p95 を出す。
- 設定：`mt.*`（`configs/default.yaml`）、`--translate`、`--mt-url`。
- テスト：`tests/test_mt.py`（5件）。合計 34 件、すべて通る。
  - 文の分け方（日本語、英語の略語と頭文字）。
  - 断片のつなぎと、言語が変わったときの吐き出し。
  - プロンプトの形。
  - 偽のクライアントでの翻訳スレッド（順序、文脈、スロット、待ち）。

## プロンプト（`runs/step6/mt-eval/`、`tools/mt_eval.py`）

- 公式テンプレート（tencent/Hy-MT2-1.8B-GGUF の README）のうち、次を使う：
  - 用語：「Terminology」
  - 文脈：「Structured Data 2」（`[Background Information]`）
  - どちらもないとき：「Default Translation」
- 言語名は、英語のプロンプトなので英語で書く（カードの注記）。
- 比べ方：
  - FLEURS dev の ja と en を `sent_id` で対にし、各方向 60 文を、4通りのプロンプトで訳した。
  - 文脈は、`sent_id` が1つ前・2つ前の文。
  - **FLEURS では番号が続いていても別の記事の文だった**ので、この比較で分かるのは、関係のない文脈を入れたときの害だけ。文脈で訳がよくなるかは測れない。
  - 「はみ出し」は、出力に前置き（「翻訳」「背景」など）が入ったか、正解の 1.8 倍より長いもの。

| プロンプト | ja→en chrF | はみ出し | en→ja chrF | はみ出し |
|---|---|---|---|---|
| 文脈なし（Default） | 54.27 | 0/60 | 39.19 | 0/60 |
| 文脈あり、公式のまま | 53.07 | 0/60 | 35.98 | **8/60** |
| **文脈あり、公式＋「訳文だけを出す」（採用）** | 53.12 | 0/60 | 36.89 | 0/60 |
| 文脈あり、指示文を先頭に（固定部分を先頭） | 46.17 | 10/60 | 27.91 | **58/60** |

- 公式のままのはみ出しの例（en→ja）：
  ```
  提供された背景情報を考慮して、以下のように翻訳します。\n\n【原文】\nその場所を、それにふさわしい尊厳…
  ```
- 指示文を先頭に置くと、背景情報の文まで訳した。例：ja→en で、原文と関係のない、背景の文の英訳が出た。
- 採用した形（用語と文脈の両方があるとき）：
  ```
  Reference the following translations:
  シントラ translates to Sintra

  [Background Information]
  （直前の文）

  Please translate the following text into English, taking the provided background information into consideration. Note that you must ONLY output the translated result without any additional explanation.

  [Source Text]
  シントラへ行く。
  ```
- プロンプトキャッシュ：
  - 文脈がないときは、指示文が先頭なので、まるごと使い回せる。
  - 文脈があるときは、使い回せるのはチャットテンプレートの頭だけ。実時間の計測では、プロンプトの約 5% だった。
  - 文脈ありのプロンプトは約 130 トークン、なしは約 50 トークン。1文あたり約 0.15〜0.2 秒遅くなる（公式のままの行と文脈なしの行の比較。キャッシュの効き方の違いも混ざっている）。
  - 関係のある文脈で訳がよくなるか（代名詞、日本語の主語の省略など）は、まだ測っていない。
    仕様どおり文脈 2 文を既定にした。`mt.context_sentences: 0` で外せる。

## 断片の扱い

- 最初の計測では、間で区切れたフレーズの断片も 2 秒待った（`runs/step6/first/`）。
- しかし、間で区切れた確定から次の確定までは、最短でも 2.27 秒だった（2つの音声の全部）。
  次のフレーズの発話と、0.7 秒の間が要るため。
- そのため、2 秒待っても1つもつながらず、断片の6文が 2 秒遅れただけだった。
- Haas は文末の「。」を書かないことがある（例：「…文字通りに発音されます」）。これは間で区切れた断片になる。
- 断片を待つ長さは、次のように決めた：
  - 間で区切れたフレーズ：待たずに訳す（0 秒）。
  - 最大長で切ったフレーズ：12 秒待つ。実際につながった例：「警察によれば、写真家をはねた車の運転手が / 刑事告訴される可能性は低いとのことです。」

## 遅延の内訳

- 待ち行列は、ほぼ空だった（中央値 0、p95 0.0〜0.7 秒）。翻訳は話す速さに追いついている。
- 1回の要求：
  - ja→en は約 0.73 秒、en→ja は約 1.1 秒。
  - 生成は約 25 ms/トークン。出力は中央値 22〜24 トークン。
- 話し終わり→訳文 ≒ 話し終わり→確定（0.96 秒。0.7 秒の間を含む）＋ 確定→訳文（0.88 秒）。
- 最大長で切ったフレーズの中の文は、話し終わりから訳文まで 3.9〜5.0 秒かかった（語彙つきの音声で5文）。
  - 文の終わりの間が 0.7 秒より短いと、フレーズは 10 秒の上限まで続き、そこでその間の位置で切られる。
  - 確定がそこまで遅れる（翻訳の遅れではない）。
  - これを縮めるには、区切りの間（0.7 秒）を短くするか、最大長を短くする。ステップ7の比較で扱う。
- 翻訳と同時に動かしたときの ASR への影響は、小さかった：
  - 日英交互：話し終わり→確定 0.932 → 0.958 秒。
  - 語彙つき：途中結果の読みが捨てられた数 0 → 3。

## 訳文の例（日英交互、`runs/step6/jaen-ecapa.metrics.jsonl`）

```
[ja] その後二時間のうちにさらに三つの爆弾が官庁施設の付近で爆発しました。
     → Within the next two hours, three more bombs exploded near the government building.
[ja] 警察によれば、写真家をはねた車の運転手が刑事告訴される可能性は低いとのことです。   （最大長で切れた2フレーズをつないだ文）
     → According to the police, the driver of the car that hit the photographer is unlikely to fa…
[en] U. S. President George W. Booth welcomed the announcement.   （ASR の誤り Bush → Booth がそのまま残る）
     → 米国のジョージ・W・ブース大統領は、その発表を歓迎した。
[en] Saltwater crocodiles do not actively live in the ocean.
     → 海鯨は海洋で積極的に生活するわけではありません。   （翻訳の誤り）
[ja held] 全ワッハシング、ツイストイインストーシャンズ   （言語判定の誤りで、英語を Haas で読んだもの）
     → All good, twist inspirators
```

- 訳の質は、この段階では測る対象ではない（仕様の完了条件は遅延）。
- 参考に、FLEURS 60 文の chrF を上の表に載せた（ASR を通さない原文からの訳）。

## メモリ

- `vmmap --summary` で、翻訳を1回した後の llama-server を見た：
  - 物理フットプリント：190 MB。
  - mapped file：1.1 GB が常駐。
  - RSS：1.4 GB。
- 実時間の計測の終わりでは、フットプリント 0.42 GB だった（KV キャッシュなど）。
- 重みはファイルの割り当てなので、メモリが足りなくなれば OS が捨てて読み直せる。ただしそうなると翻訳が遅くなる。
- 合計の見込み：
  - ASR：ecapa + Haas + Parakeet で、ピーク 7.55 GB（実時間の計測）、落ち着いた状態 5.6 GB。
  - これに llama-server の約 1.6 GB を足すと、ピーク約 9.2 GB、落ち着いた状態 約 7.2 GB。

## 未確認

- Windows（CPU、`-ngl 0`）での速さ。ステップ9で測る。
- 関係のある文脈（同じ話の前の文）で、訳がよくなるか。
- CAT-Translate（比較用）は、まだ載せていない。プロンプトの形が違うので、`mt/prompts.py` に分けて足す。

## 再現

```bash
cd ~/Repos/jaen-live
runs/step6/run_stream.sh     # 実時間2通り（日英交互 + ecapa、日本語 + 語彙）。llama-server は自分で起動する
uv run --no-sync python tools/translation_report.py runs/step6/jaen-ecapa.metrics.jsonl runs/step6/ja-terms.metrics.jsonl
D="data/fleurs"
uv run --no-sync --extra eval python tools/mt_eval.py --ja "$D/fleurs_ja_jp_dev.jsonl" --en "$D/fleurs_en_us_dev.jsonl" \
  --limit 60 --out runs/step6/mt-eval
```

- モデル：`models/hy-mt2/Hy-MT2-1.8B-GGUF/Hy-MT2-1.8B-Q4_K_M.gguf`
  - 1,133,080,448 バイト。
  - ライセンス：Apache-2.0（LICENSE.txt 同梱。step0 で報告済み）。
- 使ったもの：llama-server 0.9.0（build 12110、Homebrew、Metal）。
- README の注記：「この gguf は STQ カーネル（llama.cpp PR #22836、未マージ）が要る」とある。
  - その PR は 1.25 ビットの三値量子化（STQ1_0）のもので、Q4_K_M はそれなしで読めた。
