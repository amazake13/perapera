# ステップ4 報告：語彙

## 結論

- **採った方式：NeMo の boosting**（Haas の方法。2回デコードし、ガードをかける）。CPU・MPS（デコードは CPU）で動く。
- 読みで照合する後処理（fugashi + unidic-lite）も実装した。
  - ASR の実装に依らないので、ONNX 版など boosting が使えない場合の代わりになる。
  - boosting と後処理は、設定で選べる：`glossary.asr: none | boost | post | boost+post`。
- 既定の使い方：
  - 確定の読み直しだけに使う。途中結果にも使うときは `glossary.pending: true`。
  - 強さ alpha の既定は **1.0**。Haas の既定は 2.0 だが、評価で 2.0 は誤挿入が出たので下げた（下の表）。
- 完了条件「固有名詞を含むテスト音声で、語彙あり/なしの違いを報告する」は、次の2つで確かめた。
  1. FLEURS ja test 650 件を1発話ずつ読んだもの。語彙の語は 40 語で、そのうちいずれかを含む文は 113 件。
  2. その中の 20 発話をつないだストリーミング音声（146 秒）を、実時間で流したもの。

## 途中で見つけた不具合：boosting がまったく効いていなかった

- 最初の評価（650件）で、語彙ありとなしの違いは 2 件だけだった。
  2 件とも、語彙の表記への書き換え（`vocab.format`。ひらがな・カタカナを区別せずに照合して表記に直す処理）によるものだった。
- 原因：NeMo は、語彙の木をデコーダに登録する処理を `model.transcribe()` の中（`_transcribe_on_begin`）でしか行わない。
  - こちらは速さのため、デコーダ（`rnnt_decoder_predictions_tensor`）を直接呼んでいる。
  - そのため登録されず、「Boosting tree requested … not compiled, skipping」の警告が出るだけで、語彙は無視されていた。
  - この警告は、NeMo の大量の警告と一緒にログから除いていて、見落とした。
- 直し方：`NemoTransducer.biasing_requests()`（`src/jaen_live/asr/nemo/transducer.py`）で、自分で登録するようにした。
  - 登録は語彙ごとに1回だけ行い、以後は同じ番号を使い回す。
- ステップ2の「語彙あり」の時間（14 秒で 410 ms）も、語彙が効いていない状態で測ったものだった（docs/step2_report.md に注記した）。
  効いた状態の時間は下の結果2にある：確定の読みが 0.19 秒から 0.27 秒になる。

## 結果1：FLEURS ja test 650 件（`runs/step4/fleurs-eval-glossary/`）

エンコーダは MPS fp16、デコードは CPU。CER は jacer の strict。

| 方式 | CER 全件 | CER 語を含む 113 件 | 語の再現（出現 132 回） | 誤挿入 |
|---|---|---|---|---|
| none | 3.68 | 4.32 | 97/132 | 0 |
| post（後処理だけ） | 3.67 | 4.24 | 99/132 | 0 |
| **boost α=1**（既定） | **3.56** | **3.71** | **115/132** | **0** |
| boost α=2（Haas の既定） | 3.59 | 3.68 | 120/132 | 5 |
| boost + post | boost と同じ | 同じ | 同じ | 同じ |

- 「誤挿入」は、正解にない語彙の語が出力に出た回数。α=2 では次のような例があった：
  - 「芸能ニュースサイト」→「芸能ニューオリンズ」
  - 「プリトヴィッツェ湖群」→「ブエノスアイレス国立公園」
  - 「ファティマの聖母の聖域」→「ファーガソン域」
  - 「リー・シェンロン」→「リーシェンゲン」
  - Haas の README にあるとおり、ガードは「語をまるごと書いた」誤りを止められない。
- 語彙なしで正しく書けていた語（語彙の後半 17 語。アフリカ、ベルリンなど）は、boost で1つも崩れなかった。
- 語彙ありでも取りこぼした語の例：
  - 「シュワルツネッカー」：boost すると「シュワルツェッカー」までしか寄らず、語全体にならないのでガードが戻す。
  - 「マチュピュチ」「ポフツカー」など。
- post は、語彙なしの結果にだけ効く（97 → 99）。boost のあとに足しても変わらなかった。
  - post が直せるのは、ASR が語を知らずに同じ読みの別の語に分けて書いた場合だけ（例：「新トラ」→「シントラ」）。
  - 音が少しずれた誤り（「シェーゲン」「サンピエトル」）は、読みが違うので直せない。
- **偏りの注意**：語彙は評価セットの正解から選んだので、実際より効いて見える。
  実際の使い方（会議の前に固有名詞を登録する）に近いとは言えるが、未知の文での誤挿入の率はこの数字より高くなりうる。

## 結果2：ストリーミング（`stream_ja_terms.wav`、実時間、`runs/step4/rt-*`）

- 音声は FLEURS test のうち、語彙の語を含む 20 発話（146 秒）。
- 作り方：`make_stream_wav.py --glossary glossary/fleurs_test_eval.yaml`。

| 方式 | 語の再現 | 誤挿入 | CER | 確定の読み | 話し終わり→確定 |
|---|---|---|---|---|---|
| none | 14/22 | 0 | 4.62 | 0.189 / 0.236 | 0.949 / 1.123 |
| post | 15/22 | 0 | 4.38 | 0.196 / 0.235 | 0.948 / 1.132 |
| **boost**（α=1） | **18/22** | 0 | **3.53** | 0.265 / 0.314 | 1.016 / 1.213 |
| boost + post | 18/22 | 0 | 3.53 | 0.256 / 0.316 | 1.016 / 1.210 |

- 時間は秒、中央値 / p95。
- boost で確定の読みは 1.4 倍（+76 ms）になる。デコードを2回するため。エンコードは1回なので、2倍にはならない。
- 語彙なしとの違い（確定テキスト）：
  ```
  ロランド面倒さは m16ライフルで…                → ロランドメンドーサは m16ライフルで…
  全員がサンピエトル広場での葬儀に…              → 全員がサンピエトロ広場での葬儀に…
  しかし、シェーゲン圏はこの点では…              → しかし、シェンゲン圏はこの点では…
  新トラ行きのスコッターウーバス403が…           → シントラ行きのスコッターウーバス403が…
  ```
- 途中結果は語彙なしで読むので、変わらない（Δ 350 ms に収まったまま）。
  `glossary.pending: true` の動作はユニットテストでだけ確かめ、実時間では測っていない。
  1回の読みが 0.2 秒から約 0.28 秒になる見込みで、Δ 350 ms にはまだ収まるはず（未確認）。

## 語彙ファイル

YAML か JSON で、ASR と翻訳（ステップ6）が共有する。

```yaml
alpha: 1.0               # 省略可（既定 1.0）
terms:
  - ja: シントラ          # 字幕に出す日本語の表記
    reading: [しんとら]   # Haas が書きうる読み（かな）。省略可
    en: Sintra            # 英語の表記（翻訳の用語、英語の字幕）
  - ja: カボ・ダ・ロカ
    reading: [かぼだろか]
    en: Cabo da Roca
```

- 日本語 ASR へ：`ja` と `reading` を Haas の Vocabulary の形にして渡す。
  変換するとき、読みのカタカナ形と小文字形も足す（Haas の vocabulary.py。Apache-2.0、`src/jaen_live/glossary/vocabulary.py` に同梱）。
- 翻訳へ：その文に出てくる語の (原語, 訳語) の組だけを渡す（`Glossary.terms_in`）。
- 英語の ASR（Parakeet）への語彙はステップ5で扱う。

## 作ったもの・変えたもの

- `src/jaen_live/glossary/`
  - `glossary.py`：語彙ファイルの読み込み。alpha の既定は 1.0。
  - `reading_match.py`：読みで照合する後処理。
    - 置き換えるのは、区間が2つ以上の形態素にまたがるときか、未知語・かなだけの語・英数字を含むときだけ。
      同音の普通の語（「方向」と語彙の「咆哮」など）を置き換えないため。
  - `hook.py`：設定 `glossary.asr` / `glossary.pending` に従って、確定（と途中結果）に語彙を使う。
- `src/jaen_live/asr/nemo/transducer.py`：Haas と Parakeet に共通の部分（ステップ5のために Haas から切り出した）。boosting の登録の修正もここ。
- 設定：`--glossary FILE`、`--glossary-asr {none,boost,post,boost+post}`、`--glossary-pending`。
- `glossary/fleurs_test_eval.yaml`：評価用の語彙 40 語（誤った 23 語と、正しく書けた 17 語）。
- `tools/`
  - `glossary_eval.py`：650 件を各方式で読む。`--alpha 1,2` で強さを比べる。
  - `make_stream_wav.py --glossary`：語彙の語を含む発話だけでテスト音声を作る。
  - `stream_terms.py`：確定テキストの語の再現を数える。
- テスト：`tests/test_glossary.py`（5件）。
  - 後処理、語彙の変換、YAML の読み込み。
  - 確定にだけ語彙を使うこと（偽の ASR を使ったパイプライン）。

## 再現

```bash
cd ~/Repos/jaen-live
uv run --no-sync --extra nemo --extra eval python tools/glossary_eval.py \
  --bench "data/asr-ja-bench-v1.1" \
  --glossary glossary/fleurs_test_eval.yaml --alpha 1,2 --device mps --out runs/step4/fleurs-eval-glossary
runs/step4/run_stream.sh          # 実時間4通り（約11分）
uv run --no-sync --extra eval python tools/stream_terms.py \
  "data/stream/stream_ja_terms.json" glossary/fleurs_test_eval.yaml \
  runs/step4/rt-*.settled.jsonl
```
