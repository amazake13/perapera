# ステップ9 報告：Windows（CPU）対応 — Mac 側の準備まで

**Windows の実機ではまだ確かめていない。** 2026-12-07 に非公開のリポジトリ（github.com/amazake13/jaen-live）を作り、
GitHub Actions の windows-latest で、文字起こしまで（翻訳なし）が動くことを確かめた（下）。

## 完了条件に対する状態
| 完了条件 | 状態 |
|---|---|
| Windows で `uv run jaen-live --input test.wav` が VAD → 言語判定 → 文字起こし → 翻訳 → 表示まで動く | **一部確認**：CI の windows-latest で VAD → 文字起こし → 表示まで（英語のみ、言語判定なし、翻訳なし）。翻訳（llama-server の Windows 版）と ECAPA は未確認 |
| 比較表に Windows（CPU）の列が加わり、精度が Mac の onnx 実装と一致する | 未実施。測る道具（`tools/bench_backend.py`、`tools/compare.py`）は用意した |
| GitHub Actions の windows-latest ジョブ | **通った**（run 47747092445、約 2 分）。単体テスト 28 件が通り 4 件は飛ばした（nemo など Windows に入れない extra のもの）。短い WAV の WER は 15.91 で、Mac と同じ値。uv.lock の `--locked` でそのまま入った（jacer と unidic-lite もビルドできた）。2回目（run 47751569995）は単体テスト 30 件（サイドカーのテストも）、サイドカーの確定テキストがターミナル版と同じ。ただし WER は 18.18 で、3文目の "favor" が "favorite" になった。コードとモデルは同じなので、ランナーの CPU の違いで onnxruntime の数値が少し変わったためと考えている（未確認）。3回目（run 47751838725、CPU は AMD EPYC 7763、onnxruntime 1.32.0）は 15.91 に戻った。同じ回のターミナル版とサイドカーは常に一致するので、ずれるのは回（ランナー）の間だけ |

## 進めるのに必要なこと（ユーザーの判断）
1. Windows の実機を使えるか。使えるなら README の「Windows」の手順で動かし、`tools/bench_backend.py` と `tools/compare.py` を回す。
2. ~~GitHub にリポジトリを作って push してよいか~~ → 非公開で作った（2026-12-07）。

## やったこと
### Windows で落ちるところを直した（Mac では動作が変わらないことを確認）
- テキストの読み書きに `encoding="utf-8"` を付けた（src と tools の `read_text` / `write_text` すべて）。
  日本語版 Windows の既定は cp932 なので、日本語を含む JSON / JSONL の読み書きで落ちるか化ける。
- 標準出力・標準エラーがファイルやパイプのとき（比較ツールから呼ぶときなど）は UTF-8 に切り替える（`cli.py`）。
  Windows の既定はロケールの符号化で、英語版の CI では cp1252 になり日本語を出せない。端末（Windows Terminal）に出すときは Python が UTF-16 で書くので、そのまま。
- メモリの計測：Windows / Linux では psutil を使う。依存に `psutil>=7.2; sys_platform != 'darwin'` を足した（uv.lock 更新、`uv lock --check` OK）。
  これまでは psutil がなく、Windows ではピークメモリが記録されなかった。
- マイク：Windows では WASAPI のデバイスを選ぶ（`audio/sources.py` の `resolve_input_device`）。
  - PortAudio の既定の入力は MME。名前で選ぶと、同じデバイスが MME / DirectSound / WASAPI に並んで曖昧になる。
  - `--mic` だけなら WASAPI の既定の入力、名前なら WASAPI の中から探す。番号ならそのまま使う。
  - WASAPI の共有モードで 16 kHz・モノラルで開くため、`sd.WasapiSettings(auto_convert=True)` を付ける（sounddevice 0.5.6 のソースで引数を確認）。
  - `--list-devices` の最後に「`--mic` だけのとき」に使うデバイスを出す。
- POSIX 専用の API（fork、シグナル、resource、termios など）は src にはない（grep で確認）。
  - llama-server は `subprocess.Popen` で起動し、`terminate()` → `kill()` で止める。Windows では TerminateProcess になる。
  - `tools/haas_eval.py` と `tools/bench_reread.py` は resource を使うが、nemo 実装（Mac / Linux）専用の道具。
- モデルの置き場所を環境変数 `JAEN_LIVE_MODELS` で変えられるようにした（`config.py`。`\` は `/` に直す）。
- 依存：`uv export --extra onnx --extra eval` は 61 パッケージで、torch / NeMo / triton / mlx は入らない。
  - uv.lock 上で Windows 用の wheel がないのは jacer（git から入れる純 Python）と unidic-lite（sdist、純 Python）だけ。CI の windows-latest で、どちらもそのまま入った。
  - mlx 系のパッケージは使っていない（Mac も MLX なしで決めたため。step0_report.md）。

### Windows 用の設定とモデル
- `configs/win-onnx.yaml`：runtime onnx、CPU、ECAPA、エンコーダ INT8、llama-server は gpu_layers 0、翻訳の文脈は直前1文から（仕様どおり）。
  - `pending.source` は reread のまま置いた。Windows で測ってから決める（下の「決め方」）。
- `tools/pack_models.py`：onnx で使うモデルだけを同じ並びで写す。INT8 のエンコーダだけで計 3.38 GB（Hy-MT2 の GGUF 1.13 GB を含む）。`--fp32` で fp32 のエンコーダも写す。

### 測る道具
- `tools/bench_backend.py`：ステップ2と同じ「長さ L の音声を1回読む時間」の表を、どの runtime でも作る（resource を使わない）。
  設定ファイルと同じオプションでバックエンドを作るので、Windows でも `--config configs/win-onnx.yaml` で同じ条件になる。
- `tools/compare.py`：比較表。Windows では `configs/compare_mac.yaml` の onnx の行だけを写した設定を作って `--merge` で Mac の表と合わせる（未作成）。

### CI（`.github/workflows/windows.yml`）
- windows-latest で、`uv sync --locked --extra onnx --extra eval` → pytest（torch を使うテストは飛ぶ）→ モデルを落とす（キャッシュする）→ 短い WAV のシミュレーション。
- 短い WAV：`tests/assets/en_short.wav`（FLEURS en_us dev の2発話、26 秒、CC-BY-4.0）。リポジトリに入れる小さなもの（計 1.2 MB）は `tests/assets/` に置き、出どころを `tests/assets/NOTICE.md` に書いた。
- モデル：
  - istupakov/parakeet-tdt-0.6b-v2-onnx（rev 0bbb45a、外付けにある版と同じ rev を確認）の INT8 エンコーダと decoder_joint。
  - Silero VAD は silero-vad 6.3 の wheel から silero_vad.onnx を取り出す。
  - features.npz・tokenizer.model・decoding.json は `tests/assets/parakeet-onnx/` から足す。
- 判定：確定テキストの WER が 25 以下（`tools/check_short_wav.py`）。
  - Mac で、CI と同じファイルだけのモデルフォルダを作り、`JAEN_LIVE_MODELS` で指して同じコマンドを流した。WER 15.91（Javanese を Japanese と聞く誤りが3回。モデルの誤り）。
  - INT8 の丸めは x86 と ARM で違いうるので、上限に余裕を持たせた。パイプラインが壊れれば WER はほぼ 100 になる。

## 決め方（Windows で測ったら）
- 仕様：「最大長のバッファを1回読む時間 < Δ」を満たす組み合わせがなければ、`pending.source` の既定を nemotron_native にする。
- 最大長は 10 秒（segmenter.max_phrase_seconds）、Δ は 350 ms。
- Mac M1 の CPU では、onnx fp32 の Haas で途中の読み 中央値 0.63 秒（step8 の通しの確認）で、もう間に合っていない。
