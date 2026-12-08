# perapera

日本語と英語で話す2人が、1つの画面を見ながら会話するための同時翻訳アプリ（試作）。
中のコマンドとパッケージの名前は `jaen-live`（仮の名前の名残）。

流れ：マイクまたは WAV → 発話区間検出 → 言語判定 → 文字起こし → 確定した文だけ翻訳 → 字幕。

- 調査と計画: `docs/step0_report.md`
- モデルとデータは、リポジトリ直下の `models/` と `data/` に置く（git には入れない）。外付けのドライブに置くなら、そこへのリンクにする：
  `ln -s <外付けのモデルのフォルダ> models`。モデルの置き場所は環境変数 `JAEN_LIVE_MODELS` でも変えられる。
- 各ステップの結果: `docs/step1_report.md` 〜（仕様は `docs/spec.md`）

## 使い方

Mac も Windows も ONNX（onnxruntime、CPU）で動かす。PyTorch / NeMo は要らない（ステップ10で決めた）。

```bash
uv sync --extra onnx --extra server
uv run jaen-live --input test.wav                                  # 日本語だけ（Haas、fp32）
uv run jaen-live --input test.wav --lid ecapa                      # 日英（Haas / Parakeet、ECAPA で判定）
uv run jaen-live --mic --lid ecapa --translate                     # 翻訳も（llama-server を自分で起動する）
uv run jaen-live --mic --lid ecapa --translate --mt-engine onnx   # 翻訳を CAT-Translate の ONNX で（llama-server なし）
uv run jaen-live --quantization int8 --input test.wav              # エンコーダ INT8（Windows の既定。速いが CER +0.5）
uv run jaen-live --asr-ja nemotron --nemotron-mode native --pending nemotron_native --input test.wav
```

- 翻訳には llama.cpp の `llama-server` が要る（Mac は `brew install llama.cpp`）。起動済みのサーバーを使うときは `--mt-url http://127.0.0.1:8091`。
- `--mt-engine onnx` は CAT-Translate（cyberagent、MIT）の INT4 をサイドカーの中で動かす。モデルは `models/cat-translate/` に置き、
  `--set mt.onnx.model=CAT-Translate-3.3b-onnx-int4` で選ぶ（0.8b（既定）/ 1.4b / 3.3b。比べた結果は `docs/step11_report.md`）。
- 語彙：`--glossary glossary/xxx.yaml`（形式は `docs/step4_report.md`）。既定の使い方は boost（NeMo の phrase boosting と同じ計算を numpy で写したもの。`src/jaen_live/asr/boosting.py`）。
- 設定の一覧と既定値：`configs/default.yaml`。`--config FILE` か `--set KEY=VALUE` で上書きする。
- 計測ログ：`--metrics out.jsonl`（終わりに中央値と p95 を出す）。
- 組み合わせの比較表：`uv run --extra eval python tools/compare.py --config configs/compare_mac.yaml --out runs/step7`（`docs/step7_report.md`）。
- ONNX のモデルの作り方は `tools/export_onnx.py` と `tools/export_ecapa_onnx.py`（`docs/step8_report.md`）。

## NeMo 実装（`--runtime nemo`、比較用の基準実装）

PyTorch / NeMo で読む元の実装。精度の比較元として残している（Mac は MPS、Linux は CUDA）。

```bash
uv sync --extra nemo --extra lid
uv run --extra nemo --extra lid jaen-live --runtime nemo --input test.wav --lid ecapa
```

## Windows（CPU、ステップ9）

NeMo・PyTorch は入れない。onnxruntime と onnxruntime-genai（どちらも CPU）と numpy だけで動かす。
翻訳の既定は CAT-Translate 0.8b の ONNX（`configs/win-onnx.yaml` の `mt.engine: onnx`。ステップ11）なので、llama-server は要らない。

### アプリを入れる（インストーラー。GitHub・Hugging Face のログインは要らない）

1. https://github.com/amazake13/perapera/releases/latest から `perapera-Setup-<版>.exe` を落として実行する。
   管理者の権限は要らない（ユーザーごとに `%LOCALAPPDATA%\Programs\jaen-live-app` に入る）。Python・uv・Node.js も要らない。
2. 署名していないので、初回に「Windows によって PC が保護されました」と出る。「詳細情報」→「実行」で進める。
3. 初めて起動すると「モデル」の画面が開くので、「必須のモデルをまとめてダウンロード」を押す（Windows の既定で 2.5 GB：Silero VAD、Haas INT8、
   Parakeet INT8、ECAPA、CAT-Translate 0.8b）。落とし終わると自動で読み込む。あとから「…」→「モデル」でも開ける。
   どれも公開の URL から落とし、sha256 を確かめる。置き場所は既定でアプリのデータフォルダ（「変える」で選べる）。

文字が出ないとき：止めると、確定が1つもなければ上の帯に理由（音がほとんど届いていない・声として拾えなかった・OS のマイクの許可）が出る。
「…」→「ログ」の「区切り：入力 ○ 秒、音量 最大 ○ dBFS…、声の区間 ○、確定 ○」と「マイクの許可（OS）」で、音が届いていたかがわかる。
Windows では、設定 → プライバシーとセキュリティ → マイク で「デスクトップ アプリがマイクにアクセスできるようにする」がオフだと録れない。

インストーラーは GitHub Actions の `package-win.yml`（手動）で作る（サイドカーを PyInstaller で固め、electron-builder の NSIS でまとめる。`docs/step12_report.md`）。

### ソースから動かす（開発用）

1. コードを落とす：https://github.com/amazake13/perapera の「Code → Download ZIP」で落として展開する（`git clone` でもよい）。
2. 道具を入れる（PowerShell）：
   ```powershell
   winget install astral-sh.uv
   winget install OpenJS.NodeJS.LTS
   ```
   入れたあとは PowerShell を開き直す（PATH が通る）。
3. 展開したフォルダで：
   ```powershell
   uv sync --extra onnx --extra server   # Python と依存を入れる（初回だけ。数十秒）
   cd app
   npm ci
   npm run dev
   ```
4. モデルはインストーラーのときと同じく、アプリの「モデル」の画面から落とす。

翻訳を Hy-MT2（llama-server）にするときは、`winget install llama.cpp` で llama-server を入れ、モデルの画面で Hy-MT2 を落とし、
設定の「翻訳の動かし方」を llama-server にする。llama-server が見つからないときは、「設定 → 詳しい設定 → サイドカーの引数」に
`--config configs/win-onnx.yaml --set mt.server.binary=C:\...\llama-server.exe` と書く。

### ターミナル版

1. Mac 側でモデルを写す（INT8 のエンコーダだけで 4.5 GB。Hy-MT2 と CAT 0.8b を含む。`--fp32` で fp32 も、`--no-mt` で翻訳なし）：
   `uv run python tools/pack_models.py --dest <USB などのフォルダ>`
2. Windows 側：
   ```powershell
   winget install astral-sh.uv           # または https://docs.astral.sh/uv/
   uv sync --extra onnx                  # --extra eval で評価用ツールも
   $env:JAEN_LIVE_MODELS = "D:\jaen-live-models"   # 1. で写したフォルダ
   uv run jaen-live --config configs/win-onnx.yaml --input test.wav
   uv run jaen-live --config configs/win-onnx.yaml --list-devices   # マイクは WASAPI の既定を使う
   ```
   翻訳（`--translate`）は CAT-Translate 0.8b（1. で写る）をサイドカーの中で動かす。Hy-MT2 にするときは `--set mt.engine=llama-server` と、
   llama.cpp の CPU ビルド（`llama-server.exe`）が PATH に要る（`--set mt.server.binary=C:\...\llama-server.exe` でも可）。
3. 読み直しの時間を測る（ステップ2と同じ表）：
   `uv run --extra eval python tools/bench_backend.py --config configs/win-onnx.yaml --model haas --bench <fleurs.jsonl> --out runs/step9/bench-haas-int8.json`

GitHub Actions の windows-latest ジョブ（`.github/workflows/windows.yml`）は、ユニットテストと短い WAV（`tests/assets/en_short.wav`、Parakeet INT8）のシミュレーションを回す。

## Electron アプリ（ステップ10、`app/`）

コア（VAD・言語判定・ASR・翻訳）は Python のサイドカー（`jaen-live-server`、localhost の WebSocket）で動かし、
Electron のメインプロセスがサイドカーと llama-server を起動・監視・終了する。

```bash
uv sync --extra onnx --extra server
cd app && npm install
npm run dev                       # 起動。入力元（マイク / システム音声 / WAV）を選んで「開始」
npm run e2e -- ../test.wav out.jsonl [サイドカーの引数...]   # WAV を流して確定テキストを書き出す（ターミナル版と比べる用）
JAEN_LIVE_E2E_SOURCE=system npm run e2e -- ../test.wav out.jsonl   # システム音声の経路（getDisplayMedia）を疑似的に通す
npm test                          # 単体テスト（字幕の状態、会話の段組み、WAV の読み、モデルのダウンロード、e2e 用の WAV）
npm run shot -- events.jsonl out.png [--upto N] [--theme light|dark] [--size WxH] [--overlay] [--open settings|models|glossary|menu|status|recording] [--settings JSON]
                                  # 記録したイベント（tools/ws_client.py --events-out）を流して画面を PNG に撮る（モデルは読まない）
```

- 画面：左が日本語、右が English の2列（⇄ で入れ替え）。話した言葉は話した人の列に、訳は相手の列に同じ高さで並ぶ。
  各列では相手の言葉（訳）を濃く、自分の言葉を薄く出すので、日本語話者は左だけ、英語話者は右だけを読めばよい。
  文字の大きさは上の A / A で変えられる（18〜44 px、保存される）。
- フォント：IBM Plex Sans JP（SIL OFL 1.1）。`@fontsource/ibm-plex-sans-jp`（npm、版を固定）から 400 と 600 の woff2 だけを
  `npm run build` が `dist/fonts/` に写す（3.3 MB）。ライセンス文は `dist/fonts/OFL.txt`。
- 聞き取りは ONNX だけ（ステップ10で決めた）。アプリの設定にランタイム・デバイスの項目はない。

- サイドカーの引数の既定：Mac は `--lid ecapa`（ONNX、fp32）、Windows は `--config configs/win-onnx.yaml`（ONNX、INT8）。
- モデル：「モデル」の画面で落とす（URL・大きさ・sha256・ライセンスは `assets/models/manifest.json`）。
  Haas と ECAPA の ONNX は、こちらで書き出して HF に公開したもの（Apache-2.0）：
  [amazake13/Haas-ja-v1.0-onnx](https://huggingface.co/amazake13/Haas-ja-v1.0-onnx)、
  [amazake13/lang-id-voxlingua107-ecapa-onnx](https://huggingface.co/amazake13/lang-id-voxlingua107-ecapa-onnx)。
  どちらもこのアプリなしで使える（Haas は onnx-asr で読める。使い方は各モデルカード）。
  ほかのモデルと同じく、ボタンで落とせる（ログインは要らない）。
- 話している途中の文字：既定では、続けて2回読んで同じだった部分だけを出す（ちらつきを抑える）。設定の「話している途中の文字」で、全部出す／確定してから出すに変えられる。
- macOS のシステム音声：macOS 14.2 以降。「システム設定 > プライバシーとセキュリティ > 画面とシステムオーディオの録音」で、
  起動したアプリ（開発中はターミナル）に許可が要る。許可がないと音声が届かない（アプリはエラーとして出す）。
- サイドカーだけを試す：`uv run --extra server python tools/ws_client.py --input test.wav --settled-out out.jsonl -- --lid ecapa`

## ライセンス

- このリポジトリのコード：Apache-2.0（`LICENSE`）。
- ほかから移したファイルは元のライセンスのまま。ファイルの先頭に出どころを書いてある：
  NeMo・Haas-ASR から（Apache-2.0、`third_party/`）、flash-linear-attention から（MIT、`shims/fla-torch/LICENSE`）。
- モデルは入っていない。`assets/models/` の小さなファイルの出どころとライセンスは `assets/models/NOTICE.md`。
  アプリが落とすモデルのライセンスは `assets/models/manifest.json` とアプリの「モデル」の画面に出る。
- テスト用の音声（`tests/assets/`）：Google FLEURS（CC-BY-4.0、`tests/assets/NOTICE.md`）。
- アプリのフォント：IBM Plex Sans JP（SIL OFL 1.1）。ビルドのときに npm から写す。
