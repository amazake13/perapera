# ステップ10 報告：Electron アプリ化（Mac で確かめたところまで）

## 完了条件に対する状態
| 完了条件 | 状態 |
|---|---|
| Mac で `npm run dev` のアプリから、マイク入力で字幕と訳が出る | **ユーザーの Mac で動いた**（内蔵マイク。下の「ユーザーに決めてほしいこと」の2）。新しい画面ではまだ試していない。こちらの環境では `getUserMedia` が返ってこなかった（下の「疑似的な確認」） |
| Mac でシステム音声入力で字幕と訳が出る | **疑似的に確認**：getDisplayMedia から先（リサンプル・AudioWorklet・WebSocket・字幕）は動いた。OS の loopback（CoreAudio Tap）と許可は未確認 |
| Windows で同じ | 未確認（実機がない）。CI の windows-latest で、ターミナル版とサイドカーまでは確かめる（docs/step9_report.md） |
| 同じテスト WAV を流したとき、ターミナル版と同じ確定テキストになる | **Mac で確認した**（下の表） |

## 確定テキストの一致（Mac M1）
| 経路 | WAV | 設定 | 一致 |
|---|---|---|---|
| アプリ（`npm run e2e`：レンダラーの WAV 入力 → WebSocket → サイドカー） | stream_jaen.wav（日英 180 秒） | Mac の既定（nemo、MPS、ECAPA、翻訳あり） | 26/26 フレーズがステップ6のターミナル版と同じ |
| アプリ（新しい画面、ONNX だけにしたあと） | stream_jaen.wav | 既定（onnx fp32、ECAPA、翻訳あり） | 26/26 がサイドカー単体の onnx fp32 と同じ。訳文 26 件 |
| アプリ（同上） | tests/assets/en_short.wav（26 秒） | onnx、INT8、英語のみ、翻訳あり | 3/3 がターミナル版と同じ。訳文も出た |
| サイドカー単体（`tools/ws_client.py`） | stream_jaen.wav | onnx fp32、ECAPA、翻訳あり | 26/26 がステップ8のターミナル版と同じ。訳文 26 件 |
| サイドカー単体 | en_short.wav | onnx INT8、英語のみ | 3/3 |
| PyInstaller で固めたサイドカー（`ws_client.py --server-cmd`） | en_short.wav | onnx INT8、英語のみ、翻訳あり | 3/3。訳文も出た |

- どの実行でも、アプリを閉じたあとにサイドカー・llama-server・Electron のプロセスは1つも残らなかった（`ps` で確認）。
- 一致する理由：区切りも確定の読み直しもサンプル数で決まり、時刻には依存しない（reread のとき）。WAV は 16 kHz・mono・16 bit ならリサンプルせずにそのまま Int16 で送り、サイドカーは soundfile と同じく /32768 で float にする（テストあり）。

## 作ったもの
### サイドカー（`src/jaen_live/server/ws.py`、`jaen-live-server`）
- コア（`core/app.py` の build）をそのまま使う。音声とコマンドは1本のスレッド（Engine）で順に処理する。イベントは asyncio のループへ渡して送る。
- 空いているポートで待ち受け、標準出力の1行目に `{"type": "listening", "port": N}` を出す。標準入力が閉じたら終わる（シグナルは使わない。Windows でも同じ）。
- プロトコル（仕様どおり。イベントの形は `core/events.py`）：
  - クライアント → サーバー：バイナリの Int16（16 kHz mono、20 ms）、`config`（`set` に `asr.ja` などのキー。モデルを読み直す）、`glossary`（用語集を差し替える。読み直しなし）、`flush`（入力の区切り。訳し終えたら `status: flushed`）、`get_config`。
  - サーバー → クライアント：pending / settled / translation / metrics / status / config。
- クライアントは1つ（新しい接続が来たら古いほうを閉じる）。読み込み中に来た音声は捨てる（溜めると遅れが残るため）。
- `--print-llama-command`：llama-server の起動コマンドを出す（ターミナル版の `LlamaServer` と同じ引数）。メインプロセスはこれで llama-server を自分で起動する。
- `--print-paths`：モデルのフォルダ。
- 足したもの：`Translator.flush()`（スレッドを止めずに保留中の断片を訳し切る）、`Glossary.from_dict`、`make_glossary` に用語集を直接渡せるようにした。
- 依存：`server` extra に websockets 17.4（BSD-3-Clause）。
- テスト：`tests/test_server.py`（偽のコアで、音声・flush・用語集・設定変更・Int16 の換算）。

### Electron（`app/`、Electron 45.6.1、TypeScript、esbuild。koikoi と同じ作り）
- メインプロセス：
  - `supervisor.ts`：子プロセスの起動・監視・終了。落ちたら 1, 2, 4… 秒（最大 30 秒）あけて起動し直す。止めるときはサイドカーは標準入力を閉じて10秒待ち、だめならツリーごと止める（Windows は `taskkill /T /F`、Mac / Linux は別のプロセスグループにしてグループごと）。
  - `services.ts`：開発中はリポジトリの `.venv` の `jaen-live-server` を使う（なければ `uv run`）。翻訳ありなら、空いているポートで llama-server を起動して /health を待ってから、サイドカーに `--translate --mt-url` を渡す。
  - `main.ts`：`setDisplayMediaRequestHandler` で画面全体＋ `audio: 'loopback'` を許可する。権限は media と display-capture だけ許す。Mac はマイクを使う前に `systemPreferences.askForMediaAccess('microphone')`。
  - `models.ts`：モデルの用意（下）。
- レンダラー：
  - 入力：マイク（getUserMedia。エコー除去・ノイズ抑制・自動ゲインは切る）、システム音声（getDisplayMedia。映像は使わない）、WAV（実時間で流す）。
  - 16 kHz への変換：AudioContext を sampleRate 16000 で作り、デバイスのレートからの変換は Chromium のリサンプラーに任せる。AudioWorklet（`worklet.ts`）はモノラルにまとめて 20 ms の Int16 にする。
  - 字幕：原文と訳文の2段。途中は灰色（直近2回で共通の先頭は少し濃く）、確定は白、訳文は青。言語のバッジ（JA / EN）。
  - 常に最前面の字幕ウィンドウ：枠なし・透明・`alwaysOnTop('screen-saver')`、全ワークスペース。背景の濃さと文字の大きさは設定で変える。直近2行をメインウィンドウから IPC で受け取る。
  - 設定画面（YAML と同じキー。変えた項目だけ `config` で送ってモデルを読み直す）、用語集の編集、遅延メーター（話し終わり→確定、話し終わり→訳文。直近10件の中央値）、ログ。
- テスト：`npm test`（vitest 8件：字幕の状態、WAV の読み、ダウンロードの再開・sha256 の不一致・フォルダからの取り込み）、`npm run e2e`（上の表）。

### 権限
- 開発中（`npm run dev`）の Electron.app の Info.plist には、`NSMicrophoneUsageDescription` と `NSAudioCaptureUsageDescription` が最初から入っている（確認した）。
- 配布用（electron-builder の設定を `app/package.json` の `build` に書いた。**electron-builder は入れておらず、試していない**）：
  - Info.plist に `NSMicrophoneUsageDescription` と `NSAudioCaptureUsageDescription`（日本語の説明）。
  - エンタイトルメント `com.apple.security.device.audio-input`（`app/build/entitlements.mac.plist`）。
- macOS のシステム音声（Electron の desktopCapturer の文書で確認）：
  - Electron 39 以降、macOS 14.2 以降では CoreAudio Tap が既定で、`audio: 'loopback'` だけで取れる（フラグは要らない）。
  - 許可（「画面とシステムオーディオの録音」）は、起動した側のアプリ（開発中はターミナル）に付く。
  - 許可がないと、音声トラックは終わった状態で作られ、何も届かず、エラーにもならない。アプリはトラックが最初から終わっていたらエラーとして出す。
  - なお `electron.d.ts` の `Streams.audio` の説明は「loopback は Windows だけ」のままで、文書と食い違っている。

### モデルの用意（`app/src/main/models.ts`、`assets/models/manifest.json`）
- アプリには入れず、「モデル」の画面で用意する。各モデルの用途・大きさ・ライセンス（リンク）・状態を出す。
- URL のあるもの：途中からの再開（Range）、大きさと sha256 の確認つきで落とす。URL・大きさ・sha256 は外付けにある実物（同じ rev）で取り、HEAD で全 URL が 200・大きさ一致を確かめた。

  | モデル | 大きさ | ライセンス | 入手 |
  |---|---:|---|---|
  | Silero VAD | 2.2 MB | MIT | GitHub（v6.3） |
  | Parakeet TDT 0.6B v2（INT8） | 688 MB | CC-BY-4.0 | HF istupakov（rev 0bbb45a） |
  | Hy-MT2-1.8B Q4_K_M | 1.13 GB | Apache-2.0 | HF tencent（rev 6c541cd） |
  | Nemotron 3.5 streaming（int4、任意） | 790 MB | NVIDIA Open Model License（変換版の表記） | HF onnx-community（rev 8364d9e） |
  | Haas-ja-v1.0（INT8） | 680 MB | Apache-2.0 | 非公開の HF（amazake13/jaen-live-models）：`hf download` で落としてフォルダから取り込む |
  | ECAPA VoxLingua107 | 85 MB | Apache-2.0 | 同上 |

- 小さなファイル（前処理の定数・トークナイザ・デコード設定、計 1.7 MB）はリポジトリの `assets/models/` に置き、重みを用意したあとに写す（出どころは `assets/models/NOTICE.md`）。
- モデルのフォルダ：設定 → Python の既定（あれば。Mac の開発環境では外付け）→ アプリのデータフォルダ の順。サイドカーには `JAEN_LIVE_MODELS` で渡す。
- **ダウンロードの画面は、実際にアプリで落としては試していない**（単体テストでローカルの HTTP サーバーから落とす・再開・sha256 の不一致・取り込みを確かめただけ）。

## ユーザーに決めてほしいこと
1. Haas と ECAPA の ONNX を Hugging Face に置いてよいか → **「一旦非公開で」**。非公開のリポジトリに置いた（下の「Hugging Face に置いたもの」）。
2. マイクと（OS の）システム音声の確認：Mac で `cd app && npm run dev` を起動し、許可のダイアログに答えてもらう必要がある。→ **マイクはユーザーの Mac で動いた**（2026-12-07、スクリーンショット：MacBook Air の内蔵マイクで「あの」「ランドー」「かわいい」が確定し、訳も出た。確定 0.9 秒・訳 1.1 秒）。システム音声はまだ。

## 配布用の Python 環境：uv で初回起動時に作る方式と、PyInstaller で同梱する方式（Mac で測った）
どちらも中身は同じ（本体の依存＋ `onnx` ＋ `server`。torch なし）。測った値は Mac M1 のもの。Windows では測っていない。

| | uv で初回起動時に作る | PyInstaller で同梱（`--onedir`） |
|---|---|---|
| アプリに入れるもの | uv の実行ファイル（43 MB）、`pyproject.toml`・`uv.lock`・`src/` | サイドカーのフォルダ 412 MB |
| 初回起動 | `uv sync --locked`：キャッシュが空の状態から **15 秒**（ネットワークに依存）。Python 74 MB と環境 546 MB を作る。キャッシュが 1.0 GB 残る（消してよい）。最初の import が 6.5 秒（.pyc を作るため。2回目から 0.7 秒） | すぐ動く（ネットワーク不要） |
| ビルド | 要らない | 16 秒。**OS ごとに、その OS でビルドする**（Windows 版は Windows か CI で） |
| モデルの読み込み（en_short、onnx INT8、翻訳あり） | 27.6 秒（ターミナル版） | 31.8 秒（ほぼ同じ。外付けからの読み込みと llama-server の起動が大半） |
| 確定テキスト | — | ターミナル版と同じ（3/3、訳文も出た。`runs/step10/pyi-en.*`） |
| はまったこと | unidic-lite は PyPI にソース配布しかなく、初回に手元でビルドする（Mac では問題なかった） | `jaen_live` はバックエンドを `importlib` で読むので、PyInstaller が拾えない。`--collect-submodules jaen_live` が要った（足す前は `ModuleNotFoundError: jaen_live.asr.onnx.transducer`） |
| Linux + NVIDIA | 同じ lock から、起動時に extra（GPU 版の onnxruntime など）を選べる | GPU 版は別にビルドする |
| ライセンス | uv：MIT / Apache-2.0 | PyInstaller：GPL-2.0（bootloader の例外つき。作ったものは自由なライセンスで配れる） |

- 大きさの内訳はどちらも unidic-lite（249 MB）が一番大きい。用語集の読みの照合（fugashi）だけに使っている。モデルと同じように後から落とすことにすれば、どちらの方式でも小さくできる。
- **いまの考え**：試作の間は uv 方式がよい。Windows の実機なしで用意でき、開発と同じ `uv.lock` を使い、NVIDIA 版にも同じ作りで対応できるため。インターネットのない環境に配る必要が出たら PyInstaller にする。
- uv 方式は、まだアプリに組み込んでいない。いまは開発用の流れ（リポジトリの `.venv`、なければ `uv run`）だけ。配布するには、uv を同梱し、環境をアプリのデータフォルダに作る（`UV_PROJECT_ENVIRONMENT`）処理を足す。
- 測り方：`tools/dist/measure_uv.sh OUT` → `tools/dist/measure_pyinstaller.sh OUT`（Mac / Linux 用の zsh。uv は `UV_CACHE_DIR`・`UV_PYTHON_INSTALL_DIR`・`UV_PROJECT_ENVIRONMENT` を空のフォルダにして実行する。PyInstaller は 6.22.3）。表の値は1回目。リポジトリのスクリプトでもう一度流すと、uv sync 14 秒・環境 544 MB・最初の import 7.0 秒、PyInstaller のビルド 14 秒・412 MB で、作ったサイドカーの確定テキストもターミナル版と同じだった。

## 疑似的な確認（`JAEN_LIVE_E2E_SOURCE=mic|system npm run e2e -- ...`、`app/src/main/e2e.ts`）
WAV の前に 1 秒、後ろに 2 秒の無音を足し、アプリの本物の入力の経路に流す。OS の録音（CoreAudio・WASAPI・loopback）と、その許可は通らない。

- **システム音声（system）**：隠した窓で WAV を `<audio>` で鳴らし、`setDisplayMediaRequestHandler` でその窓を映像と音声のソースとして渡す（Electron の `Streams.audio` に WebFrameMain。窓の音はスピーカーに出ない：`enableLocalEcho` の既定は false）。レンダラーは本物と同じ `getDisplayMedia` → AudioContext（16 kHz）→ AudioWorklet → WebSocket を通る。

  | WAV | 結果 |
  |---|---|
  | en_short.wav（onnx INT8、英語のみ） | 3/3 フレーズ。WER 15.91 でターミナル版と同じ。違いは文頭の "the" が "The" になった1か所だけ。フレーズの開始は 1.09 秒遅れ（足した無音 1 秒＋取り込みの遅れ） |
  | stream_jaen.wav（Mac の既定：nemo・ECAPA・翻訳あり）1回目 | 25 フレーズ（WAV 入力では 26）。17 フレーズが同じ。CER 10.74 / WER 9.13（WAV 入力では 6.68 / 5.48）。英語の1文（"U.S. President George W. Bush …"）を日本語と判定して崩れた |
  | 同じ、2回目 | 25 フレーズ。CER 6.21 / WER 6.39。同じ1文は英語と判定された（"U.S." が抜けた） |

  - 音が届くタイミングがサンプル単位では毎回同じにならないので、フレーズの区切りが少しずれ、確定テキストは WAV 入力と完全には一致しない。誤り率は WAV 入力と同じくらいだが、1回目のように言語判定が1文外れることがある。
- **マイク（mic）**：Chromium の偽のマイク（`--use-file-for-fake-audio-capture=<WAV>%noloop`。ソースは `media/audio/fake_audio_input_stream.cc` と `media/base/media_switches.cc`）で試したが、**この環境では動かなかった**。
  - `getUserMedia` が返らず、4 分後に Chromium の音声プロセスが「Audio thread hang has been detected」で止められた（3 分の締め切り＋確認の間隔。`media/audio/audio_thread_hang_monitor.cc`）。
  - `--use-fake-device-for-media-stream` でも `--disable-audio-input` でも、WAV を使わない偽のマイク（ビープ）でも同じだった。アプリを使わない最小の Electron の例でも同じ。
  - このとき、Electron から見たマイクの許可は `not-determined`、画面収録は `denied` だった（Claude Code から起動したため）。原因は macOS のマイクの許可を待っていることだと考えているが、確かめていない（tccd のログは読めず、Chromium のソースでも該当する所を見つけられなかった）。
  - したがって、マイクの経路はユーザーに `npm run dev` で試してもらう必要がある。
- 通しのテストに足したもの：入力が開けないときや終わらないときに止まる（既定 15 分、`JAEN_LIVE_E2E_TIMEOUT`）、レンダラーのコンソールを端末に出す。
- 出力：`runs/step10/system-en.*`、`system-jaen-nemo.*`、`system-jaen-nemo-2.*`、`mic-en.log`（止まったときのログ）。

## 画面の確認（`npm run e2e` の終わりに撮った PNG：`runs/step10/app-en.settled-main.png`・`-overlay.png`・`-models.png`）
- 原文（白）・訳文（青）・言語のバッジ・遅延メーター（確定 1.0 秒、訳 3.1 秒）・状態の表示が出ることを、画像で確かめた。
- 見つけて直したこと：
  - 字幕ウィンドウで、一番新しい訳文の下が切れていた。原因は `body` が `height: 100%` に padding を足した高さで、窓より 20px 高かったこと。`box-sizing: border-box` にした。いまは古い行が上で切れ、新しい行は最後まで見える。
  - サイドカーが動いているのに「サイドカー：接続待ち」と出ていた（状態 `listening` の表示名）。「動作中」にした。
  - 通しのテストで WAV を流しているのに、入力元のボタンが「マイク」のままだった（表示だけ）。
- 訳文は実行ごとに少し変わる（例：「主な調味料には、…スパイスがあります。」と「主な調味料は、…スパイスです。」）。翻訳のサンプリングが Hy-MT2 の推奨値（temperature 0.7、ステップ6）のため。完了条件は確定テキストだけなので、そのままにした。
- 「モデル」画面：6つのモデルの用途・大きさ・ライセンスのリンク・状態（外付けに揃っているので全部「用意済み」）が出ることを画像で確かめた。ダウンロード中の進み具合の表示は見ていない。
- ライセンスのリンクがアプリの中に新しい窓を開く作りになっていたので、既定のブラウザで開くようにした（`setWindowOpenHandler` → `shell.openExternal`。https だけ）。クリックしては試していない。
- 設定画面と用語集の画面は、まだ画像で見ていない。

## 確認の道具で直したこと
- サイドカーがエラーを返したとき、`tools/ws_client.py` と `npm run e2e` が待ち続けていた。いまはエラーを出して終了コード 1 で終わる（PyInstaller 版の `ModuleNotFoundError` で確かめた。どちらもプロセスは残らなかった）。
- `tools/ws_client.py --server-cmd PATH`：`python -m jaen_live.server` の代わりに、指定した実行ファイル（PyInstaller 版など）を起動する。

## Hugging Face に置いたもの（2026-12-08 に下の「公開」で置き換えた）
- 非公開のモデルリポジトリ `amazake13/jaen-live-models`。並びはモデルのフォルダと同じ（`haas/Haas-ja-v1.0-onnx/`、`ecapa/lang-id-voxlingua107-ecapa-onnx/`）。
- 置いたもの：Haas-ja-v1.0 の ONNX（INT8 のエンコーダー 652 MB＋decoder_joint 28 MB＋小さなファイル）と ECAPA の ONNX（85 MB＋小さなファイル）、モデルカード（元のモデル・変えたこと・確認した結果・sha256）と Apache-2.0 のライセンス文。fp32 のエンコーダー（`encoder-model.onnx`＋`.onnx.data`、2.48 GB）も、ユーザーの「hfに置こう」で置いた（M1 の CPU なら fp32 でも使えるため。INT8 との比べは下）。manifest には任意の項目 `haas-onnx-fp32` として足した。INT8 だけ落とすなら `hf download ... --exclude "haas/Haas-ja-v1.0-onnx/encoder-model.onnx*"`。
- 元のライセンスは HF のカードで確かめ直した：third-intelligence/Haas-ja-v1.0、speechbrain/lang-id-voxlingua107-ecapa とも apache-2.0。
- 非公開なので：
  - 落とせるのは本人（と招いた人）だけで、HF のトークンが要る。いまのアプリの「ダウンロード」はトークンを送らないので落とせない。
  - Windows では `hf auth login` → `hf download` で落とし、アプリの「フォルダから取り込む」で入れる（いまのままで使える）。
  - アプリでそのまま落とすなら、設定にトークンの欄を足し、HF の URL にだけ `Authorization` を付ける（未実装）。
- 公開にした場合は、manifest に URL を書けば、ほかのモデルと同じく「ダウンロード」だけで揃う（sha256 は manifest に書いてある）。

## 話している途中の文字のちらつき（ユーザーの指摘：「文字起こし結果がコロコロ変わりすぎてすごくみずらかった」）
- 原因：途中結果は 0.35 秒ごとにフレーズ全体を読み直したもので、前の部分まで書き換わる（読点が入る、「1日」→「一日」、"the" ↔ "The"、読んだ音声の終わりに付く句点が続きで消える、など）。アプリはそれをそのまま全部出していた（字幕ウィンドウは全部同じ色）。
- 直したこと（`app/src/renderer/subtitles.ts`。サイドカーは変えていない）：
  - 既定を **stable** にした。続けて2回の途中結果に共通する先頭だけを出す（LocalAgreement。Macháček ら 2023）。
  - 出した文字は続きを足すだけにする。大文字小文字・空白・句読点だけの違いでは書き換えない。中身が食い違ったときは、それより長い共通部分が出たときだけ置き換える。
  - 英語の単語の途中では切らない。読んだ音声の終わりの句読点は出さない。言語の判定でモデルが替わったら出し直す。
  - まだ出していない続きがある間は「…」を付ける（メインと字幕ウィンドウの両方）。
  - 設定の「話している途中の文字」で、stable（落ち着いた部分だけ）／all（いままでの動き）／none（確定してから出す）を選べる。
- 測り方：サイドカーのイベントの記録を、アプリと同じ `Subtitles` に流して数える（`cd app && npm run flicker -- <events.jsonl>...`、`app/scripts/flicker.ts`）。
  - 「書き換え」は、もう出ていた文字の中身（句読点・空白・大文字小文字を除く）が変わった・消えた回数で、確定で置き換わったときを含む。
  - 「出始めるまで」は、フレーズの最初の途中結果から、文字が出始めるまでの音声の秒数。

  | 記録（stream_jaen.wav、180 秒、26 フレーズ） | 出し方 | 変化 | 書き換え | 消えた文字 | 句読点などだけの変更 | 確定前に出ていた文字数の割合 | 出始めるまで（中央値） |
  |---|---|---:|---:|---:|---:|---:|---:|
  | Mac の既定（nemo・ECAPA）`runs/step10/stab-nemo.events.jsonl` | all（前の動き） | 339 | 173 | 1332 | 59 | 99% | 0.00 秒 |
  | 同上 | **stable** | 235 | **11** | **142** | 12 | 84% | 0.70 秒 |
  | 同上 | none | 26 | 0 | 0 | 0 | 0% | — |
  | onnx INT8・ECAPA `runs/step10/ws-jaen.events.jsonl` | all | 168 | 71 | 439 | 37 | 78% | 0.00 秒 |
  | 同上 | **stable** | 118 | **3** | **22** | 7 | 52% | 0.74 秒 |

  - 英語だけの en_short.wav（onnx INT8）でも、書き換えは 20 回 → 1 回、消えた文字は 319 → 21。
  - 代わりに、文字が出始めるのが 0.7 秒ほど遅れ、確定の前に見えている部分が減る。
- stable で残った書き換え（nemo の 11 回）：
  - 確定のときの置き換えが5回。「2時間」→「二時間」のような確定の読み直しでの違いや、最大長で切ったときに続きが次のフレーズに移った分。
  - 途中が6回。「科学者たちは」と「科学者達は」が読み直しのたびに入れ替わった（3回）、"is the" → "is in river" など。
- 最初の版では、出した文字が句読点や空白で終わっているときに続きの頭の句読点を重ね、「、、」や二重の空白になっていた。nemo の記録で見つけて直し、単体テストに入れた。
- 実際の画面（マイク・システム音声）での見え方は、まだ見ていない。

## 設定の組み合わせのエラー（ユーザーのスクリーンショットで見つけた）
- ユーザーが設定で runtime onnx・英語の ASR nemotron・途中結果 nemotron_native にしたところ、`ValueError: pending.source nemotron_native needs Nemotron with mode: native ...` が出た。
- nemotron_native は、ストリームを流すモデルが native の Nemotron のときだけ動く（言語判定 ecapa なら日本語・英語の両方。確定も Nemotron の finalize）。日本語が Haas・モードが reread のままだった。
- 困った動き：
  - 確かめるのが音声のフレームごと（`Pipeline._native_backend`）だったので、設定を変えたあと、フレームのたびにエラーになった。途中結果が出ず、確定は出ていた。
  - 合わない設定がアプリの設定（overrides）に保存され、次の起動でも渡される。
- 直したこと：
  - `core/app.py` の `check_config`：モデルを読む前に組み合わせを確かめる（`build` の最初とサイドカーの設定変更で呼ぶ）。
  - サイドカーの設定変更（`server/ws.py` の `_reconfigure`）：
    - 合わなければ、いまのモデルのまま続け、エラーと変える前の config を返す。
    - 読み込みに失敗したとき（モデルのファイルがないなど）は、前の設定に戻して読み直す。
  - アプリ：サイドカーから届いた config と食い違う保存済みの項目は、設定から外す（ログに出す）。
  - テスト：`tests/test_server.py` に2件（受け付けずに前のモデルで動き続けること、`check_config` の条件）。
- 起動のときから合わない設定が渡された場合は、エラーを出してモデルを読まない（設定画面で直せば読み込む）。
- 「途中だけ Nemotron（native）で、確定は Haas / Parakeet」という組み合わせは、いまはない（前の返事でそう読める書き方をしてしまった）。

## Haas の ONNX：fp32 と INT8（ユーザーの「fp32でも速度的には十分そうな気がする」への確認）
同じ日本語の WAV（stream_ja.wav、159 秒）、M1 の CPU。`runs/step7/mac-m1/haas-onnx-{fp32,int8}.metrics.jsonl` から。

| | fp32 | INT8 |
|---|---:|---:|
| CER | 4.13 | 4.70 |
| 途中の読みの要求 | 344 | 360 |
| うち処理する前に上書きされた（捨てた）要求 | 36（約 10%） | 1 |
| 途中の1回の読み（中央値 / 最大） | 0.28 / 0.63 秒 | 0.16 / 0.27 秒 |
| 確定の読み（中央値） | 0.405 秒 | 0.175 秒 |
| 話し終わり → 確定（中央値） | 1.29 秒 | 0.88 秒 |
| ピークメモリ | 2.66 GB | 1.28 GB |

- 捨てた要求：途中の読みは「最新の1件だけの枠」（`core/worker.py`）で、前の要求が始まる前に次が来たら古い方を上書きする。文字は失われない（毎回フレーズの頭から読む）。表示の更新が1回飛ぶだけで、確定には影響しない。
- 結論：Mac（M1）では fp32 でも使える（既定は fp32 のまま）。Windows の PC で間に合うかは未確認。

## 組み合わせの確認（ユーザーの「エラーにならない組み合わせがわからない」）
- 設定画面に「おすすめの組み合わせ」を足した（`app/src/renderer/settings-fields.ts` の `PRESETS`）。選ぶと関係する項目をまとめて変える。
  - 精度重視：言語判定 ecapa、日本語 Haas、英語 Parakeet、途中は reread（既定）。
  - 書き換わらない：言語判定 ecapa、日英とも Nemotron、モード native、途中は nemotron_native。
- 動かない組み合わせ（`comboError`。Python の `check_config` と同じ条件）を選ぶと、理由を赤字で出し、「適用」を押せなくした。単体テスト `app/test/settings-fields.test.ts`。
- 実際に流して確かめた：stream_jaen.wav の最初の 42.5 秒（日英が交互に6文）を、6通り × 実装2通りで実時間で流した（ターミナル版、翻訳なし、Mac M1。onnx は量子化なしの既定）。
  - 12 通りとも、エラーなしで最後まで動いた。
  - 出力・ログ・集計のスクリプト：`runs/step10/combos/`（`run.zsh`、`summarize.py`、`phrases.py`）。

  文ごとの言語のラベルと誤り率（日本語は文字、英語は単語。50% を超えたら「崩れた」）：

  | 実装 | 組み合わせ | 0 ja | 1 en | 2 ja | 3 en | 4 ja | 5 en | 崩れた・抜けた |
  |---|---|---|---|---|---|---|---|---:|
  | nemo | ecapa＋Haas/Parakeet（精度重視） | ja 0% | ja 100% | ja 6% | en 0% | ja 4% | en 11% | 1 |
  | nemo | ecapa＋Nemotron native（書き換わらない） | ja 0% | 抜け | ja 12% | en 9% | ja 4% | en 22% | 1 |
  | nemo | ecapa＋Nemotron reread | ja 0% | 抜け | ja 12% | en 9% | ja 4% | en 22% | 1 |
  | nemo | nemotron_tag＋Haas/Parakeet | ja 0% | en 40% | en 212% | en 0% | en 196% | en 11% | 2 |
  | nemo | nemotron_tag＋Nemotron native | ja 0% | en 30% | en 12% | en 9% | en 4% | en 22% | 0（ラベル2つ誤り） |
  | nemo | ecapa＋Haas/Nemotron（英語だけ Nemotron） | ja 0% | ja 100% | ja 6% | en 9% | ja 4% | en 22% | 1 |
  | onnx | ecapa＋Haas/Parakeet | ja 0% | ja 100% | ja 6% | en 0% | ja 4% | en 11% | 1 |
  | onnx | ecapa＋Nemotron native | ja 0% | 抜け | ja 12% | en 5% | ja 4% | en 22% | 1 |
  | onnx | ecapa＋Nemotron reread | ja 0% | 抜け | ja 12% | en 5% | ja 4% | en 22% | 1 |
  | onnx | nemotron_tag＋Haas/Parakeet | ja 0% | en 40% | ja 6% | en 0% | en 196% | en 11% | 1 |
  | onnx | nemotron_tag＋Nemotron native | ja 0% | en 50% | ja 12% | en 5% | en 4% | en 89% | 1 |
  | onnx | ecapa＋Haas/Nemotron | ja 0% | ja 100% | ja 6% | en 5% | ja 4% | en 22% | 1 |

  速さとメモリ：

  | 実装 | 組み合わせ | 捨てた途中 | 話し終わり→確定（中央値） | メモリ |
  |---|---|---:|---:|---:|
  | nemo | ecapa＋Haas/Parakeet | 0 | 0.96 秒 | 5.61 GB |
  | nemo | ecapa＋Nemotron native | 0 | 0.82 秒 | 1.92 GB |
  | nemo | ecapa＋Nemotron reread | 0 | 1.08 秒 | 3.21 GB |
  | nemo | nemotron_tag＋Haas/Parakeet | 0 | 1.42 秒 | 6.22 GB |
  | nemo | nemotron_tag＋Nemotron native | 0 | 1.16 秒 | 2.81 GB |
  | nemo | ecapa＋Haas/Nemotron | 1 | 0.98 秒 | 5.39 GB |
  | onnx | ecapa＋Haas/Parakeet（fp32） | 1 | 1.25 秒 | 5.01 GB |
  | onnx | ecapa＋Nemotron native | 0 | 0.88 秒 | 0.83 GB |
  | onnx | ecapa＋Nemotron reread | 21 | 1.91 秒 | 0.84 GB |
  | onnx | nemotron_tag＋Haas/Parakeet | 47 | 3.16 秒 | 5.27 GB |
  | onnx | nemotron_tag＋Nemotron native | 0 | 0.85 秒 | 0.66 GB |
  | onnx | ecapa＋Haas/Nemotron | 9 | 1.55 秒 | 3.29 GB |

- わかったこと（6文だけなので、傾向として）：
  - ecapa の行は、どれも英語の1文（"Then Lakkha Singh took the lead…"）を日本語と判定した。Haas で読むと崩れた日本語、Nemotron（日本語のプロンプト）で読むと空になって抜けた。ステップ5の判定ミス 1/25 と同じ文。
  - nemotron_tag＋Haas/Parakeet：タグが出なかった日本語の文が直前の英語を引き継ぎ、Parakeet で読まれて崩れた（nemo で2文、onnx で1文）。onnx では読みが遅く、途中の読みを 47 回捨て、確定まで 3.16 秒。**勧めない**。
  - nemotron_tag＋Nemotron native：Nemotron は言語を自動で読むので文字はほぼ正しいが、日本語の文に en のラベルが付いた（2文）。ラベルで訳す向きが決まるので、その文の翻訳は崩れる。onnx では英語の1文の前半が抜けた（"In Las Canidas." だけ。言語 auto の途中結果が最初の 4.5 秒ぶん空だった。nemo では起きなかった。原因は未確認）。
  - Nemotron reread を onnx で使うと、途中の読みを捨てる・確定が遅い（21 回、1.91 秒）。Nemotron は native で使う。
  - 「書き換わらない」の組み合わせは軽くて速い（onnx で 0.83 GB、確定まで 0.88 秒）。誤り率は Haas/Parakeet より高い（日本語 4〜12%、英語 5〜22%。Haas は 0〜6%、Parakeet は 0〜11%）。
  - メモリは翻訳（llama-server）を含まない。

## ONNX でも語彙のブースト（ユーザーの「ブーストは使いたいな / どうにかならん？」）
これまで `runtime: onnx` では、`glossary.asr: boost` を post（読みで照合する後処理）に読み替えていた。NeMo の phrase boosting が PyTorch でしか動かないため。
NeMo のソースを読み、同じ計算を numpy で書いた。ONNX 版の Haas でもブーストが効く（Windows でも、NeMo・PyTorch なしで動く）。

- 写したもの（NeMo 2.7.3 と Haas-ASR、どちらも Apache-2.0。`third_party/NeMo-LICENSE` を足した）：
  - 語の木：`ContextGraph`（Aho-Corasick の失敗の矢印つき）と `GPUBoostingTreeModel.from_context_graph`。状態の番号の振り方も同じ。
  - 各状態からの点数：`NGramGPULanguageModel._advance_pytorch`。続きがなければ戻りの重みを足して、失敗の先へ戻る。
  - デコードでの使い方：`tdt_label_looping.py` と同じ。blank か否かはブーストなしで決める。blank でなければ「joint の出力＋α×点数」の最大のトークンを出す。
  - Haas の部分（`word_forms`、`has_speech`、`guarded`）：2回デコードして、ガードで合わせる。
- 新しいファイル：`src/jaen_live/asr/boosting.py`。
- 変えたファイル：
  - `src/jaen_live/asr/onnx/tdt.py`（`greedy_tdt` に booster）
  - `src/jaen_live/asr/onnx/transducer.py`（2回デコード＋ガード）
  - `src/jaen_live/core/app.py`（boost → post の読み替えをやめた）
- 2回目のデコードは速い：
  - 1回目の joint の出力を残しておく。2回目は、選ぶトークンが1回目と同じ間は ONNX を呼ばずに使い回す。
  - ブーストで何も変わらない発話では、2回目はほぼただになる。
  - 650 発話で、1回目（エンコード＋デコード）617 秒に対し、2回目は α を2通り合わせて 6.1 秒。
  - NeMo 版は2回目も全部デコードするので、確定の読みが +76 ms だった（ステップ4）。

### 確かめたこと（M1、CPU、fp32 のエンコーダ）
- 語の木：
  - 評価用の語彙（`glossary/fleurs_test_eval.yaml`、44 の綴り）で、NeMo が作る木と比べた。
  - 全 468 状態で、次の状態は一致した。点数の差は最大 2e-6（float32 の丸め）。
  - トークン列（`word_forms`、88 本）も一致した。
  - `tests/test_boosting.py::test_tree_matches_nemo` に入れた（NeMo とモデルのフォルダがあるときだけ走る）。
- FLEURS ja 650 発話（ステップ4と同じ。`tools/glossary_eval.py --runtime onnx`、`runs/step10/boost/fleurs-onnx-fp32/`）：

| | NeMo（ステップ4） | ONNX |
|---|---|---|
| none：CER / 語の再現 / 誤挿入 | 3.68 / 97/132 / 0 | 3.69 / 97/132 / 0 |
| post | 3.67 / 99/132 / 0 | 3.67 / 99/132 / 0 |
| **boost α=1**（既定） | 3.56 / 115/132 / 0 | **3.57 / 115/132 / 0** |
| boost α=2 | 3.59 / 120/132 / 5 | 3.62 / 120/132 / 5 |

  - 発話ごとの結果：
    - α=1 では、NeMo と違ったのは2発話だけで、どちらもブーストなしの段階で違っていた（エンコーダの数値の差）。
    - α=2 では、さらに1発話が違った。ONNX は「チャンドラシカールサラン**クトペテルブルク**」と書いた。語彙の「サンクトペテルブルク」が、僅差のところで勝った。
- INT8 のエンコーダ（Windows の設定 `configs/win-onnx.yaml` と同じ。`runs/step10/boost/fleurs-onnx-int8/`）：

| INT8 | CER | 語の再現 | 誤挿入 |
|---|---|---|---|
| none | 4.14 | 97/132 | 0 |
| post | 4.13 | 98/132 | 0 |
| **boost α=1** | **4.01** | **113/132** | 0 |
| boost α=2 | 4.13 | 121/132 | **12** |

  - INT8 でも α=1 は誤挿入 0 で効く。α=2 は誤挿入が fp32（5）より多く 12 になったので、INT8 でも既定は α=1 のまま。

- 実時間のストリーム（`stream_ja_terms.wav`、146 秒、ステップ4と同じ。`runs/step10/boost/run_stream.sh`）：

| | 語の再現 | 誤挿入 | CER | 確定の読み（中央値） | 話し終わり→確定（中央値） |
|---|---|---|---|---|---|
| none | 16/22 | 0 | 3.65 | 0.535 秒 | 1.50 秒 |
| post | 16/22 | 0 | 3.65 | 0.538 秒 | 1.49 秒 |
| **boost** | **18/22** | 0 | **3.41** | 0.557 秒 | 1.52 秒 |
| （参考）NeMo の boost（ステップ4） | 18/22 | 0 | 3.53 | 0.265 秒 | 1.02 秒 |

  - ONNX の boost は NeMo の boost と同じ 18/22 だった。確定の読みは none より +22 ms（4%）しか増えなかった。
  - ONNX の none が 16/22 で、NeMo の none の 14/22 と違う。実時間で区切り方が変わったためと考えている（未確認）。
  - 遅さ（確定の読み 0.54 秒）はブーストのせいではなく、fp32 のエンコーダを CPU で回すため。INT8 では確かめていない。

## ONNX だけにした（ユーザーの「じゃあOnnxだけでいいね」）
- 既定のランタイムを onnx にした（`src/jaen_live/config.py`、`configs/default.yaml`）。Mac・Linux は fp32、Windows は INT8（`configs/win-onnx.yaml`）。
- NeMo（PyTorch）のコードは消していない。`--runtime nemo` で比べるための基準実装として残す（README の「NeMo 実装」）。
- アプリの設定から「ランタイム」と「デバイス」をなくした。前に保存した `runtime` / `device` の上書き（このマシンの settings.json には `runtime: "nemo"`・`device: "cpu"` があった）は、読み込むときに捨てる（`app/src/main/settings.ts` の `RETIRED_OVERRIDES`）。
- モデルの一覧（`assets/models/manifest.json`）に Parakeet の fp32（`parakeet-onnx-fp32`、2.51 GB、CC-BY-4.0、istupakov の rev 0bbb45a）を足した。大きさと sha256 は HF の x-linked-size / etag と照らした。
  fp32 の2つ（Haas・Parakeet）は Mac・Linux の既定で使うので、「任意」の印は Windows でだけ付ける（`"optional": ["win32"]`）。
- メモリ：ONNX fp32 の Haas + Parakeet + ECAPA で最大 5.01 GB（`runs/step10/combos/onnx-hp-ecapa.log`）。これに llama-server（RSS 1.4 GB）が加わる。10 GB には届かない。

## 画面の作り直し（ユーザーの「UI頑張ってみてほしい / いまはデザインがClaudeすぎるので、洗練されたモダンアプリにしてほしい / あと、日英話者が同じ画面を見て会話していることを想定し、使いやすい画面にしてみてください」）

![話している途中（ライト）](images/step10/recording-light.png)

### 考え方：2つの列で1つの会話
- 左が日本語、右が English の列（⇄ で左右を入れ替える。座る位置に合わせる）。話した言葉は話した人の言語の列に、その訳は相手の列に、同じ高さで並べる。
  日本語話者は左だけ、英語話者は右だけを読めば会話が追える。
- 各列で、相手の言葉（訳）を濃く、自分の言葉を薄く出す。読む必要のあるほうが目に入る。
- 真ん中の線の点は、話した言語の色（日本語は藍、英語は黄土）で、訳の側へ短い線を出す。話している途中の段は点が脈打つ（動きを減らす OS の設定では止める）。
- 途中の様子は、その列を読む人の言語で出す：「話しています…」/「Speaking...」、「訳しています…」/「Translating...」。
- 文字の大きさを上の A / A で変えられる（18〜44 px、既定 26 px、保存）。少し離れて見る相手のため。
- 窓の上の帯を画面に取り込んだ（macOS は hiddenInset、Windows は titleBarOverlay）。上には「開始」・聞き取る音・状態・道具だけを置き、
  用語集・モデル・設定・会話を消す・ログは「…」のメニューにまとめた。
- 状態は1語（準備しています / 準備できました / 聞いています / エラーの中身）にまとめ、押すと表（聞き取り・翻訳・モデル・メモリ・遅れの中央値）が開く。エラーは上に帯で出し、ログを開ける。
- 「開始」の中の点は、入力の音量で大きさが変わる（聞こえているかがわかる）。録音中は赤。
- 聞き取る音（マイクの機器ごと・パソコンの音・WAV）は1つの選択肢にまとめた。マイクの名前から「Default - 」や「(Built-in)」を外して短くした。
- 始める前は、2つの列の説明を日英で出す。
- 避けたもの：クリーム色とテラコッタ、大文字のバッジ、カードを並べる作り。色は灰青の地（#f6f7f9）に墨（#161b26）、言語の色は藍（#3347c4）と黄土（#b9790f）。ダークは OS の設定に従う。
- フォント：IBM Plex Sans JP（SIL OFL 1.1、商用可）。`@fontsource/ibm-plex-sans-jp` 5.3.2（npm、版を固定）から 400 と 600 の woff2 だけを `npm run build` が `dist/fonts/` に写す（3.3 MB）。ライセンス文は `dist/fonts/OFL.txt`。
- 英語の「…」：IBM Plex Sans JP の U+2026 は和文用で、点が字の真ん中の高さに出る。英語の文の続きと英語の様子では「...」にした。
- 字幕ウィンドウも同じフォントと色にした（話した言語の色の点、原文の下に訳）。入りきらない古い行の切れ目はぼかす。

| | |
|---|---|
| ![始める前](images/step10/empty.png) | ![ダーク・左右入れ替え・大きい文字・狭い窓](images/step10/dark-swapped.png) |
| ![設定](images/step10/settings.png) | ![字幕ウィンドウ](images/step10/overlay.png) |

### 確かめたこと
- `npm run shot`（`app/scripts/shot.mjs`）：記録したイベント（`runs/step10/ui/jaen42.events.jsonl`。stream_jaen.wav の先頭 42 秒を `tools/ws_client.py --lid ecapa --translate` に流したもの、6 フレーズ）をアプリに流して PNG に撮る。モデルは読まない。
  ライト／ダーク、話している途中（`--upto 50`）、始める前（`--upto 0`）、左右入れ替え＋文字 32 px＋幅 820 px、字幕ウィンドウ、設定・モデル・用語集・メニュー・状態、録音中を撮って見た（`runs/step10/ui/`）。
  見つけて直したこと：スクロールした文字が列の見出しの下に半分透けていた（見出しの地を塗り、下をぼかした）、英語の「…」の高さ、マイクの名前が長い、状態の表の「モデル」に読み込み時間まで入って長い（メモリは別の行に）。
- `npm test`：20 件通った（会話の段組みのテスト `app/test/conversation.test.ts` を3件足した）。`npx tsc --noEmit` も通った。
- `npm run e2e`（新しい画面、既定の設定＝ONNX fp32・ECAPA・翻訳あり）：stream_jaen.wav（180 秒）で 26/26 フレーズが、前のサイドカー単体の ONNX fp32（`runs/step10/ws-jaen.settled.jsonl`）と同じ。訳文 26 件（`runs/step10/ui/e2e-onnx.*`）。
  終わったあと、この e2e のサイドカー・llama-server・Electron は残らなかった（20:59 から動いていた別の `npm run dev` のプロセスはそのまま）。

### まだ確かめていないこと
- 実際の画面を2人で見て使うこと（ユーザーに見てほしい）。
- Windows の見た目（titleBarOverlay の色、右上のボタンの分の余白 150 px）。

## 公開（ユーザーの「onnxモデルを公開することに何か問題とかはありませんか？ / アプリをwin pcに持って行って動かしたいけど、hf, GitHubにログインしたくない / リポジトリも個人情報とかそういうものがないことを確認してパブリックにしたい」）

### 調べたこと
- 個人情報：追跡している全ファイルと全コミット（作者はすべて noreply のメール）の履歴を、メール・本名・ホームのパス・トークン（hf_、ghp_、sk-、秘密鍵）・IP で探した。見つからなかった。
  - 残っていたのは、外付けのドライブのパス（既定のモデル置き場）と「MacBook Air の内蔵マイク」だけ。パスはユーザーの「GitHubの外付けドライブのパスが気になるな」で消した（下）。
  - スクリーンショットと `docs/spec.md`（最初の依頼文）も見た。中身は FLEURS の文とアプリの画面だけだった。
- ONNX の中身：producer は pytorch 2.15.0、metadata と doc_string は空、パスの文字列なし。
- ライセンス：元の Haas-ja-v1.0、speechbrain ECAPA ともに Apache-2.0（HF のカードと本文）。どちらにも NOTICE ファイルはない。再配布には、ライセンス文の同梱と変更点の明記が要る → どちらもカードに書いた。
- リポジトリに入っている他所のもの：Nemotron の tokenizer.json の写しは OpenMDW-1.1。配布するなら契約書の写しが要るので、`third_party/OpenMDW-1.1.txt` を足した。
  NeMo・Haas-ASR・fla から移したコードには、ファイルの先頭に出どころとライセンスが書いてある。

### 決まったこと（ユーザー）
- コードのライセンスは Apache-2.0（`LICENSE`、pyproject.toml と app/package.json にも書いた）。
- HF は「このアプリに依存しない形で公開したい」→ モデルごとに独立したリポジトリにした（ファイルは直下、jaen-live を知らなくても使える）：
  - `amazake13/Haas-ja-v1.0-onnx`：onnx-asr の `nemo-conformer-tdt` 形式（`config.json`、`vocab.txt` を足した）。`onnx_asr.load_model("amazake13/Haas-ja-v1.0-onnx")` で読める。
  - `amazake13/lang-id-voxlingua107-ecapa-onnx`：numpy と onnxruntime だけで動く `example.py`（Fbank の計算つき）。
  - どちらも英語のカード＋日本語の要約。非公式の変換版であることを書いた。
  - 前の `amazake13/jaen-live-models` は非公開のまま残した（消すかはユーザーが決める）。

### 直したこと
- ECAPA の `labels.json` に、言語でない `starting_index`（label_encoder.txt の設定行）が混ざっていた。
  アプリは ja と en しか引かないので影響はなかったが、107 言語の一覧として使うと番号がずれる。書き出しスクリプトとファイルを直した。
  直したあと、元のリポジトリのタイ語の見本（`udhr_th.wav`）が「th」になることを確かめた。

### HF に公開したもの（2026-12-08、公開に切り替えた）
- `amazake13/Haas-ja-v1.0-onnx`：エンコーダー（fp32、INT8）、decoder_joint（fp32、INT8）、`config.json`・`vocab.txt`（onnx-asr 用）、`tokenizer.model`、LICENSE、カード。
  - decoder_joint の INT8 は、onnx-asr の `quantization="int8"` がエンコーダーと decoder_joint の両方に `.int8` を探すので足した（onnxruntime の動的量子化、7.2 MB）。アプリは今までどおり decoder_joint を fp32 で使う。
- `amazake13/lang-id-voxlingua107-ecapa-onnx`：`ecapa.onnx`、`fbank.npz`、`labels.json`（直したもの）、`example.py`、LICENSE、カード。
- ログインなしで落とせること、落としたファイルの sha256 が manifest と同じことを確かめた。

### onnx-asr で読んだ結果（FLEURS ja test 650 件、jacer v1.2 の cer_strict、Mac M1 の CPU）

| | CER | 今の実装との一致 |
|---|---|---|
| 今の実装 fp32（ステップ8） | 3.69 | – |
| 今の実装 INT8 エンコーダー＋fp32 decoder_joint（ステップ8、アプリの Windows の既定） | 4.14 | – |
| 今の実装 INT8 エンコーダー＋INT8 decoder_joint | 4.19 | – |
| onnx-asr 0.12 fp32 | 3.69 | 650 / 650（バイト列を戻したあと） |
| onnx-asr 0.12 INT8（両方） | 4.09 | 533 / 650 |

- onnx-asr は、辞書にない漢字（SentencePiece の byte fallback、例「董」「焉」「徘徊」）を `<0xE8><0x91><0xA3>` のまま出す（650 件中 29 件）。
  戻さないと CER は 5.54。カードに戻し方（正規表現1つ）を書いた。
- onnx-asr は Mac では CoreML を自動で使う。比べるときは `providers=["CPUExecutionProvider"]` にした。
- INT8 で 117 件が少し違うのは、特徴量の計算が onnx-asr と今の実装で別のコードだからだと思う（fp32 では全部一致）。確かめてはいない。
- 比べ方：`scratchpad` の `scripts/onnxasr.py`・`score2.py`（残していない）。onnx-asr は `uv run --no-project --with "onnx-asr[cpu]==0.12.0"` で別の環境に入れた（プロジェクトの依存には足していない）。

### 外付けのパスを消した（ユーザーの「GitHubの外付けドライブのパスが気になるな」）
- モデルの置き場所の既定を、リポジトリ直下の `models/` にした（`config.py` の `MODELS_DIR`。環境変数 `JAEN_LIVE_MODELS` で変えられるのは同じ）。
  データは `data/`。どちらも `.gitignore` に足した。モジュールやツールの既定のパスは `MODELS_DIR` から作るようにした。
- この Mac では、`models` → 外付けのモデルのフォルダ、`data` → 外付けのデータのフォルダ、のリンクを作った。テスト 49 件と、既定の設定での実行が通った。
- 履歴：はじめはユーザーの「履歴を書き換える」で、`git filter-repo --replace-text` で過去の全コミットのパスを置き換えて force push した。
  そのあとユーザーの「履歴は残したくないな / 1コミットに潰してしまってもいいよ」で、今の中身だけの1コミットにまとめて main に force push した。
  中身はまとめる前と同じ（ツリーのハッシュが一致）。まとめる前の履歴は、この Mac の一時フォルダにバンドルで残してある（公開しない）。

### Windows でログインなしに動かす
- README に手順を書いた：GitHub の「Download ZIP」→ `winget install astral-sh.uv` / `OpenJS.NodeJS.LTS` / `llama.cpp` → `uv sync` → `npm ci` → `npm run dev` → 「モデル」で必須のモデルをダウンロード（2.6 GB）。
  - winget の llama.cpp は Vulkan 版（llama.cpp の `.github/workflows/winget.yml` が win-vulkan の zip を登録している）。CPU の部分も入っていて、既定の設定は `gpu_layers: 0`。
- manifest の Haas と ECAPA の URL を新しい HF のリポジトリ（版を固定）にした。これで Windows でもアプリのボタンだけで全部そろう（公開に切り替えたあと）。
- Windows の CI に、アプリの型チェック・単体テストと、同じ WAV を Electron のアプリに流す通しのテストを足した。
  windows-latest で、アプリの確定テキストがターミナル版・サイドカーと一致した（WER 15.91、3文）。Windows で撮った画面の PNG は CI の成果物 `app-windows` にある。
- まだ：実機の Windows で動かすこと（winget の llama-server が PATH で見つかるか、マイク・システム音声）。

### 名前
- ユーザーの「名前変えていいよ / 翻訳アプリっぽくて少しカジュアルないい感じの名前にして」→ 候補（futari・aizuchi・perapera・kakehashi）から **perapera** に決まった。
  リポジトリ名（github.com/amazake13/perapera）、アプリの題（ウィンドウ・字幕ウィンドウ・README）、パッケージの productName / appId を変えた。
  コマンド（`jaen-live`、`jaen-live-server`）、Python のパッケージ（`jaen_live`）、環境変数（`JAEN_LIVE_*`）、npm の name（`jaen-live-app`。開発中の設定フォルダの名前になる）はそのまま。
  前の非公開のリポジトリ amazake13/jaen-live は、そのまま非公開で残した。

## まだのこと
- Windows での確認（loopback を含む）。
- 配布用の uv 方式をアプリに組み込む（上）。
