# ステップ12 報告：Windows のインストーラー（exe 1つで入れる）

ユーザーの質問「Exe一つで動く？」→ いまは動かない（uv・Node を入れ、ZIP を展開して `uv sync`・`npm run dev`）と答え、
インストーラーを提案した。ユーザーの「はい」で作った。

## 結論（2026-12-08）
- `perapera-Setup-0.1.0.exe`（218.9 MB、署名なし）を GitHub Actions の windows-latest で作れるようにした（`.github/workflows/package-win.yml`、手動）。
- Windows 側に Python・uv・Node は要らない。モデル（既定で 2.5 GB）はアプリの「モデル」の画面から落とす（ログインは要らない）。
- CI で、黙って入れて（`/S`）、入れたアプリを既定の設定のまま起動し、`tests/assets/en_short.wav` を流した：
  ECAPA が3文とも英語と判定し、WER 15.91（これまでの Windows の CI と同じ）、CAT 0.8b の訳が出た（run 47945550910）。
- ユーザーの「いいよ」でリリース **v0.1.0** として公開した（https://github.com/amazake13/perapera/releases/tag/v0.1.0。
  タグはインストーラーを作ったコミット 0858eb5）。ログインなしで落とせることを確かめた。README の Windows の手順をインストーラーにした。

## 作り
| 部分 | 作り方 | 大きさ（Windows） |
|---|---|---|
| サイドカー | `tools/dist/build_sidecar.py`：配る分だけの環境（`uv sync --locked --no-dev --extra onnx --extra server --group dist`）から PyInstaller 6.22.3 の `--onedir` | 468 MB（うち unidic-lite 248 MB） |
| アプリ | electron-builder 26.18.0 の NSIS。ワンクリック・ユーザーごと（管理者の権限は要らない） | 展開して 811 MB |
| インストーラー | 上の2つと `assets/models`・`configs/*.yaml`・`LICENSE` を resources に入れる | **218.9 MB** |

- アプリは `resources/` を基準にする（開発中のリポジトリの直下と同じ並び：`assets/models`、`configs`、`sidecar`）。
  `REPO_ROOT = resolve(__dirname, '..', '..')` のままで、インストールしたアプリでは resources を指す（`dist/main.js` は `resources/app.asar/dist`）。
  `resources/sidecar/jaen-live-server(.exe)` があればそれを使う（`app/src/main/services.ts`）。
- サイドカーのモデルのフォルダ：固めたサイドカーの既定の `models/` はないので、アプリは「アプリのデータフォルダ/models」を使う（前からの動き）。
- `licenses/`：サイドカーの中に、環境の Python パッケージ（51 個）のライセンスのファイルと一覧（`packages.txt`）を写す。
- 道具のライセンス：PyInstaller は GPL-2.0 以降（bootloader の例外つきで、作ったものは自由なライセンスで配れる）、electron-builder は MIT。
  どちらも作るときだけ使う。PyInstaller は uv の `dist` グループ、electron-builder は package-lock で固定。
- インストール先は `%LOCALAPPDATA%\Programs\jaen-live-app`。ワンクリック・ユーザーごとのとき、electron-builder は npm の name をフォルダ名にする
  （app-builder-lib の `getWindowsInstallationDirName`）。name は開発中の設定フォルダの名前でもあるので変えない。
  ショートカットと「アプリ」の一覧の名前は perapera。

## 確かめたこと
- Mac：固めたサイドカー（459 MB）を `tools/ws_client.py --server-cmd` で動かし、en_short で確定3・CAT の訳2。
- Mac：`electron-builder --mac dir` で作ったアプリ（`JAEN_LIVE_E2E_APP` で起動）で、確定が固めたサイドカー単体と同じ・訳2。
- Windows（CI）：上の「結論」。画面の PNG も残した（artifact `package-win`）。

## 直したこと
- **Mac のパッケージが起動直後に落ちた**（`Fatal process out of memory: Failed to reserve virtual memory for CodeRange`）。
  ステップ10で書いた Hardened Runtime のエンタイトルメントに JIT の許可がなかった。手元に開発用の証明書があると electron-builder が
  署名するので、そこで初めて出た。`com.apple.security.cs.allow-jit` と `allow-unsigned-executable-memory` を足して動いた。
- `tools/fetch_models.py`：アプリのモデルの一覧（manifest）から、同じ並びでモデルを落とす（sha256 を確かめる。asset は写す）。CI とターミナル版用。

## 行き止まり
- 手元の環境（PyTorch・NeMo 入り）で固めると 2.3 GB になった（`--collect-submodules jaen_live` で NeMo の実装まで拾うため）。
  配る分だけの環境を別に作って固める（CI と同じ）。
- npm 11 はインストール時のスクリプトを既定で止める。止まったのは electron-winstaller（Squirrel 用）、esbuild の確認、fsevents（Mac）で、NSIS には要らない。
- 入れ先を `Programs\perapera` と決めつけて CI が落ちた（実際は npm の name。上の「作り」）。入れたあとに perapera.exe を探すようにした。

## 初めて起動したときの案内（ユーザーの「セットアップでモデルのインストール画面が出る？ / 出なくてそのままアプリが起動した / モデルは何もなかった」）
- セットアップ（NSIS のワンクリック）にはモデルの画面はない。モデルはアプリの「モデル」の画面から落とす作りだが、何も案内がなく、
  裏でサイドカーがモデルを読めずにエラーになっていた。
- 直したこと（0.1.1）：
  - 起動するときに、この OS の既定で使うモデル（manifest の `optional` で決まる。`ModelStatus.required`）が揃っているかを確かめ、
    足りなければサイドカーを起動せずに待つ（状態 `waiting`）。上の帯は「モデルをダウンロードしてください」。
  - 待ちに入ったらモデルの画面を自動で開き、「必須のモデルが N つ足りません（あと X GB）」と「必須のモデルをまとめてダウンロード」を出す。
  - 落とし終わったら自動で起動する（「読み込み直す」を押さなくてよい）。
- 確かめたこと：
  - Mac の開発版で、Silero VAD だけを抜いたモデルのフォルダで起動 → 画面が開き（`runs/step12/firstrun-mac-download.png`）、
    まとめてダウンロード → 自動で起動 → en_short で確定3。
  - Windows（CI、run 47956701977）：入れたアプリを、データフォルダもモデルも空の状態で起動 → 通しのテストが「まとめてダウンロード」を押す →
    アプリが 2.5 GB を落とし、自動で起動 → 既定の設定で WER 18.18、訳あり。CI の package-win.yml はこの流れに変えた
    （前の「CI で落としたモデルを JAEN_LIVE_MODELS で渡す」確認は、これに含まれるので外した）。
- 0.1.1 として作り直し（run 47957522457、`perapera-Setup-0.1.1.exe` 218.9 MB、同じ確認が通った）、v0.1.1 として公開した（Latest）。

## 文字起こしされない（ユーザーの「なんか文字起こしされないわ / Flushedみたいのがログに出てたかも / あんまテストできなかったからこれ以上わかんないけど解決できる / Fp32でやった」）
- `flushed` は、止めたとき（flush）に残りを確定し終えた合図。それが出たのに確定がないので、サイドカーはモデルを読み終えて音を受け取る状態だった。
  そのうえで、音が届いていない・声として拾えていない・fp32 のときだけの不具合、のどれかと考えた。
- **fp32 ではなかった**：CI の Windows で、公開した v0.1.1 を入れ、WAV・疑似のシステム音声 × INT8・fp32 を流した（run 48060997117）。
  4つとも WER 15.91〜18.18 で、訳も出た。
- **マイクの経路は、これまで一度も通していなかった**：
  - Windows（CI）：録音の装置がないので、偽のマイクでも `getUserMedia` が `Requested device not found`。
    `--use-fake-device-for-media-stream` で装置の一覧を偽にした（Chromium の `media_devices_manager.cc` の `GetFakeAudioDevices`）。Mac には付けない（ステップ10で止まった）。
  - Mac：開けるようになっていたが、29 秒すべて 0（無音）で確定 0。それでも通しのテストは成功で終わっていた。
    偽のマイクは音声のプロセスで WAV を読むが、そのプロセスのサンドボックス（`kAudioServiceSandbox`、Mac・Windows で既定で有効）で読めず、
    0 フレームを返していた（`simple_sources.cc` の `FileSource::OnMoreData`）。テストのときだけ `--disable-features=AudioServiceSandbox` にして、
    Mac で確定3（INT8・fp32 とも）。マイク → AudioContext → AudioWorklet → WebSocket の経路は、本物のマイクと同じ。
- ユーザーの PC で何が起きたかは、まだわからない。次に起きたら原因がわかるように、また、ユーザーに直し方が伝わるようにした（0.1.2）：
  - サイドカーが、flush ごとに受け取った音の秒数・最大と平均の音量（dBFS）・声の区間の数・確定の数を `flushed` に入れる。アプリはログに
    「区切り：入力 29.4 秒、音量 最大 -6 dBFS・平均 -26.5 dBFS、声の区間 3、確定 3」の形で出す。
  - 2 秒以上聞いて確定が 0 のとき、帯で知らせる：音がほとんど来ていない（最大 -50 dBFS 未満）なら入力の選び方と OS の許可を、
    音は来たが声の区間が 0 なら、マイクに近づくか音量を上げるように。聞いている間も、8 秒続けてほぼ無音（-70 dBFS 以下）なら知らせる。
  - マイクを開くときに、OS のマイクの許可（`getMediaAccessStatus`）をログに出す。Windows の `denied` / `restricted` は、Electron 45.6.1 では
    `DeviceAccessInformation` の DeniedByUser / DeniedBySystem（`electron_api_system_preferences_win.cc`）。デスクトップアプリで本当に録れないかと
    一致するかは確かめていないので、止めずに、音が来ないときの案内（「デスクトップ アプリがマイクにアクセスできるようにする」をオンに）にだけ使う。
  - 読み込むときに、ASR・言語判定・量子化・翻訳と、かかった秒数・メモリをログに出す（どの設定で動いていたかがわかる）。
  - 聞いている途中に設定を変えると、サイドカーが読み込み直す間の音は捨てられる（`put_audio`）。黙って続けずに、聞き取りを止めて
    「もう一度『開始』を押してください」と出す。
  - 通しのテストは、確定が1つもなければ失敗にする。
  - CI：package-win.yml で、作ったインストーラーに入力（WAV・疑似のマイク・疑似のシステム音声）× 量子化（INT8・fp32）を流す（`tools/dist/check_inputs.sh`。
    公開済みのものは windows-inputs.yml で同じ確認）。
- OS の録音（WASAPI・loopback）と、本物の許可の画面は、CI でも手元でも通せない。ユーザーの PC で確かめてもらう必要がある。
- 0.1.2 を作り（run 48064360617、コミット a554a01）、初めて起動したときの確認に続けて、入力 × 量子化の6通りが Windows で通った
  （WAV INT8・fp32 は WER 18.18、疑似のマイク INT8 18.18・fp32 15.91、疑似のシステム音声 15.91・15.91。訳 2〜3）。v0.1.2 として公開した（Latest）。
  - 疑似のシステム音声は最大 0 dBFS・平均 -22.7 dBFS で、元の WAV（-6・-26）より大きく届く（隠した窓の再生の経路。原因は見ていない）。

## まだ確かめていないこと
- 実際の Windows の PC（SmartScreen の警告、マイク・システム音声の録音と許可）。ユーザーが入れて fp32 で聞かせたが、文字が出なかった（上。どの版か・入力は何だったかは聞いていない）。
- Mac の配布（dmg、公証）。今回は `--dir` で起動を確かめただけ。
