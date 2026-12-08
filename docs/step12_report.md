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

## まだ確かめていないこと
- 実際の Windows の PC（SmartScreen の警告、マイク・システム音声の許可）。ユーザーが 0.1.0 を入れ、起動するところまでは動いた。
- Mac の配布（dmg、公証）。今回は `--dir` で起動を確かめただけ。
