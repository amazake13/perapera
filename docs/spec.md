# ユーザーの依頼文（原文のまま。2026-12-06）

ステップ0〜9は最初のメッセージ、ステップ10は途中で追加されたメッセージ。



# 目的
日英の同時翻訳プロトタイプを作る。
流れ：マイク（または WAV を実時間で流す）→ 発話区間検出 → 言語判定 → 文字起こし → 確定した文だけ翻訳 → ターミナルに字幕表示。
動かす環境は次の2つ。
1. M1 Mac（16GB、Apple Silicon）：最初に作る
2. Windows（GPU なし、CPU のみ、ネイティブ。WSL は使わない）
将来は Linux + NVIDIA GPU（RTX A1000）や NPU にも載せるので、そこへ広げられる設計にすること。
まずは「動いて、遅延が測れる」ことが目標。精度のチューニングは後でやる。

# 決まっていること

## モデル
- 日本語ASR：third-intelligence/Haas-ja-v1.0（NeMo、Parakeet-TDT系、0.6B、Apache-2.0）
  - 推論コード：github.com/third-intelligence/Haas-ASR（haas_asr パッケージ）
  - 公式は Linux + NVIDIA GPU + NeMo 2.7 + Triton が前提で、CPU/macOS は非対応。依存の flash-linear-attention==0.5.2（Triton製、import 時にバージョンを厳密チェック）が Mac と Windows では動かないので、移植が必要。
  - カスタム語彙：haas_asr.Vocabulary({"表記": ["よみ", ...]}) を transcribe に渡す。内部では NeMo の GPU phrase boosting を使い、デコード時間は約1.3倍になる。
- 英語ASR：Parakeet TDT 0.6B v2（Mac では parakeet-mlx の mlx-community/parakeet-tdt-0.6b-v2）
- 差し替え・比較用ASR：nvidia/nemotron-3.5-asr-streaming-0.6b（以下 Nemotron）
  - パラメータ数 600M。キャッシュを持ち越すストリーミング型の FastConformer-RNNT で、ja-JP を含む40言語に対応。ライセンスは OpenMDW-1.1（使う前に条項を確認して報告する）。
  - 言語は locale（en-US / ja-JP など）を指定するか、auto にする。auto のときは、文末の句読点の後ろに <en-US> のような言語タグが付いて出力される。
  - ストリーミング時のチャンクサイズは 80 / 160 / 320 / 560 / 1120 ms（att_context_size の右文脈 0 / 1 / 3 / 6 / 13 に対応）。
  - Mac では mlx-audio 経由で MLX 版（mlx-community/nemotron-3.5-asr-streaming-0.6b）が使える。PyPI 版に対応が入っていなければ GitHub の main から入れる。
  - ONNX 版（onnx-community/nemotron-3.5-asr-streaming-0.6b-onnx-int4。560ms 向けに書き出されている）もある。
  - NeMo 版は Haas の NeMo 固定（>=2.7.3,<2.8）と衝突する可能性がある。どうしても必要になったら、別の venv と別プロセスに分けてプロセス間通信でつなぐ。
- 翻訳：tencent/Hy-MT2-1.8B-GGUF の Q4_K_M を llama.cpp の llama-server で動かす（Apache-2.0）。Mac は Metal ビルド、Windows は CPU ビルドを使う。
  - 比較用の候補：cyberagent/CAT-Translate-1.4b（Mac）、cyberagent/CAT-Translate-0.8b（Windows）。どちらも MIT。
- ライセンス：PLaMo 系は規約上使えないので使わない。新しいモデルを足すときは、必ずライセンスを確認して報告する。

## 疑似ストリーミングの方式（Haas 公式デモ demos/README.md と demos/segmenter.py に合わせる）
- 話している途中のフレーズを Δ ごと（既定 250ms）に先頭から読み直し、「途中結果」として表示する。
- 無音が 0.7 秒続いたら確定する。フレーズが最大長（公式は14秒）に達したら一番静かな箇所で切り、残りは次のフレーズの頭にする。
- 確定時にフレーズ全体をもう一度読み直し、その結果を「確定」とする。確定後は変更しない。
- 疑似ストリーミングが成り立つ条件は「最大長のバッファを1回読む時間 < Δ」。読み直しの総コストはフレーズ長の2乗で増える。

# 全体の設計

## 変換する側と動かす側を分ける
- 変換する側（Mac か Linux）：NeMo と PyTorch を使い、各モデルを ONNX に書き出す。トークナイザや設定と一緒に1つのフォルダにまとめる。
- 動かす側：バックエンドの実装を3種類用意し、設定で切り替える。
  - nemo：基準となる実装（Mac / Linux。精度の比較元にする）
  - mlx：Mac 向け
  - onnx：Windows 向け。Mac でも動くようにして、他の実装と結果を突き合わせられるようにする
- Windows には NeMo・PyTorch・Triton・MLX を入れない（ONNX Runtime の CPUExecutionProvider、numpy、llama-server だけで動かす）。
- 作った ONNX は将来 NPU（OpenVINO / Ryzen AI / QNN）に載せるときの入口にもなるので、そのつもりで設計する。

## ASR バックエンドの共通インターフェース
- transcribe(audio: np.ndarray, lang: str | None, vocab) -> ASRResult
  （ASRResult は、テキスト・検出した言語（あれば）・所要時間を持つ）
- ネイティブのストリーミングに対応するバックエンドは supports_native_streaming = True とし、push(chunk) -> 途中結果、finalize() -> 確定結果 を実装する。
- Haas・Parakeet・Nemotron のすべてをこのインターフェースに載せる。

## 設定（YAML とコマンドライン引数の両方で指定できるようにする）
runtime: mlx              # nemo | mlx | onnx
asr:
  ja: haas                # haas | nemotron
  en: parakeet            # parakeet | nemotron
  nemotron:
    mode: reread          # reread | native
    chunk_ms: 560         # native のときだけ使う
    language: fixed       # fixed（ja-JP / en-US を指定）| auto（出力のタグから言語を読む）
pending:
  source: reread          # reread | nemotron_native | none
lid: ecapa                # ecapa | nemotron_tag
- pending.source の意味
  - reread：途中表示も Haas / Parakeet で読み直して出す
  - nemotron_native：途中表示は Nemotron のネイティブストリーミングで出し（計算量はフレーズ長に比例するだけ）、確定時の読み直しだけ Haas / Parakeet で行う
  - none：途中表示は出さず、確定時の読み直しだけ行う
- `--asr-en nemotron` のように、引数1つで切り替えられるようにする。コードの他の部分を変更せずに切り替わること。
- 設定で選ばれたモデルだけをロードする。

# 実装ステップ
各ステップの完了条件を満たしたら、そこで止まって結果を報告し、私の確認を待つこと。

## 0. 調査と計画
- Haas-ASR を clone して src/haas_asr/ と demos/ を読み、次の4点を確認する：
  (a) fla から何を import しているか
  (b) bf16 や CUDA を強制している箇所
  (c) Vocabulary の実装と、NeMo の boosting の呼び方
  (d) segmenter.py のロジック
- `pip download --no-deps flash-linear-attention==0.5.2` でソースを取得し、Haas が使う KDA 関数の引数の仕様と、fla の中に純 PyTorch の参照実装（naive 実装）があるかを確認する。
- mlx-audio の Nemotron 実装が、キャッシュを持ち越すストリーミングに対応しているか確認する。
- Parakeet と Nemotron の既存の ONNX 版について、形式（エンコーダとデコーダの分け方、キャッシュのテンソルが入出力になっているか）を確認する。
- 完了条件：調査結果と、全体の実装計画（ファイル構成を含む）を報告する。

## 1. Haas を Mac で動かす（基準となる nemo 実装）
- uv で Python 3.11 の環境を作る。nemo-toolkit[asr]>=2.7.3,<2.8 を入れ、haas-asr は --no-deps で入れる。
- fla を、Haas が使う関数だけを純 PyTorch で実装した代替モジュールに差し替える（__version__ は Haas のチェックを通る値にする）。fla 0.5.2 に参照実装があれば、それを移植する。
  - KDA の再帰（1ステップ分）の参考：
    S' = Diag(exp(g_t)) S_{t-1}
    S_t = S' + β_t k_t (v_t − S'^T k_t)^T
    o_t = S_t^T q_t
    q/k の L2 正規化やスケールの扱いは、fla 0.5.2 の実装に正確に合わせる（推測で決めない）。
  - 予測ネットワークはトークンを1個ずつ処理するので、再帰形だけで足りるはず。チャンク並列形は、Haas が実際に呼んでいる場合だけ、再帰のループで等価に実装する。
- モデルは float32・CPU で読み込む。動いたら MPS でも試す（M1 で bf16 が使える前提にしない）。
- 完了条件：サンプルの日本語 WAV 数本で妥当な文字起こしが出ること。私が A1000 で出した参照テキスト（後で渡す）と比べて、差分を報告する。

## 2. 速度を測って Δ と最大長を決める（Mac）
- Haas の1回の読み直しにかかる時間 t(L) を測る。条件は L = 2, 4, 6, 8, 10, 14 秒 × CPU/MPS × 語彙あり/なし。
- Δ = max(0.25, 1.5 × t(最大長)) を目安に、Δ と最大長（8〜14秒の範囲）の組み合わせを提案する。
- 完了条件：計測表と推奨設定を報告する。

## 3. 疑似ストリーミング本体
- 入力は2モード：(a) WAV を実時間で流すシミュレーション（再現テスト用。こちらを先に作る）、(b) マイク（sounddevice、16kHz mono）。
- 発話区間の検出には Silero VAD を使う（公式デモの音量しきい値方式は定常ノイズに弱いため）。無音 0.7 秒で確定し、最大長に達したら最も静かな箇所で分割する。
- 推論は専用スレッド1本で回す。読み直しが Δ に間に合わないときは、古い要求を捨てて最新のものだけ処理する（遅延を溜めない）。
- 表示はターミナル（rich）で、確定は通常色、途中は薄い色にする。途中結果のうち、直近2回の結果に共通する先頭部分（文字単位で比較）は「ほぼ確定」として少し濃く表示する。
- このステップでは pending.source = reread と none を実装する。
- 完了条件：WAV シミュレーションで、途中結果から確定までが公式デモと同じように流れること。

## 4. 語彙
- Vocabulary は確定時の読み直しだけに使う（設定で途中結果にも使えるようにしておく）。
- 語彙は1つの YAML または JSON ファイル（表記・読みのリスト・英訳）で管理し、翻訳段と共有する。
- NeMo の boosting が CPU/MPS で動かない場合は後処理で代替する：出力テキストを読み（カタカナ）に変換して語彙の読みと照合し、一致した区間を表記に置き換える（pyopenjtalk か fugashi+unidic を使う）。どちらの方式を採ったか報告する。この後処理は ONNX 版でも使えるように、実装から独立させておく。
- 完了条件：固有名詞を含むテスト音声で、語彙あり/なしの違いを報告する。

## 5. 英語ASR、Nemotron、言語判定
- parakeet-mlx を共通インターフェースに載せ、同じ疑似ストリーミングの枠組みで動かす（フレーズ全体を毎回読み直す）。
- Nemotron（MLX 版）を載せる。
  - reread：Haas / Parakeet と同じ疑似ストリーミング。まずこちらを作る。
  - native：キャッシュを持ち越してチャンクを流す本来のストリーミング。途中結果がそのまま積み上がり、VAD で確定したときに finalize する。mlx-audio が対応していなければ報告して、reread だけにする。
  - pending.source = nemotron_native を実装する。
- 言語判定：
  - ecapa：speechbrain/lang-id-voxlingua107-ecapa の出力から ja と en の2つだけを取り出して2択で判定する。フレーズ開始から約1秒の時点で判定し、確定時の読み直しはその言語のモデルで行う。1秒未満の短いフレーズは、直前のフレーズの言語を引き継ぐ。
  - nemotron_tag：Nemotron を auto で動かし、出力末尾のタグで言語を決める（タグは表示前に取り除く）。
- Nemotron で単語ブーストが使えるか確認する。使えなければ、英語の語彙対応は保留でよい（Parakeet 側も同じ扱い）。
- 完了条件：日英が交互に話されるテスト音声で、ecapa と nemotron_tag それぞれの判定ミス率と、ミスした例を報告する。

## 6. 翻訳
- llama-server で Hy-MT2-1.8B Q4_K_M を起動し、HTTP で呼び出す（Mac と Windows で共通の呼び出し方にする）。
- 確定したテキストを「。？！.?!」で文に分ける。文末のない断片は保留して、次のフレーズにつなげる。
- プロンプトは Hy-MT2 公式の「用語」テンプレートと「背景情報（文脈）」テンプレートを使う。文脈は直前の1〜2文、用語はその文に出てくる語彙だけを入れる。プロンプトの固定部分は先頭に置き、llama-server のプロンプトキャッシュが効くようにする。
- サンプリングは公式推奨値（temperature 0.7、top_p 0.6、top_k 20、repetition_penalty 1.05）から始める。
- 日→英と英→日の両方向に対応する。
- 完了条件：確定から訳文が表示されるまでの遅延を測って報告する。

## 7. 計測ログと比較スクリプト
- フレーズごとに、発話終了時刻・確定時刻・訳文表示時刻・各読み直しの所要時間・メモリ使用量を JSONL に記録する。終了時に中央値と95パーセンタイルを表示する。
- 比較スクリプト：書き起こし付きの同じ WAV セットを、「バックエンド × 実装（nemo / mlx / onnx）× モード × チャンクサイズ × 動作環境」の組み合わせごとに流し、次の項目を1つの表（CSV と Markdown）にまとめる。
  - 英語：WER（whisper-normalizer で正規化してから計算）
  - 日本語：CER（Haas リポジトリの評価で使っている jacer が使えればそれを使う）
  - 読み直し1回の所要時間（中央値と最大）、発話終了から確定までの遅延、ピークメモリ
- モデルは1つずつロードしては解放する。
- 完了条件：Mac での比較表を報告する。

## 8. ONNX 化（変換する側の作業。Mac か Linux で行う）
- Haas
  - fla 代替モジュールを入れた状態で、NeMo の model.export() で書き出せるか試す。うまくいかなければ、エンコーダ・予測ネットワーク・joint を別々に書き出す。
  - 予測ネットワークは1トークン分の計算として書き出し、KDA の状態（各層の S 行列。短い畳み込みがあればそのキャッシュも）を入力と出力に含める。
  - TDT の貪欲デコードは numpy で自前実装する。NeMo の TDT 貪欲デコードと、onnx-asr の NeMo TDT 実装を参考にする。
- Parakeet：既存の ONNX 版（onnx-asr 用の istupakov/parakeet-tdt-0.6b-v2-onnx など）を使う。デコードは Haas 用に作ったものを共通で使う（違うのは予測ネットワークの状態だけのはず）。
- Nemotron：既存の ONNX 版を使う。キャッシュを持ち越すストリーミングが ONNX のまま回せない場合や、チャンクサイズを変えたい場合は、サイズごとに自分で書き出す。
- Silero VAD と ECAPA も ONNX で動かす。ECAPA の書き出しが難しければ、onnx 実装での既定の言語判定を nemotron_tag にする。
- INT8 化：ONNX Runtime の動的量子化で、エンコーダを INT8 にした版も作る。
- 完了条件：
  - Haas の onnx 実装が、テストセットの全件で nemo 実装（Mac の CPU、float32）とトークン列が完全に一致すること。一致しなければ、最初にずれる位置とその原因を報告する。
  - INT8 版の CER/WER の変化と速度を、比較表に加えて報告する。

## 9. Windows（CPU）対応
- runtime: onnx で、Windows ネイティブ環境で動かす。依存は uv で管理し、mlx 系のパッケージには platform マーカー（sys_platform == 'darwin'）を付ける。
- Windows でもステップ2と同じ計測表を作る。「最大長のバッファを1回読む時間 < Δ」を満たす組み合わせがなければ、pending.source の既定を nemotron_native にする（CPU では reread はほぼ間に合わない想定）。
- 翻訳は CPU ビルドの llama-server で動かす。CPU では prefill が遅延の大部分を占めるので、文脈は直前1文から始める。1文あたりの遅延が2秒を超える場合は、CAT-Translate-0.8b とも比較する。
- Windows 特有の注意：
  - 音声入力は sounddevice（WASAPI）を使い、入力デバイスを一覧表示して選べるようにする
  - パスは pathlib で扱い、POSIX 専用の API（fork やシグナルなど）は使わない。プロセスを分ける場合は spawn 方式を前提に書く
  - ターミナル表示が Windows Terminal で崩れないことを確認する
- GitHub Actions に windows-latest のジョブを追加し、onnx 実装でユニットテストと短い WAV のシミュレーションを回す（モデルはキャッシュする）。
- 完了条件：
  - Windows で `uv run <アプリ名> --input test.wav` を実行すると、VAD → 言語判定 → 文字起こし → 翻訳 → 表示まで一通り動くこと
  - 比較表に Windows（CPU）の列が加わり、精度が Mac の onnx 実装と一致していること（INT8 版は差分を明記する）

# 制約と方針
- Mac のメモリ16GBは macOS と共有。常駐する全モデルの合計使用量を測り、10GB を超えそうなら報告する。
- 依存パッケージのバージョンは uv で固定する。
- CUDA 前提のコードは消さずに条件分岐で残し、Linux + NVIDIA でも同じコードが動くようにする（後で A1000 に戻すため）。
- 大きなモデルをダウンロードする前に、サイズとライセンスを報告する。
- API の仕様は推測で決めず、ソースを読んで確認する。わからないことは質問する。

まず、ステップ0だけを実行して報告してください。

## 10. Electron アプリ化
### 設計上の前提（ステップ3から守ること）
- コア（VAD・ASR・言語判定・翻訳・フレーズの状態管理）は UI に依存しないライブラリとして作る。ターミナル表示は、そのライブラリを使う側の1つという位置づけにする。

### 構成
- Electron（TypeScript）。メインプロセスが Python サイドカーと llama-server を子プロセスとして起動・監視・終了する。
  - 子プロセスが落ちたら再起動する。
  - アプリ終了時は子プロセスを確実に終了させる（Windows ではプロセスツリーごと終了させる）。
- Python サイドカー：コアをそのまま使う、localhost の WebSocket サーバー。ポートは空いているものを自動で選び、メインプロセスに通知する。
- レンダラー：マイク（getUserMedia）またはシステム音声（メインプロセスの setDisplayMediaRequestHandler で audio: 'loopback' を許可）から音声を取り、AudioWorklet で 16kHz mono に変換して、20ms 程度のフレームでサイドカーに送る。
  - 入力元はマイクとシステム音声のどちらかを選んで切り替える。
  - テスト用に、WAV ファイルを実時間で流す入力も用意する。
- Windows でも loopback でシステム音声が取れるか、実機で確認して報告する。

### プロトコル（JSON。音声だけはバイナリの Int16）
- クライアント → サーバー：音声フレーム、設定の変更、用語集の更新
- サーバー → クライアント：
  - {type: "pending", phrase_id, lang, text, stable_len}
  - {type: "settled", phrase_id, lang, text}
  - {type: "translation", sentence_id, src_lang, src, tgt}
  - {type: "metrics", ...}
  - {type: "status", ...}（モデルの読み込み状況、ダウンロードの進捗など）

### UI
- 原文と訳文の2段の字幕。確定と途中で色を分け、言語のバッジを付ける。
- 常に最前面に表示される字幕ウィンドウのモード（枠なし・背景の透明度を調整できる）。
- 入力元とデバイスの選択、バックエンドの設定画面（YAML と同じ項目）、用語集の編集画面、遅延メーター。

### 権限と配布
- macOS：Info.plist に NSMicrophoneUsageDescription と NSAudioCaptureUsageDescription を入れ、エンタイトルメントに com.apple.security.device.audio-input を付ける。使う前に systemPreferences.askForMediaAccess('microphone') で許可を確認する。
- モデルはアプリに同梱しない。初回起動時にアプリのデータフォルダへダウンロードし、進捗・サイズ・ライセンスを画面に表示する。
- 開発中は手元の Python 環境を使う。配布用の Python 環境の作り方（uv で初回起動時に構築する方式、PyInstaller などで同梱する方式）は、Mac と Windows それぞれで候補を比較して報告する。

### 完了条件
- Mac と Windows の両方で、`npm run dev` で起動したアプリから、マイク入力とシステム音声入力のどちらでも字幕と訳が出ること。
- 同じテスト WAV を流したとき、ターミナル版と同じ確定テキストになること。
