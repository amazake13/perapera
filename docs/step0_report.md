# ステップ0 調査結果と実装計画（2026-12-06）

調べた資料はすべて `research/` に置いた（Git 管理の外にする予定）。

- `research/Haas-ASR/`（clone。HEAD acc614f）
- `research/dl/fla/x/`（flash-linear-attention 0.5.2 と fla-core 0.5.2 の wheel を展開したもの。カーネル本体は fla-core 側にある）
- `research/dl/nemo/x/`（nemo-toolkit 2.7.3 の wheel を展開したもの）
- `research/mlx-audio/`（GitHub main の sparse clone、fc83225）、`research/dl/mlx-audio-whl/`（PyPI 0.6.9）
- `research/dl/parakeet-mlx/x/`（0.8.0）、`research/dl/onnx-asr/x/`（0.12.0）
- `research/dl/nemotron-onnx/`、`research/dl/parakeet-onnx/`（ONNX のグラフ部分だけ。重みの .data は落としていない）
- `research/dl/haas-hf/config.yaml`（Haas-ja-v1.0 のモデル設定）
- `research/dl/licenses/openmdw-1.1.txt`

「確認済み」はソースか設定ファイルを読んで確かめたこと。「未確認」は推測なので、後のステップで確かめる。

---

## (a) Haas が fla から使っているもの（確認済み）

- 使っているのは `fla.layers.kda.KimiDeltaAttention` クラスだけ（`haas_asr/_fla.py` の `load_kda_class()` が初めて使うときに import する）。
- 作り方（`prednet.py:205`）：`KimiDeltaAttention(hidden_size=640, num_heads=5, head_dim=64, expand_v=1.0, conv_size=4, mode="chunk", use_short_conv=True, layer_idx=i)` を2層。
- 呼び方：`out, _, _ = layer(hidden_states=x, past_key_values=cache, use_cache=...)`（入力は batch-first `[B, T, 640]`）。
- Haas が読む属性：`num_v_heads, head_k_dim, head_v_dim, key_dim, value_dim, conv_size`。
- キャッシュとのやりとり：`len(cache)`、`cache[i]` → `{"recurrent_state": [B,5,64,64], "conv_state": (q,k,v) 各 [B,320,4]}`、`cache.update(layer_idx=..., recurrent_state=..., conv_state=..., offset=...)`。
- **バージョンの確認は `fla.__version__` ではなく、`importlib.metadata.version("flash-linear-attention") == "0.5.2"`**（パッケージのメタデータ）。代替モジュールで確認を通すには、`flash-linear-attention` という名前でバージョン 0.5.2 のパッケージとして入れる必要がある（`__version__` を書き換えるだけでは通らない）。

## fla 0.5.2 の KDA の正確な仕様（確認済み。`fla/layers/kda.py` と `fla/ops/kda/fused_recurrent.py` から）

- 推論時（`not training` かつ `q_len <= 64`）は `mode="chunk"` を指定していても **fused_recurrent カーネルに切り替わる**（`kda.py:212`）。Haas のデコードは1トークンずつなので、**再帰形だけで足りる**。チャンク並列形は学習時だけ使われる。
- 1層の計算（H=HV=5, K=V=64, D=320）：
  1. `q = silu(shortconv_q(q_proj(x)))`、k と v も同じ（短い畳み込みはチャンネルごと・カーネル幅4・バイアスなし）。
     - 1ステップの畳み込み：`cache = roll(cache, -1)`、`cache[..., -1] = x_t`、`y = Σ_w cache·weight[d,0,w]`、そのあと silu。キャッシュは `[B, D, 4]`。
  2. `g_raw = f_proj(x)`（Linear 640→64 → Linear 64→320、どちらもバイアスなし、間に活性化なし）、`beta_raw = b_proj(x)`（640→5）
  3. カーネル内で、ヘッドごとに：
     - `q ← q / sqrt(Σq² + 1e-6)`、`k ← k / sqrt(Σk² + 1e-6)`、`q ← q · K^-0.5`（L2 正規化のあとで 1/8 を掛ける）
     - `gk = −exp(A_log[h]) · softplus(g_raw + dt_bias[h·K + k])`（softplus は入力 > 20 でそのまま返す）
     - `beta = sigmoid(beta_raw)`（`allow_neg_eigval=False`、`lower_bound=None`）
     - 状態は **state_v_first=True で `[V, K]` の並び**：
       `S ← S ⊙ exp(gk)[None, :]`、`v' = beta·(v − S k)`、`S ← S + v' kᵀ`、`o = S q`
     - 計算と状態は float32 で行い、出力 o は v と同じ dtype に戻す。
  4. `o = RMSNorm_head(o)·weight · sigmoid(g_proj(x))`（ヘッドごと dim=64、eps=1e-5、g_proj は Linear 640→64（バイアスなし）→ Linear 64→320（バイアスあり））
  5. `out = o_proj(o)`（320→640）
- 依頼文の式（`S' = Diag(exp(g)) S`, `S = S' + β k (v − S'ᵀk)ᵀ`, `o = Sᵀq`）は `[K,V]` の並びで同じ計算。ただし Haas の状態の受け渡しは `[V,K]` の並びなので、代替モジュールも `[V,K]` で持つ。
- **純 PyTorch の参照実装がある**：`fla/ops/kda/naive.py` の `naive_recurrent_kda` と `naive_chunk_kda`。ただしこれは g と beta を活性化済みで受け取り、q/k の L2 正規化をせず、状態は `[K,V]` の並び。移植するときは、3 の前処理をこれに足して、状態を転置する。
- `ShortConvolution`・`FusedRMSNormGated`・`l2norm` も Triton で書かれているので、上の式で書き直す（どれも数行）。
- パラメータ名（state_dict のキー）は `q_proj, k_proj, v_proj, q_conv1d.weight [320,1,4], k_conv1d, v_conv1d, f_proj.0/1, b_proj, A_log [5], dt_bias [320], g_proj.0/1(.bias), o_norm.weight [64], o_proj` に合わせる。

## (b) bf16 や CUDA を強制している箇所（確認済み）

- `haas_asr/model.py`：`load_model(device="cuda", dtype="auto")` が既定。`auto` は **device が cuda のときだけ bf16、それ以外は float32**。CPU や MPS を渡せば自動で float32 になるので、強制ではない。docstring に「公開している精度は GPU の bf16 で測った。float32 だと文字起こしが少し変わる」とある → A1000 の参照テキストとは細かい差が出るはず。
- `demos/app.py` の `--device` の既定が cuda、`demos/inference.py` は cuda のときだけ `torch.cuda.get_device_name` を呼ぶ。
- `boosting.py` は `use_triton=None`（Triton があれば使う）。NeMo 側（`boosting_graph_batched.py:446`）は `use_triton and states.device.type == "cuda"` のときだけ Triton を使い、それ以外は `_advance_pytorch`。
- NeMo の TDT label-looping 貪欲デコードは `x.device.type == "cuda"` のときだけ CUDA graphs を使い、それ以外は `torch_impl`（純 PyTorch）。
- `src/` の中に `.cuda()` を直接呼ぶ箇所はない。**Mac で動かない原因は fla（Triton）だけ**。
- Haas の pyproject には、NeMo 2.7.3 の CUDA graph デコーダの不具合を避けるための `compile-bytecode = true` と、transformers>=5.10 などの override がある。自分のプロジェクトにも同じ override を写す。

## (c) Vocabulary の実装と NeMo の boosting の呼び方（確認済み）

- `Vocabulary({"表記": ["よみ", ...]}, alpha=2.0)`。ブーストする綴りは「各読み」「読みがかなならカタカナにしたもの」「表記」を、すべて小文字にしたもの。
- `find/format`：ひらがな→カタカナ・全角→半角・小文字に揃えて照合し、文字種の変わり目の空白は無視する。英字の単語の途中ではマッチしない。長い語を優先し、見つかった区間を表記に置き換える。純 Python なので、どの実装でも使える。
- `boosting.transcribe` の流れ：
  1. `enable()`：デコードを `greedy_batch` + `greedy.enable_per_stream_biasing=True` に切り替える（`model.change_decoding_strategy`）。
  2. `_compiled()`：綴りごとにトークン列を2通り（文頭の `▁` 付きと文中用）作って `ContextGraph(context_score=1.0, depth_scaling=1.0)` を組み、`GPUBoostingTreeModel.from_context_graph(...)` にして NeMo の `biasing_multi_model._BIASING_MODEL_CACHE` に入れる（キーはトークナイザの id とハッシュ。最大32個）。
  3. 音声ごとに `Hypothesis.empty_with_biasing_cfg(BiasingRequestItemConfig(boosting_model_alpha=alpha, cache_key=key))` を作り、`model.transcribe(..., partial_hypothesis=[...])` に渡す。
  4. `model._transcribe_output_processing` を差し替えて、エンコーダ出力1回分を「ブーストなし」と「ブーストあり」で2回デコードする（だから約1.3倍）。
  5. ガード：音声のどの 30ms 窓も RMS 0.012 未満なら、ブーストしない方を使う。それ以外は difflib で比べ、変わった部分が登録語を丸ごと含むときだけブーストした方を採る。最後に `vocabulary.format`。
- CPU では Triton の代わりに PyTorch 版の経路を通るので、**動く見込みは高い（未確認）**。MPS で動くかは未確認。ステップ4で試す。
- ONNX 実装には NeMo のブーストがないので、ブーストを numpy で書き直すか、ステップ4の後処理（読みで照合して置き換える）で代わりにする。

## (d) segmenter.py と realtime.py の動き（確認済み）

- 既定値：`pause_seconds=0.7, max_phrase_seconds=14.0, cut_search_seconds=3.0, min_audio_seconds=0.8, min_speech_seconds=0.3, silence_rms=0.012`（約 -38 dBFS、届いたフレームごとに判定）。
- `push(frame)`：
  - まだ発話がない間の無音は捨てる（時刻だけ進める）。最初の有音フレームがフレーズの始まり。
  - 無音が続いて 0.7 秒に達したとき、まだ「読む価値なし」（下の readable でない）なら、雑音とみなして捨てる。
  - 有音のフレームが来ると、末尾の無音の長さを0に戻す。
- `readable()`：長さ 0.8 秒以上、かつ発話が 0.3 秒以上。
- `ended_by_pause()`：readable で、末尾の無音が 0.7 秒以上。**確定したフレーズの音声には末尾の無音 0.7 秒も含まれる**。
- `too_long()`：14 秒以上。`take_phrase()` は、最後の3秒の中でエネルギーが一番小さい 100ms 窓の中央で切り、残りを次のフレーズの頭にする（残りは全部「発話」として数える）。
- `realtime.py` の回し方（20ms ごと）：
  1. too_long か ended_by_pause なら確定：フレーズ全体を読み直して、空でなければ追加し、以後は変えない。
  2. それ以外で、新しい音声があり、readable で、前回の読み始めから 250ms 以上経っていれば、途中結果を読む。
  - 読むのはいつも最新の音声なので、要求は溜まらない（読みが遅ければ次の読みが遅れるだけ）。確定は途中結果より優先する。停止時は readable なら確定する。
- `inference.py`：推論は専用スレッド1本（毎回別のスレッドから呼ぶと2〜3倍遅い、とコメントにある）、`torch.set_num_threads(min(16, コア数))`、ウォームアップあり。

## mlx-audio の Nemotron 実装（確認済み）

- **PyPI の mlx-audio 0.6.9（最新）に `stt/models/nemotron_asr/` が入っている**。GitHub の main から入れる必要はない（HF のカードの「0.4.3 には入っていない」は古い）。MIT。`mlx>=0.32.4`、`transformers>=5.14` が必要。
- **キャッシュを持ち越すストリーミングに対応している**：`model.create_streaming_session(language=..., transcription_delay_ms=...)` → `NemotronStreamingSession`
  - `feed(pcm)`（float32 mono 16k、別スレッドから呼んでよい）、`step(max_decode_tokens=4)` → 増えた分のテキストのリスト、`close()` のあと `done` になるまで step、`reset()`、`cancel()`
  - 中身は `StreamingLogMelSpectrogram` + `ConformerStreamingState`（attention のキャッシュと畳み込みのキャッシュを持ち越す）+ LSTM の予測ネットワークの状態の持ち越し。
- チェックポイントが対応している先読みは `[56,3],[56,0],[56,6],[56,13]` だけ → **80 / 320 / 560 / 1120 ms**。**160ms（右文脈1）はチェックポイントの設定（`supported_num_lookahead_tokens: [3,0,6,13]`）に入っていない**。NVIDIA のカードの精度表には 160ms の列があるので食い違っている。
- 言語は prompt_dictionary の番号：`en-US=0, ja-JP=10, auto=101`。
- 言語タグ（`<ja-JP>` など）は特殊トークンで、`step()` の中の `tokenizer.decode` が既定で取り除く。session からは判定した言語を取り出せない（`tokenizer.detected_language(tokens, vocab)` という関数はある）。nemotron_tag を実装するには、step を自分で書く（約40行）か、トークン id を横取りする。
  - タグの位置は、mlx-audio の README では「先頭」、NVIDIA のカードでは「文末の句読点の後ろ」と書いてあり、食い違っている。ステップ5で実物を見て確かめる。
- Nemotron の mlx 実装に単語ブーストの仕組みはない。

## parakeet-mlx（確認済み）

- 0.8.0、Apache-2.0。`from_pretrained(id, dtype=mx.bfloat16)`、`get_logmel(mx.array, model.preprocessor_config)` → `model.generate(mel)`。numpy の配列をそのまま渡せる（ファイルから読むときだけ ffmpeg を使う）。
- 既定は bf16。M1 で bf16 が速いかは未確認なので、fp32 / fp16 と比べる。
- 単語ブースト（`boost.words`）があるが、ビームサーチ（`Beam(booster=...)`）のときだけ使える。貪欲デコードでは使えない。

## 既存の ONNX 版の形式（確認済み。グラフだけ落として入出力を読んだ）

### Parakeet（istupakov/parakeet-tdt-0.6b-v2-onnx。NeMo の `model.export()` で書き出したもの）
- `nemo128.onnx`（前処理）：`waveforms [B,N], waveforms_lens` → `features [B,128,T], features_lens`（MIT）
- `encoder-model.onnx`（+ `.onnx.data` 2.4GB）：`audio_signal [B,128,T], length` → `outputs [B,1024,T'], encoded_lengths`。全文を読む方式で、キャッシュはない。
- `decoder_joint-model.onnx`：予測ネットワークと joint を1つにまとめたもの。
  - 入力：`encoder_outputs [B,1024,1], targets [B,1] int32, target_length [B] int32, input_states_1 [2,B,640], input_states_2 [2,B,640]`
  - 出力：`outputs [B,1,1,1030]`（トークン1024 + blank + duration 5つ）`, prednet_lengths, output_states_1, output_states_2`
  - **状態は入力と出力の両方にある**。
- INT8 版あり（エンコーダ 652MB）。onnx-asr（MIT）の貪欲デコードは `asr.py` と `models/nemo.py`。

### Nemotron（onnx-community/...-onnx-int4。onnxruntime-genai 向け）
- `encoder.onnx`：
  - 入力：`audio_signal [1,65,128]`（新しい mel 56フレーム + 前処理キャッシュ9フレーム）`, length, cache_last_channel [1,24,56,1024], cache_last_time [1,24,1024,8], cache_last_channel_len, lang_id int64 [1]`
  - 出力：`outputs [1,7,1024], encoded_lengths` と、3つのキャッシュの `*_next`
  - **キャッシュが入力と出力にあるので、普通の ONNX Runtime だけでストリーミングを回せる**。
  - ただし**バッチ1・チャンク 560ms に固定**。重みは int4（`MatMulNBits`、com.microsoft の独自演算子。ORT の CPU では動くが、NPU の EP は対応していない可能性が高い：未確認）。
  - mel の前処理は入っていない（preemph 0.97、正規化なし、log guard 5.96e-8）。
- `decoder.onnx`：`targets [B,U], h_in/c_in [2,B,640]` → `decoder_output [B,640,U], h_out, c_out`（LSTM）
- `joint.onnx`：`encoder_output [B,T,1024], decoder_output [B,U,640]` → `joint_output [B,T,U,13088]`（log-softmax 済み）
- silero_vad.onnx も同梱。
- カードの FLEURS ja CER は int4 ONNX 版で 15.12。元のモデルは LangID・560ms で 11.91（正規化の方法が同じかは不明）。

### Haas の ONNX 化の見通し（未確認）
- NeMo の書き出しは `encoder` と `decoder_joint` の2つに分ける（`rnnt_models.py:1095`）。`RNNTDecoderJoint` の入出力は Parakeet と同じ `input_states_1/2`。
- Haas は KDA の状態を LSTM の `(h, c)` と同じ形 `[2, B, 20480]` に詰めて持っている（`prednet.py` の docstring）。
- なので書き出しが通れば、**Parakeet と同じデコードのループがそのまま使え、違うのは状態の幅（640 か 20480 か）だけになる見込み**。代替モジュールは trace できる書き方（入力を in-place で書き換えない、値で分岐しない）にしておく。
- 前処理は Parakeet v2 と同じ構成（128 mel、per_feature 正規化、n_fft 512、hann、25ms/10ms）。ただし Haas の設定は `pad_to` を書いておらず、NeMo の既定 **16**（時間方向のフレーム数を16の倍数まで0で埋める）が効く。ONNX 版と完全に一致させるには、ここも合わせる必要がある。

## その他の確認済み事項

- NeMo 2.7.3 は macOS arm64 / Python 3.11 で依存を解決できた（175パッケージ、torch 2.10.0、triton なし。`uv pip compile` で解決だけ確認し、まだ入れていない）。
- **NeMo 2.7.3 には Nemotron 3.5 のクラス（`rnnt_bpe_models_prompt.EncDecRNNTBPEModelWithPrompt`）がない**（あるのは hybrid の prompt 版だけ）。NeMo で Nemotron を動かすには新しい NeMo（PyPI 最新は 3.0.0）が要り、Haas の `<2.8` 固定とぶつかる。
- 一方 **transformers 5.26.0（PyPI 最新）に `nemotron3_5_asr` が入っている**。Haas は transformers>=5.10 に override しているので、同じ環境に入る可能性がある（未確認）。
- 手元の道具：`llama-server` 0.9.0（Homebrew、Metal）、node v24.21.0、uv 0.12.17、Python 3.11.16（uv 管理）。
- 内蔵ディスクの空きは 17GB、`~/.cache/huggingface` がすでに 22GB ある。外付けのドライブは 350GB 空いている。

## ライセンス

| モデル | 確認したこと |
|---|---|
| Haas-ja-v1.0 | Apache-2.0（HF カード） |
| Nemotron 3.5（nvidia 本家） | **OpenMDW-1.1**。条文：無料で制限なく扱ってよい（著作権・特許・DB・営業秘密を含む）。配布するときは、契約書の写しと著作権表示・出所の表示を残す。モデルが特許や著作権を侵害していると訴えた場合は権利が消える（相手が先に訴えてきたときの応訴は除く）。出力の使い方には一切制限なし。無保証で、第三者の権利処理は利用者の責任。→ 商用利用も可。 |
| Nemotron の変換版 | **表記が本家と食い違っている**：mlx-community 版は「NVIDIA Open Model License」、onnx-community 版はメタデータが `license: mit` で、license_name が nvidia-open-model-license。 |
| Parakeet TDT 0.6B v2 | CC-BY-4.0（帰属表示が必要）。istupakov の ONNX 版も CC-BY-4.0 |
| Hy-MT2-1.8B-GGUF | Apache-2.0（LICENSE.txt の本文で確認） |
| speechbrain ECAPA voxlingua107 | Apache-2.0 |
| Silero VAD（onnx-community） | MIT |
| CAT-Translate 1.4b / 0.8b | MIT（ベースは sarashina2.2） |
| ライブラリ | fla: MIT、mlx-audio: MIT、parakeet-mlx: Apache-2.0、onnx-asr: MIT |

## ダウンロードの予定（サイズは HF のファイル一覧の値）

| モデル | 使うステップ | サイズ |
|---|---|---|
| third-intelligence/Haas-ja-v1.0（.nemo） | 1 | 1.23 GB |
| onnx-community/silero-vad model.onnx | 3 | 2.2 MB |
| mlx-community/parakeet-tdt-0.6b-v2 | 5 | 2.47 GB |
| mlx-community/nemotron-3.5-asr-streaming-0.6b（bf16 / 8bit） | 5 | 1.28 GB / 約0.72 GB |
| speechbrain/lang-id-voxlingua107-ecapa | 5 | 約 85 MB |
| tencent/Hy-MT2-1.8B-GGUF Q4_K_M | 6 | 1.13 GB |
| istupakov/parakeet-tdt-0.6b-v2-onnx（fp32 / int8） | 8 | 2.51 GB / 0.66 GB |
| onnx-community/nemotron-...-onnx-int4 | 8 | 0.79 GB |
| Haas の自前 ONNX（fp32 / int8） | 8 | 推定 2.4 GB / 0.65 GB |
| nvidia/parakeet-tdt-0.6b-v2（.nemo、nemo 実装用） | 7 | 未確認 |

合計は 13GB を超える見込み。

---

# 実装計画

## 設計の柱
1. **コアは UI から独立したライブラリ**にする（ステップ10の前提）。コアが出すのは `pending / settled / translation / metrics / status` のイベントで、形はステップ10の WebSocket プロトコルと同じにする。ターミナル表示（rich）と WebSocket サーバーは、どちらもそのイベントを受け取る側の1つ。
2. **VAD はすべての実装で Silero の ONNX 版（onnxruntime）を使う**。こうするとフレーズの切れ目が実装によらず同じになり、nemo / mlx / onnx の結果を同じ条件で比べられる。Silero は 16kHz で 512 サンプル（32ms）ずつ判定する。
3. **推論は専用スレッド1本**にする。途中結果の要求は「最新の1件だけを置く枠」に入れ、古いものは上書きして捨てる。確定の要求はキューに入れて必ず処理する。翻訳は llama-server（別プロセス）を別スレッドから HTTP で呼ぶので、ASR を止めない。
4. **ASR バックエンドは登録制**にする（`(runtime, model) → クラス`）。設定で選ばれたものだけを import してロードする（mlx が入っていない Windows でも import エラーにならない）。
5. **ONNX 用の部品は共通にする**：mel の計算（numpy）、TDT と RNNT の貪欲デコード（numpy）、Nemotron のキャッシュ持ち越しループ。Haas と Parakeet の違いは、状態の幅と語彙だけにする。
6. **別プロセスのバックエンド**：同じインターフェースを、spawn で起こした子プロセスにパイプで中継するアダプタを用意する（Nemotron を NeMo 3 で動かす場合の受け皿）。

## ファイル構成（案）
```
jaen-live/                         # 名前は仮
├─ pyproject.toml / uv.lock        # extras: nemo / mlx / onnx / ui / dev。mlx 系には sys_platform=='darwin' を付ける
├─ configs/{default,mac-mlx,mac-nemo,win-onnx}.yaml
├─ glossary/glossary.yaml          # 表記・読み・英訳（ASR と翻訳で共有する）
├─ shims/fla-torch/                # 「flash-linear-attention==0.5.2」を名乗る純 PyTorch 版（KDA だけ）
├─ src/jaen_live/
│  ├─ config.py                    # YAML と CLI 引数 → dataclass（--asr-en nemotron など）
│  ├─ core/{events,phrase,pipeline,worker}.py
│  ├─ audio/{sources,vad,segmenter}.py      # WAV を実時間で流す / sounddevice / Silero / フレーズ分割
│  ├─ asr/base.py                  # ASRBackend, ASRResult, registry
│  ├─ asr/nemo/{haas,parakeet}.py
│  ├─ asr/hf/nemotron.py           # 第1案（transformers）。だめなら asr/remote.py + 別 venv の NeMo 3
│  ├─ asr/mlx/{parakeet,nemotron}.py
│  ├─ asr/onnx/{features,transducer,haas,parakeet,nemotron}.py
│  ├─ lid/{ecapa_torch,ecapa_onnx,nemotron_tag}.py
│  ├─ glossary/{glossary,reading_match}.py  # 語彙ファイルの読み込みと、読みで照合する後処理
│  ├─ mt/{llama_server,prompts,sentences}.py
│  ├─ metrics/{jsonl,summary}.py
│  ├─ ui/terminal.py
│  ├─ server/ws.py                 # ステップ10のサイドカー
│  └─ cli.py
├─ tools/                          # 変換する側と計測（export_*、quantize、bench_reread、compare）
├─ tests/
├─ app/                            # ステップ10の Electron（main / preload / renderer / worklet）
├─ docs/
└─ research/                       # 調査用（Git 管理の外）
```

## ステップごとの段取りと終わりの条件（依頼の完了条件に、調査で分かったことを足したもの）
- **1** uv で 3.11 の環境を作る。nemo-toolkit[asr]>=2.7.3,<2.8 と Haas の override を入れ、haas-asr は --no-deps で入れる。`shims/fla-torch` を `[tool.uv.sources]` で darwin と win32 のときだけ使う（Linux は本物の fla）。
  - KDA の単体テスト：fla の `naive_recurrent_kda`（変換を足したもの）と比べる。1トークンずつ回した結果と、まとめて回した結果が一致すること。
  - そのあと CPU fp32 → MPS で文字起こし。終わりの条件は依頼どおり（参照テキストとの差分）。
- **2** `model.transcribe` を使う場合と、前処理→エンコーダ→デコードを直接呼ぶ場合の両方で t(L) を測る（呼び出しごとのオーバーヘッドの分を見るため）。
- **3〜7** 依頼どおり。
  - 3 は segmenter の規則を上の (d) のとおり移す。判定だけ Silero にする。
  - 5 の nemotron_tag は step を自前で書く。
- **8** Haas は `model.export()` を試す。通れば Parakeet と同じ decoder_joint の形になる。
  - Nemotron は、まず int4 ONNX の 560ms で回す。チャンクを変えるとき、NPU 用、量子化前の fp32 版が要るときは、自分で書き出す（NeMo 3 か transformers を使う別の環境で）。
- **9, 10** 依頼どおり。
