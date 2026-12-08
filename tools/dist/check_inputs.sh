#!/usr/bin/env bash
# 入れたアプリで、入力（WAV・マイク・システム音声）× 量子化（INT8・fp32）を流し、確定と訳が出るかを見る（CI の Windows 用）。
# マイクとシステム音声は疑似（app/src/main/e2e.ts）で、OS の録音と許可は通らない。どれかが落ちても残りは流し、最後にまとめて判定する。
#   bash tools/dist/check_inputs.sh <アプリの exe> <モデルのフォルダ（Windows の形）> <出力のフォルダ（リポジトリからの相対）>
set -u
APP=$1
MODELS=$2
OUT=$3
mkdir -p "$OUT"
status=0
for quant in int8 fp32; do
  for source in wav mic system; do
    name=$source-$quant
    # 設定の画面で変えたときと同じ overrides（fp32 は quantization を null に）
    settings=$(python -c "import json,sys; q=None if sys.argv[2]=='fp32' else 'int8'; print(json.dumps({'translate': True, 'modelsDir': sys.argv[1], 'overrides': {'onnx.haas.quantization': q, 'onnx.parakeet.quantization': q}}))" "$MODELS" "$quant")
    echo "== $name"
    (cd app && JAEN_LIVE_E2E_APP="$APP" JAEN_LIVE_E2E_SOURCE=$source JAEN_LIVE_SHOT_SETTINGS="$settings" JAEN_LIVE_E2E_TIMEOUT=300 \
      node scripts/e2e.mjs ../tests/assets/en_short.wav "../$OUT/$name.jsonl" > "../$OUT/$name.log" 2>&1) || { echo "e2e exit $? ($name)"; status=1; }
    grep -a -E '読み込み：|準備完了：|区切り：|入力を開けません|e2e:|rror' "$OUT/$name.log" | cut -c1-200 | tail -6
    if [ -s "$OUT/$name.jsonl" ]; then
      uv run --no-sync python tools/check_short_wav.py "$OUT/$name.jsonl" tests/assets/en_short.json --max-wer 25 || status=1
      echo "translations: $(wc -l < "$OUT/$name.translations.jsonl")"
    fi
  done
done
exit $status
