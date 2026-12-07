#!/bin/zsh
# 配布方式の比較（step10_report.md）：キャッシュが空の状態から uv で環境を作る時間と大きさを測る。
#   tools/dist/measure_uv.sh OUT_DIR
set -e
D=${1:?出力フォルダを指定してください}
D=${D:A}
rm -rf $D; mkdir -p $D
export UV_CACHE_DIR=$D/cache UV_PYTHON_INSTALL_DIR=$D/python UV_PROJECT_ENVIRONMENT=$D/venv
cd ${0:A:h}/../..
start=$(date +%s)
uv sync --locked --no-dev --extra onnx --extra server --python 3.11 --managed-python > $D/sync.log 2>&1
echo "uv sync (cold cache): $(( $(date +%s) - start )) s"
du -sh $D/venv $D/python $D/cache | sed 's/^/  /'
for i in 1 2; do
  /usr/bin/time -p $D/venv/bin/python -c "import jaen_live.server.ws, jaen_live.core.app, onnxruntime, sentencepiece, tokenizers, fugashi, scipy.signal, sounddevice" 2>&1 | grep real | sed "s/^/  import #$i: /"
done
