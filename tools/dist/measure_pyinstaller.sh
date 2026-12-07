#!/bin/zsh
# 配布方式の比較（step10_report.md）：measure_uv.sh で作った環境に PyInstaller を足し、サイドカーを1フォルダにまとめる。
#   tools/dist/measure_pyinstaller.sh OUT_DIR   （先に measure_uv.sh OUT_DIR を実行しておく）
set -e
D=${1:?出力フォルダを指定してください}
D=${D:A}
P=$D/pyinstaller
rm -rf $P; mkdir -p $P
UV_CACHE_DIR=$D/cache uv pip install --python $D/venv/bin/python pyinstaller > $P/install.log 2>&1
printf 'from jaen_live.server.ws import main\n\nmain()\n' > $P/entry.py
start=$(date +%s)
cd $P
# jaen_live はバックエンドを importlib で読むので --collect-submodules が要る
$D/venv/bin/pyinstaller --noconfirm --onedir --name jaen-live-server \
  --collect-submodules jaen_live --collect-data jaen_live --collect-data unidic_lite \
  --collect-binaries onnxruntime --collect-data _sounddevice_data \
  --collect-binaries _soundfile_data --collect-data _soundfile_data \
  entry.py > $P/build.log 2>&1
echo "pyinstaller build: $(( $(date +%s) - start )) s"
du -sh $P/dist/jaen-live-server | sed 's/^/  /'
echo "確かめる: uv run --extra server python tools/ws_client.py --input tests/assets/en_short.wav --settled-out out.jsonl --server-cmd $P/dist/jaen-live-server/jaen-live-server -- --runtime onnx --lid none --lang en --quantization int8"
