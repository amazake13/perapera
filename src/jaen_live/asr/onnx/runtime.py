"""onnxruntime のセッションを作る共通処理。

device: cpu（既定）/ cuda（Linux + NVIDIA。onnxruntime-gpu が要る）/ dml（Windows の DirectML）/
coreml（Mac）。指定したプロバイダが入っていなければ CPU にする。NPU（QNN、OpenVINO など）も
ここに足せばよい（未確認）。
"""

from __future__ import annotations

import onnxruntime as ort

PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "dml": ["DmlExecutionProvider", "CPUExecutionProvider"],
    "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
}


def providers_for(device: str) -> list[str]:
    if device in ("mps", "auto"):  # 設定の device は nemo と共通。mps は ONNX では CPU で動かす
        device = "cpu"
    wanted = PROVIDERS.get(device)
    if wanted is None:
        raise ValueError(f"unknown onnx device {device!r} (known: {', '.join(PROVIDERS)})")
    available = set(ort.get_available_providers())
    return [p for p in wanted if p in available] or ["CPUExecutionProvider"]


def session(path, device: str = "cpu", threads: int | None = None) -> ort.InferenceSession:
    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=providers_for(device))
