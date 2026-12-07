"""llama-server（llama.cpp）の起動と、HTTP での呼び出し（Mac・Windows・Linux で同じ）。

API は llama.cpp の tools/server/README.md（インストール済みの build のコミット）で確かめた：
- POST /v1/chat/completions。OpenAI 形式に加え、llama.cpp の項目（top_k、repeat_penalty、cache_prompt、
  id_slot）を同じ本文に書ける。応答の timings に cache_n（キャッシュから使い回したトークン数）などが入る。
- GET /health は読み込み中 503、準備ができたら 200。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def default_gpu_layers() -> int:
    """Mac は Metal、NVIDIA があれば CUDA 版を想定して全層を GPU に、それ以外（Windows CPU）は 0。"""
    if sys.platform == "darwin" or shutil.which("nvidia-smi"):
        return 99
    return 0


class LlamaServer:
    def __init__(self, model: str, binary: str = "llama-server", host: str = "127.0.0.1", port: int = 8091,
                 ctx_size: int = 2048, parallel: int = 2, gpu_layers: int | str = "auto",
                 threads: int | None = None, extra_args: list[str] | None = None, log: str | None = None):
        path = shutil.which(binary) or binary
        if not Path(path).exists():
            raise FileNotFoundError(f"llama-server not found: {binary}")
        layers = default_gpu_layers() if gpu_layers == "auto" else int(gpu_layers)
        self.url = f"http://{host}:{port}"
        self.args = [path, "-m", str(model), "--host", host, "--port", str(port), "-c", str(ctx_size),
                     "-np", str(parallel), "-ngl", str(layers), *(["-t", str(threads)] if threads else []),
                     *(extra_args or [])]
        self.log = log
        self.process: subprocess.Popen | None = None

    def start(self, timeout: float = 120.0) -> None:
        out = open(self.log, "w") if self.log else subprocess.DEVNULL
        self.process = subprocess.Popen(self.args, stdout=out, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited ({self.process.returncode}); see {self.log}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=1) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.2)
        self.stop()
        raise TimeoutError("llama-server did not become ready")

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None

    @property
    def pid(self) -> int | None:
        return self.process.pid if self.process else None


class LlamaClient:
    def __init__(self, url: str, sampling: dict | None = None, max_tokens: int = 256, timeout: float = 30.0):
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self.sampling = dict(sampling or {})
        self.max_tokens = max_tokens
        self.timeout = timeout

    def chat(self, prompt: str, slot: int | None = None) -> tuple[str, dict]:
        body = {"messages": [{"role": "user", "content": prompt}], **self.sampling,
                "max_tokens": self.max_tokens, "cache_prompt": True}
        if slot is not None:
            body["id_slot"] = slot
        request = urllib.request.Request(self.url, json.dumps(body).encode("utf-8"),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as r:
            data = json.load(r)
        return data["choices"][0]["message"]["content"].strip(), data.get("timings", {})
