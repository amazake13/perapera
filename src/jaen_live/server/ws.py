"""Electron から使う WebSocket サーバー（ステップ10のサイドカー）。

起動すると空いているポート（--port 0）で待ち受け、標準出力に1行 {"type": "listening", "port": N} を出す。
メインプロセスはこの行でポートを知る。標準入力が閉じたら終わる（親が落ちたときにも残らないように。
シグナルは Windows にないので使わない）。クライアントは1つだけで、新しい接続が来たら古い接続を閉じる。

クライアント → サーバー
- バイナリ：16 kHz mono の Int16（リトルエンディアン）。長さは自由（20 ms = 640 バイトを想定）
- {"type": "config", "set": {"lid": "ecapa", "asr.ja": "haas", ...}}：設定を変えてモデルを読み直す
- {"type": "glossary", "terms": [{"ja", "en", "reading"}], "alpha": 1.0}：用語集を差し替える（読み直しなし）
- {"type": "flush"}：入力の区切り（WAV を流し終えたときなど）。残りを確定し、訳し終えたら status flushed を返す
- {"type": "get_config"}：いまの設定を返す
サーバー → クライアント
- core/events.py のイベント（pending / settled / translation / metrics / status）
- {"type": "status", "state": "loading" | "ready" | "flushed" | "glossary" | "error", ...}
- {"type": "config", "config": {...}}
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
import math
import queue
import sys
import threading
import time
from typing import Any

import numpy as np

from jaen_live import config as cfg
from jaen_live.core.events import Event, Settled, Status

log = logging.getLogger("jaen_live.server")


def _dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


class InputStats:
    """flush（入力の区切り）ごとの入力の様子。文字が出ないときに、音が届いているか・声として拾えたかを見分ける。"""

    def __init__(self, phrases: int = 0):
        self.samples = 0
        self.peak = 0.0
        self.sumsq = 0.0
        self.phrases0 = phrases
        self.settled = 0

    def add(self, audio: np.ndarray) -> None:
        if audio.size:
            self.samples += audio.size
            self.peak = max(self.peak, float(np.abs(audio).max()))
            self.sumsq += float(np.dot(audio, audio))

    def summary(self, phrases: int) -> dict:
        def dbfs(x: float) -> float | None:
            return round(20 * math.log10(x), 1) if x > 0 else None

        return {"input_seconds": round(self.samples / 16000, 2), "input_peak_dbfs": dbfs(self.peak),
                "input_rms_dbfs": dbfs(math.sqrt(self.sumsq / self.samples)) if self.samples else None,
                "phrases": phrases - self.phrases0, "settled": self.settled}


class Engine:
    """コアを1本のスレッドで動かす。音声もコマンドも同じキューで順に処理する。"""

    def __init__(self, config: dict, emit):
        self.config = config
        self.emit = emit  # Event か dict を受け取る（どのスレッドからでも呼ばれる）
        self.core = None
        self.translator = None
        self.mt_server = None
        self.glossary = None  # クライアントから受け取った用語集（Glossary）
        self.input = InputStats()
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def put_audio(self, pcm: bytes) -> None:
        if self.core is not None:  # 読み込み中の音声は捨てる（溜めると、そのぶんの遅れが残る）
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            self._queue.put(("audio", audio))

    def command(self, kind: str, payload: Any = None) -> None:
        self._queue.put((kind, payload))

    def stop(self, timeout: float = 30.0) -> None:
        self._queue.put(("stop", None))
        self._thread.join(timeout)

    # -- engine thread ------------------------------------------------------------

    def _run(self) -> None:
        self._safe(self._load)
        handlers = {"flush": self._flush, "config": self._reconfigure, "glossary": self._set_glossary}
        while True:
            kind, payload = self._queue.get()
            if kind == "stop":
                break
            if kind == "audio":
                if self.core is not None:
                    self.input.add(payload)
                    self._safe(self.core.pipeline.feed, payload)
                continue
            self._safe(handlers[kind], payload)
        self._safe(self._unload)

    def _safe(self, fn, *args) -> None:
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001  落ちずにクライアントへ伝える
            log.exception("engine error")
            self.emit(Status({"state": "error", "message": f"{type(e).__name__}: {e}"}))

    def _load(self) -> None:
        from jaen_live.core.app import build, make_glossary, make_translator
        from jaen_live.metrics.memory import current_bytes

        c = self.config
        quantization = ({name: c["onnx"][name]["quantization"] for name in ("haas", "parakeet")}
                        if c["runtime"] == "onnx" else None)
        self.emit(Status({"state": "loading", "runtime": c["runtime"], "lid": c["lid"],
                          "asr": {"ja": c["asr"]["ja"], "en": c["asr"]["en"]}, "quantization": quantization,
                          "mt": c["mt"]["enabled"]}))
        started = time.monotonic()
        sinks = [self._sink]
        if c["mt"]["enabled"]:
            self.translator, self.mt_server = make_translator(c, [self.emit])
            if self.glossary is not None:
                self.translator.glossary = self.glossary
            sinks.append(lambda event: self.translator and self.translator(event))
        core = build(c, sinks)
        if self.glossary is not None:
            core.pipeline.glossary = make_glossary(c, self.glossary)
        if self.mt_server:
            try:
                self.mt_server.start()
            except Exception as e:  # noqa: BLE001  訳せなくても字幕（原文）は出す
                log.exception("translation engine failed to start")
                self.emit(Status({"message": f"翻訳なしで続けます：{type(e).__name__}: {e}"}))
                self.translator = self.mt_server = None
        if self.translator:
            self.translator.start()
        self.core = core
        self.input = InputStats(core.pipeline.phrase_count)
        self.emit(Status({"state": "ready", "load_seconds": round(time.monotonic() - started, 2),
                          "memory_gb": round((current_bytes() or 0) / 1e9, 3), "languages": list(core.asr)}))

    def _unload(self) -> None:
        core, self.core = self.core, None
        if core is not None:
            core.pipeline.finish()
        if self.translator is not None:
            self.translator.close()
            self.translator = None
        if self.mt_server is not None:
            self.mt_server.stop()
            self.mt_server = None
        if core is not None:
            core.close()

    def _flush(self, _payload=None) -> None:
        if self.core is None:
            return
        self.core.pipeline.finish()
        if self.translator is not None:
            self.translator.flush()
        phrases = self.core.pipeline.phrase_count
        self.emit(Status({"state": "flushed", "dropped_pending": self.core.worker.dropped, **self.input.summary(phrases)}))
        self.input = InputStats(phrases)

    def _sink(self, event) -> None:
        if isinstance(event, Settled) and event.text:
            self.input.settled += 1
        self.emit(event)

    def _reconfigure(self, changes: dict | None) -> None:
        from jaen_live.core.app import check_config

        old = self.config
        new = copy.deepcopy(old)
        for key, value in (changes or {}).items():
            cfg.set_path(new, key, value)
        try:
            check_config(new)
        except ValueError as e:
            # いまのモデルのまま続ける。設定が変わらなかったことを config で伝える（アプリは保存した設定から外す）
            self.emit(Status({"state": "error", "message": f"{e}（設定は変えていません）"}))
            self.emit({"type": "config", "config": old})
            return
        self._unload()
        self.config = new
        self.emit({"type": "config", "config": new})
        try:
            self._load()
        except Exception as e:  # noqa: BLE001  モデルのファイルがないときなど：前の設定に戻す
            log.exception("reconfigure failed")
            self.emit(Status({"state": "error", "message": f"{type(e).__name__}: {e}（前の設定に戻します）"}))
            self._unload()
            self.config = old
            self.emit({"type": "config", "config": old})
            self._load()

    def _set_glossary(self, data: dict) -> None:
        from jaen_live.core.app import make_glossary
        from jaen_live.glossary.glossary import Glossary

        glossary = Glossary.from_dict(data)
        self.glossary = glossary
        if self.core is not None:
            self.core.pipeline.glossary = make_glossary(self.config, glossary)
        if self.translator is not None:
            self.translator.glossary = glossary
        self.emit(Status({"state": "glossary", "terms": len(glossary)}))


class Server:
    def __init__(self, config: dict):
        self.engine = Engine(config, self.emit)
        self.client = None
        self.last_status: str | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.outbox: asyncio.Queue[str] | None = None

    def emit(self, event: Event | dict) -> None:
        """どのスレッドからでも呼べる。いまのクライアントに送る（いなければ捨てる）。"""
        data = _dumps(event) if isinstance(event, dict) else event.to_json()
        if isinstance(event, Status) and "state" in event.values:
            self.last_status = data
        self.loop.call_soon_threadsafe(self.outbox.put_nowait, data)

    async def _send_loop(self) -> None:
        from websockets.exceptions import ConnectionClosed

        while True:
            data = await self.outbox.get()
            client = self.client
            if client is not None:
                try:
                    await client.send(data)
                except ConnectionClosed:
                    pass

    async def _handle(self, ws) -> None:
        from websockets.exceptions import ConnectionClosed

        previous, self.client = self.client, ws
        if previous is not None:
            await previous.close(1000, "replaced by a new client")
        await ws.send(_dumps({"type": "config", "config": self.engine.config}))
        if self.last_status:
            await ws.send(self.last_status)
        try:
            async for message in ws:
                if isinstance(message, bytes):
                    self.engine.put_audio(message)
                    continue
                request = json.loads(message)
                kind = request.get("type")
                if kind == "config":
                    self.engine.command("config", request.get("set") or {})
                elif kind == "glossary":
                    self.engine.command("glossary", request)
                elif kind == "flush":
                    self.engine.command("flush")
                elif kind == "get_config":
                    await ws.send(_dumps({"type": "config", "config": self.engine.config}))
                else:
                    await ws.send(_dumps({"type": "status", "state": "error",
                                          "message": f"unknown message type {kind!r}"}))
        except ConnectionClosed:
            pass
        finally:
            if self.client is ws:
                self.client = None

    async def run(self, host: str, port: int) -> int:
        from websockets.asyncio.server import serve

        self.loop = asyncio.get_running_loop()
        self.outbox = asyncio.Queue()
        stop = asyncio.Event()

        def watch_stdin() -> None:
            try:
                while sys.stdin.read(4096):
                    pass
            except (OSError, ValueError):
                pass
            self.loop.call_soon_threadsafe(stop.set)

        # 音声のフレームは小さく数が多いので、圧縮はしない（CPU と遅れが増えるだけ）
        async with serve(self._handle, host, port, compression=None, max_size=8 * 1024 * 1024) as server:
            bound = server.sockets[0].getsockname()[1]
            print(_dumps({"type": "listening", "host": host, "port": bound}), flush=True)
            sender = asyncio.create_task(self._send_loop())
            self.engine.start()
            if sys.stdin is not None and not sys.stdin.isatty():
                threading.Thread(target=watch_stdin, name="stdin-watch", daemon=True).start()
            await stop.wait()
            log.info("stdin closed; shutting down")
            await asyncio.to_thread(self.engine.stop)
            sender.cancel()
        return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="jaen-live-server", description=__doc__.splitlines()[0])
    cfg.add_arguments(ap)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0, help="0 なら空いているポートを選ぶ")
    ap.add_argument("--print-llama-command", action="store_true",
                    help="llama-server の起動コマンドを JSON（argv、url）で出して終わる。Electron のメインプロセスが"
                         "自分で起動・監視するときに、ターミナル版と同じ引数を使うため。翻訳の engine が onnx の"
                         "ときは {\"engine\": \"onnx\"} を出す（サイドカーの中で訳すので llama-server は要らない）")
    ap.add_argument("--print-paths", action="store_true", help="モデルのフォルダなどを JSON で出して終わる")
    args = ap.parse_args(argv)
    config = cfg.load(args)
    if args.print_paths:
        print(_dumps({"models_dir": config["models_dir"]}))
        return 0
    if args.print_llama_command:
        if config["mt"]["engine"] == "onnx":
            from jaen_live.core.app import onnx_mt_path

            print(_dumps({"engine": "onnx", "model": str(onnx_mt_path(config))}))
            return 0
        from jaen_live.mt.llama_server import LlamaServer

        server = LlamaServer(**config["mt"]["server"])
        print(_dumps({"argv": server.args, "url": server.url}))
        return 0
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(name)s: %(message)s")
    return asyncio.run(Server(config).run(args.host, args.port))
