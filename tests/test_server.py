"""サイドカー（jaen_live.server.ws）のやりとりを、偽のコアで確かめる（モデルは読まない）。"""

import asyncio
import json
import types

import numpy as np
import pytest

pytest.importorskip("websockets")

from jaen_live import config as cfg  # noqa: E402
from jaen_live.core.events import Settled  # noqa: E402
from jaen_live.server import ws  # noqa: E402


class FakePipeline:
    def __init__(self, sinks):
        self.sinks = sinks
        self.fed: list[np.ndarray] = []
        self.glossary = None
        self.phrase_count = 0

    def feed(self, frame):
        self.fed.append(frame)

    def finish(self):
        if self.fed:
            self.phrase_count += 1
            event = Settled(0, "ja", f"{sum(f.size for f in self.fed)} samples")
            for sink in self.sinks:
                sink(event)
            self.fed.clear()


def fake_build(config, sinks):
    pipeline = FakePipeline(sinks)
    worker = types.SimpleNamespace(dropped=0)
    return types.SimpleNamespace(pipeline=pipeline, worker=worker, asr={config["lang"]: None}, close=lambda: None)


async def session(monkeypatch, script):
    import jaen_live.core.app as app

    monkeypatch.setattr(app, "build", fake_build)
    config = cfg.load(types.SimpleNamespace(set=[], config=None))
    server = ws.Server(config)
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    server.loop = asyncio.get_running_loop()
    server.outbox = asyncio.Queue()
    async with serve(server._handle, "127.0.0.1", 0, compression=None) as s:
        sender = asyncio.create_task(server._send_loop())
        server.engine.start()
        port = s.sockets[0].getsockname()[1]
        async with connect(f"ws://127.0.0.1:{port}") as client:
            received = []

            async def until(predicate):
                while True:
                    event = json.loads(await asyncio.wait_for(client.recv(), 10))
                    received.append(event)
                    if predicate(event):
                        return event

            await script(client, until)
        await asyncio.to_thread(server.engine.stop)
        sender.cancel()
    return received


def test_audio_flush_glossary_and_config(monkeypatch):
    async def script(client, until):
        await until(lambda e: e.get("state") == "ready")
        await client.send(np.arange(320, dtype="<i2").tobytes())
        await client.send(np.arange(320, dtype="<i2").tobytes())
        await client.send(json.dumps({"type": "flush"}))
        settled = await until(lambda e: e["type"] == "settled")
        assert settled["text"] == "640 samples"
        flushed = await until(lambda e: e.get("state") == "flushed")
        # 入力の様子（文字が出ないときの手がかり）：0..319 の Int16 が2回。最大 319/32768
        assert flushed["input_seconds"] == 0.04
        assert flushed["input_peak_dbfs"] == round(20 * np.log10(319 / 32768), 1)
        assert flushed["phrases"] == 1 and flushed["settled"] == 1
        await client.send(json.dumps({"type": "flush"}))
        empty = await until(lambda e: e.get("state") == "flushed")
        assert empty["input_seconds"] == 0 and empty["input_peak_dbfs"] is None and empty["phrases"] == 0
        await client.send(json.dumps({"type": "glossary", "terms": [{"ja": "シントラ", "en": "Sintra"}]}))
        assert (await until(lambda e: e.get("state") == "glossary"))["terms"] == 1
        await client.send(json.dumps({"type": "config", "set": {"lang": "en"}}))
        config = await until(lambda e: e["type"] == "config" and e["config"]["lang"] == "en")
        assert config["config"]["lang"] == "en"
        ready = await until(lambda e: e.get("state") == "ready")
        assert ready["languages"] == ["en"]

    received = asyncio.run(session(monkeypatch, script))
    assert received[0]["type"] == "config"


def test_config_that_cannot_work_is_rejected_before_unloading(monkeypatch):
    async def script(client, until):
        await until(lambda e: e.get("state") == "ready")
        await client.send(json.dumps({"type": "config", "set": {"asr.en": "nemotron", "pending.source": "nemotron_native"}}))
        error = await until(lambda e: e.get("state") == "error")
        assert "nemotron_native" in error["message"] and "設定は変えていません" in error["message"]
        config = await until(lambda e: e["type"] == "config")
        assert config["config"]["pending"]["source"] == "reread" and config["config"]["asr"]["en"] == "parakeet"
        await client.send(np.arange(320, dtype="<i2").tobytes())
        await client.send(json.dumps({"type": "flush"}))
        assert (await until(lambda e: e["type"] == "settled"))["text"] == "320 samples"  # 前のモデルのまま動いている

    received = asyncio.run(session(monkeypatch, script))
    states = [e.get("state") for e in received if e["type"] == "status"]
    # 最初の読み込みは、つないだ時期によって見えたり見えなかったりする（Windows の CI では見えた）
    assert "loading" not in states[states.index("ready"):]  # 読み直していない


def test_check_config_for_nemotron_native():
    from jaen_live.core.app import check_config

    config = cfg.load(types.SimpleNamespace(set=[], config=None))
    config["lid"] = "ecapa"
    config["pending"]["source"] = "nemotron_native"
    config["asr"]["en"] = "nemotron"
    with pytest.raises(ValueError, match="nemotron_native"):
        check_config(config)
    config["asr"]["ja"] = "nemotron"
    with pytest.raises(ValueError, match="native"):
        check_config(config)  # モードが reread のまま
    config["asr"]["nemotron"]["mode"] = "native"
    check_config(config)


def test_audio_is_scaled_like_soundfile(monkeypatch):
    """Int16 → float32 は soundfile の読み方（/32768）と同じにする（ターミナル版と同じ確定になるように）。"""
    import threading

    import jaen_live.core.app as app

    fed, ready = [], threading.Event()

    def build(config, sinks):
        core = fake_build(config, sinks)
        core.pipeline.feed = fed.append
        return core

    monkeypatch.setattr(app, "build", build)
    engine = ws.Engine(cfg.load(types.SimpleNamespace(set=[], config=None)),
                       lambda e: ready.set() if getattr(e, "values", {}).get("state") == "ready" else None)
    engine.start()
    assert ready.wait(10)
    engine.put_audio(np.array([-32768, -1, 0, 1, 32767], dtype="<i2").tobytes())
    engine.stop()
    expected = np.array([-32768, -1, 0, 1, 32767], dtype=np.float32) / 32768
    assert np.array_equal(fed[0], expected)
