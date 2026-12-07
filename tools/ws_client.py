"""サイドカー（jaen-live-server）に WAV を実時間で流し、確定テキストを JSONL に書き出す（ステップ10の確認用）。

Electron のレンダラーと同じく、16 kHz mono の Int16 を 20 ms ずつバイナリで送り、最後に flush を送る。
--server を省くと、jaen-live-server を子プロセスで起動する（残りの引数はそのまま渡す）。
ターミナル版（`jaen-live --input X --settled-out Y`）と同じ確定テキストになるかを比べる用。

  uv run --extra server python tools/ws_client.py --input test.wav --settled-out ws.settled.jsonl -- --runtime onnx --lid ecapa
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

FRAME = 320  # 20 ms


class ServerError(Exception):
    pass


async def stream(url: str, audio: np.ndarray, speed: float, out: Path, events_out: Path | None) -> dict:
    from websockets.asyncio.client import connect

    settled, counts = [], {}
    events = open(events_out, "w", encoding="utf-8") if events_out else None
    async with connect(url, compression=None, max_size=None) as ws:
        ready = asyncio.Event()
        flushed = asyncio.Event()
        errors: list[str] = []

        async def receive() -> None:
            async for message in ws:
                event = json.loads(message)
                kind = event.get("type")
                counts[kind] = counts.get(kind, 0) + 1
                if events:
                    events.write(message + "\n")
                if kind == "settled":
                    settled.append(event)
                    print(f"[{event['lang']}] {event['text']}", flush=True)
                elif kind == "translation":
                    print(f"    → {event['tgt']}", flush=True)
                elif kind == "status":
                    state = event.get("state")
                    if state:
                        print(f"status: {json.dumps(event, ensure_ascii=False)}", file=sys.stderr, flush=True)
                    if state == "ready":
                        ready.set()
                    elif state == "flushed":
                        flushed.set()
                    elif state == "error":  # 待ち続けないように、どちらの待ちも抜けてから止める
                        errors.append(event.get("message", ""))
                        ready.set()
                        flushed.set()

        def check() -> None:
            if errors:
                receiver.cancel()
                raise ServerError(errors[0])

        receiver = asyncio.create_task(receive())
        await ready.wait()
        check()
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2") if audio.dtype != np.int16 else audio
        started = time.monotonic()
        for i in range(0, pcm.size, FRAME):
            await ws.send(pcm[i: i + FRAME].tobytes())
            if speed > 0:
                delay = started + (i + FRAME) / 16000 / speed - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
        await ws.send(json.dumps({"type": "flush"}))
        await flushed.wait()
        receiver.cancel()
        check()
    if events:
        events.close()
    with open(out, "w", encoding="utf-8") as f:
        for row in settled:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--settled-out", type=Path, required=True)
    ap.add_argument("--events-out", type=Path, help="受け取ったイベントを全部 JSONL で残す")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--server", help="ws://127.0.0.1:PORT（省くと起動する）")
    ap.add_argument("--server-cmd", help="起動するサーバーの実行ファイル（既定は python -m jaen_live.server。PyInstaller 版の確認用）")
    ap.add_argument("server_args", nargs="*", help="-- の後ろ：jaen-live-server に渡す引数")
    args = ap.parse_args()
    audio, rate = sf.read(args.input, dtype="int16")
    if rate != 16000 or audio.ndim != 1:
        raise SystemExit("16 kHz mono の WAV にしてください")
    process = None
    url = args.server
    if url is None:
        command = [args.server_cmd] if args.server_cmd else [sys.executable, "-m", "jaen_live.server"]
        process = subprocess.Popen([*command, *args.server_args],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        line = json.loads(process.stdout.readline())
        url = f"ws://127.0.0.1:{line['port']}"
        print(f"server: {url}", file=sys.stderr)
    try:
        try:
            counts = asyncio.run(stream(url, audio, args.speed, args.settled_out, args.events_out))
        except ServerError as e:
            raise SystemExit(f"サーバーがエラーを返した: {e}") from None
        print(json.dumps({"events": counts}), file=sys.stderr)
    finally:
        if process is not None:
            process.stdin.close()  # サーバーは標準入力が閉じたら終わる
            process.wait(timeout=60)


if __name__ == "__main__":
    main()
