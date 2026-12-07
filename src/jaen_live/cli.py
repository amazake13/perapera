"""ターミナル版：`jaen-live --input test.wav`（WAV を実時間で流す）か `jaen-live --mic`。"""

from __future__ import annotations

import argparse
import json
import sys
import time

from jaen_live import config as cfg


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # Windows でファイルやパイプに出すと既定がロケールの符号化（cp1252 / cp932）になり、日本語で落ちる
        if stream is not None and hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="jaen-live", description=__doc__)
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--input", help="WAV などの音声ファイル（実時間で流す）")
    source.add_argument("--mic", nargs="?", const="", metavar="DEVICE",
                        help="マイク（番号か名前。省略すると既定のデバイス）")
    source.add_argument("--list-devices", action="store_true", help="入力デバイスを一覧する")
    ap.add_argument("--speed", type=float, default=1.0, help="WAV を流す速さ（0 なら待たない）")
    ap.add_argument("--plain", action="store_true", help="確定した行だけを順に出す（rich の Live を使わない）")
    ap.add_argument("--settled-out", help="確定テキストを JSONL で書き出す（比較用）")
    cfg.add_arguments(ap)
    args = ap.parse_args(argv)

    if args.list_devices:
        import sounddevice as sd

        from jaen_live.audio.sources import list_input_devices, resolve_input_device

        for d in list_input_devices():
            print(f"{d['index']:3}  {d['name']}  ({d['hostapi']}, {d['default_samplerate']:.0f} Hz)")
        default = resolve_input_device(None)
        print(f"--mic だけのとき: {sd.query_devices(default, 'input')['name']}")
        return 0
    if args.input is None and args.mic is None:
        ap.error("--input か --mic を指定してください")

    config = cfg.load(args)

    from jaen_live.audio.sources import MicSource, WavSource
    from jaen_live.core.app import build
    from jaen_live.core.events import Settled
    from jaen_live.metrics.jsonl import JsonlLog
    from jaen_live.metrics.memory import PeakMemory
    from jaen_live.ui.terminal import TerminalView

    view = TerminalView(live=False if args.plain else None)
    log = JsonlLog(config.get("metrics"))
    settled: list[dict] = []

    def collect(event):
        if isinstance(event, Settled):
            settled.append(event.to_dict())

    view.console.print(f"[dim]loading: runtime={config['runtime']} asr.ja={config['asr']['ja']} "
                       f"pending={config['pending']['source']} vad={config['vad']['kind']}[/dim]")
    memory = PeakMemory()
    started = time.monotonic()
    sinks = [view, log, collect]
    translator = server = None
    if config["mt"]["enabled"]:
        from jaen_live.core.app import make_translator

        translator, server = make_translator(config, [view, log])
        sinks.append(translator)
    core = build(config, sinks)
    if server:
        server.start()
    if translator:
        translator.start()
    view.console.print(f"[dim]loaded in {time.monotonic() - started:.1f}s[/dim]")

    if args.input:
        frames = WavSource(args.input, speed=args.speed)
    else:
        device = None if args.mic == "" else (int(args.mic) if args.mic.isdigit() else args.mic)
        frames = MicSource(device)
    try:
        with view:
            try:
                for frame in frames:
                    core.pipeline.feed(frame)
            except KeyboardInterrupt:
                pass
            core.pipeline.finish()
            if translator:
                translator.close()
    finally:
        extra = {"dropped_pending": core.worker.dropped, "peak_memory_gb": memory.stop()}
        if translator:
            extra["translation"] = log.summary("translation")
        if server:
            from jaen_live.metrics.memory import current_bytes

            if server.pid is not None:
                extra["mt_server_memory_gb"] = round((current_bytes(server.pid) or 0) / 1e9, 3)
            server.stop()
        summary = log.close({**extra, "config": config})
        core.close()
    if args.settled_out:
        with open(args.settled_out, "w", encoding="utf-8") as f:
            for row in settled:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
