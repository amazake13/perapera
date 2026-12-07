"""プロセスのメモリ使用量。

macOS では「物理フットプリント」（アクティビティモニタの「メモリ」と同じ値。MPS／Metal に
置いたモデルも含む）を proc_pid_rusage で読む。ru_maxrss（RSS）は GPU 側の確保を含まないので、
MPS を使うと実際より小さく出る。他の OS では RSS を使う（Windows は psutil があればそれ）。
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time


class _RusageInfoV0(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in (
            "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups",
            "ri_pageins", "ri_wired_size", "ri_resident_size", "ri_phys_footprint",
            "ri_proc_start_abstime", "ri_proc_exit_abstime")]


def current_bytes(pid: int | None = None) -> int | None:
    pid = os.getpid() if pid is None else pid
    if sys.platform == "darwin":
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        info = _RusageInfoV0()
        if libc.proc_pid_rusage(pid, 0, ctypes.byref(info)) == 0:  # RUSAGE_INFO_V0
            return int(info.ri_phys_footprint)
        return None
    try:
        import psutil

        return int(psutil.Process(pid).memory_info().rss)
    except ImportError:
        if sys.platform.startswith("linux"):
            with open(f"/proc/{pid}/statm") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        return None


class PeakMemory:
    """別スレッドで interval 秒ごとに読み、最大値を覚える。"""

    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.peak = current_bytes() or 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="peak-memory", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            value = current_bytes()
            if value is not None and value > self.peak:
                self.peak = value

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=2)
        value = current_bytes()
        if value is not None and value > self.peak:
            self.peak = value
        return round(self.peak / 1e9, 3)
