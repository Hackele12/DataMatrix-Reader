# Copyright (c) 2026 Alexandros Kremidas
"""
timing — Dauer der einzelnen Scan-Stufen (YOLO, zxing, Modul-Decoder, OCR, ...) für das Scan-Log.

Der Aufrufer misst einen Scan mit `with collect(StageTimes()):`; die Pipeline markiert ihre Stufen mit
`with stage("ocr"):`. Ohne laufende Messung (Benchmark, Tests) tut stage() nichts.
"""

import contextvars
import threading
import time
from contextlib import contextmanager

# Stufen im Scan-Log (Schlüssel <Stufe>_ms), in der Reihenfolge des Ablaufs
STAGES = ("yolo_wait", "yolo", "zxing", "module", "frame_wait", "ocr")

_current: contextvars.ContextVar = contextvars.ContextVar("scan_stage_times", default=None)


class StageTimes:
    """Summierte Dauer pro Stufe eines Scans (thread-sicher, auch für parallel laufende Stufen)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._done: dict[str, float] = {}
        self._running: dict[tuple[int, str], float] = {}

    def start(self, name: str) -> tuple[int, str] | None:
        key = (threading.get_ident(), name)
        with self._lock:
            if key in self._running:
                return None  # dieselbe Stufe verschachtelt: nur die äußere zählt
            self._running[key] = time.perf_counter()
        return key

    def finish(self, key: tuple[int, str]):
        with self._lock:
            started = self._running.pop(key)
            self._done[key[1]] = self._done.get(key[1], 0.0) + time.perf_counter() - started

    def snapshot_ms(self) -> dict[str, int]:
        """Millisekunden pro Stufe; eine noch laufende Stufe (Abbruch nach Zeitlimit) zählt bis jetzt."""
        now = time.perf_counter()
        with self._lock:
            totals = dict(self._done)
            for (_thread, name), started in self._running.items():
                totals[name] = totals.get(name, 0.0) + now - started
        return {name: round(seconds * 1000) for name, seconds in totals.items()}


@contextmanager
def collect(times: StageTimes):
    """Stufen, die in diesem Thread laufen, in times erfassen."""
    token = _current.set(times)
    try:
        yield times
    finally:
        _current.reset(token)


@contextmanager
def stage(name: str):
    times = _current.get()
    key = times.start(name) if times is not None else None
    try:
        yield
    finally:
        if key is not None:
            times.finish(key)
