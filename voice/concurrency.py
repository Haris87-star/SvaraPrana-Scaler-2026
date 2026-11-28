"""
SvaraPrana (स्वरप्राण) - Bounded Inference Concurrency Gate
Prevents CPU/RAM spikes under strict container memory limits (2 GiB) by bounding
concurrent active heavy ASR/TTS runs and waiting queue depth cleanly.
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict


class InferenceBusyError(RuntimeError):
    """Raised when the bounded inference queue is saturated or wait timeout expires."""

    def __init__(self, message: str = "Voice inference queue is busy; please retry shortly.", wait_ms: float = 0.0) -> None:
        super().__init__(message)
        self.wait_ms = wait_ms


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.getenv(name, "").strip()
    if raw.isdigit():
        return max(lo, min(hi, int(raw)))
    return default


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.getenv(name, "").strip()
    try:
        val = float(raw)
        if lo <= val <= hi:
            return val
    except ValueError:
        pass
    return default


class BoundedInferenceCoordinator:
    """Thread-safe bounded semaphore + bounded wait queue for CPU inference."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = 0
        self._waiting = 0
        self._completed = 0
        self._rejected_busy = 0
        self._max_seen_active = 0
        self._max_seen_waiting = 0
        self._last_wait_ms = 0.0
        self._cond = threading.Condition(self._lock)

    @property
    def max_concurrent(self) -> int:
        return _env_int("SVARAPRANA_MAX_CONCURRENT_INFERENCE", 1, 1, 4)

    @property
    def max_waiting(self) -> int:
        return _env_int("SVARAPRANA_MAX_INFERENCE_QUEUE", 6, 1, 32)

    @property
    def wait_timeout_sec(self) -> float:
        return _env_float("SVARAPRANA_INFERENCE_TIMEOUT_SEC", 30.0, 1.0, 120.0)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "max_concurrent": self.max_concurrent,
                "max_waiting_queue": self.max_waiting,
                "wait_timeout_sec": self.wait_timeout_sec,
                "active": self._active,
                "waiting": self._waiting,
                "completed_total": self._completed,
                "rejected_busy_total": self._rejected_busy,
                "peak_active": self._max_seen_active,
                "peak_waiting": self._max_seen_waiting,
                "last_queue_wait_ms": self._last_wait_ms,
            }

    @contextmanager
    def acquire(self, task_name: str = "voice_inference"):
        t0 = time.perf_counter()
        acquired = False
        max_conc = self.max_concurrent
        max_q = self.max_waiting
        timeout_s = self.wait_timeout_sec

        with self._cond:
            if self._active >= max_conc and self._waiting >= max_q:
                self._rejected_busy += 1
                raise InferenceBusyError(
                    f"Voice engine busy ({self._active} active, {self._waiting} queued for {task_name}). Please retry shortly.",
                    wait_ms=0.0,
                )
            if self._active >= max_conc:
                self._waiting += 1
                self._max_seen_waiting = max(self._max_seen_waiting, self._waiting)
                try:
                    deadline = time.monotonic() + timeout_s
                    while self._active >= max_conc:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            self._rejected_busy += 1
                            wait_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                            raise InferenceBusyError(
                                f"Timed out waiting for voice engine slot after {timeout_s:.1f}s.",
                                wait_ms=wait_ms,
                            )
                        self._cond.wait(timeout=rem)
                finally:
                    self._waiting -= 1
            self._active += 1
            self._max_seen_active = max(self._max_seen_active, self._active)
            self._last_wait_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            acquired = True

        try:
            yield {"queue_wait_ms": self._last_wait_ms}
        finally:
            if acquired:
                with self._cond:
                    self._active = max(0, self._active - 1)
                    self._completed += 1
                    self._cond.notify(1)


_DEFAULT_COORDINATOR: BoundedInferenceCoordinator | None = None
_COORD_INIT_LOCK = threading.Lock()


def get_inference_coordinator() -> BoundedInferenceCoordinator:
    global _DEFAULT_COORDINATOR
    with _COORD_INIT_LOCK:
        if _DEFAULT_COORDINATOR is None:
            _DEFAULT_COORDINATOR = BoundedInferenceCoordinator()
        return _DEFAULT_COORDINATOR
