"""
SvaraPrana (स्वरप्राण) - Idempotent Background Model Initialization Coordinator
Ensures `docker compose up --build` works out-of-the-box without pre-bundled weights,
API keys, or blocking the web UI while downloading/verifying pinned models safely.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, Optional

from voice.model_registry import (
    download_and_verify_spec,
    get_approved_model_specs,
    get_kokoro_variant,
    get_model_cache_dir,
    get_whisper_model_size,
    inspect_all_models,
)


def _all_models_verified(summary: Dict[str, Any]) -> bool:
    return bool(
        summary.get("stt", {}).get("cached")
        and summary.get("stt", {}).get("checksum_verified", summary.get("stt", {}).get("cached"))
        and summary.get("stt_regional", {}).get("kn", {}).get("cached")
        and summary.get("stt_regional", {}).get("kn", {}).get("checksum_verified", summary.get("stt_regional", {}).get("kn", {}).get("cached"))
        and summary.get("stt_regional", {}).get("te", {}).get("cached")
        and summary.get("stt_regional", {}).get("te", {}).get("checksum_verified", summary.get("stt_regional", {}).get("te", {}).get("cached"))
        and summary.get("tts", {}).get("all_languages_ready")
        and summary.get("tts", {}).get("vits_rasa_13", {}).get("checksum_verified", summary.get("tts", {}).get("vits_rasa_13", {}).get("cached"))
        and summary.get("tts", {}).get("kokoro_82m", {}).get("checksum_verified", summary.get("tts", {}).get("kokoro_82m", {}).get("cached"))
    )


class ModelInitializer:
    """Single-flight idempotent model cache initializer and prewarm coordinator."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._state: str = "idle"
        self._current_model: Optional[str] = None
        self._current_repo: Optional[str] = None
        self._completed_models: int = 0
        self._total_models: int = 5
        self._percent: int = 0
        self._message: str = "Model initialization not started yet."
        self._last_error: Optional[str] = None
        self._can_retry: bool = False
        self._attempts: int = 0
        self._used_network_download: bool = False
        self._started_at_utc: Optional[str] = None
        self._finished_at_utc: Optional[str] = None
        self._init_duration_sec: Optional[float] = None
        self._prewarm_duration_sec: Optional[float] = None

    @staticmethod
    def is_auto_init_enabled() -> bool:
        return os.getenv("SVARAPRANA_AUTO_INIT_MODELS", "false").strip().lower() in ("1", "true", "yes")

    @staticmethod
    def is_prewarm_enabled() -> bool:
        return os.getenv("SVARAPRANA_PREWARM_MODELS", "false").strip().lower() in ("1", "true", "yes")

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "auto_init_enabled": self.is_auto_init_enabled(),
                "prewarm_enabled": self.is_prewarm_enabled(),
                "running": self._running,
                "ready": self._state == "ready",
                "current_model": self._current_model,
                "current_repo": self._current_repo,
                "completed_models": self._completed_models,
                "total_models": self._total_models,
                "percent": self._percent,
                "approx_download_mb": 935,
                "message": self._message,
                "last_error": self._last_error,
                "can_retry": self._can_retry,
                "attempts": self._attempts,
                "used_network_download": self._used_network_download,
                "started_at_utc": self._started_at_utc,
                "finished_at_utc": self._finished_at_utc,
                "init_duration_sec": self._init_duration_sec,
                "prewarm_duration_sec": self._prewarm_duration_sec,
            }

    def start_in_background(self, *, force_retry: bool = False) -> Dict[str, Any]:
        with self._lock:
            if self._running:
                return self._snapshot_locked()
            if self._state == "ready" and not force_retry:
                return self._snapshot_locked()
            self._running = True
            self._attempts += 1
            self._last_error = None
            self._can_retry = False
            self._state = "checking"
            self._percent = 5
            self._message = "Checking local offline speech model cache..."
            self._started_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self._finished_at_utc = None
            t = threading.Thread(target=self._run_worker, name="svaraprana-model-init", daemon=True)
            self._thread = t
            t.start()
            return self._snapshot_locked()

    def _snapshot_locked(self) -> Dict[str, Any]:
        return {
            "state": self._state,
            "auto_init_enabled": self.is_auto_init_enabled(),
            "prewarm_enabled": self.is_prewarm_enabled(),
            "running": self._running,
            "ready": self._state == "ready",
            "current_model": self._current_model,
            "current_repo": self._current_repo,
            "completed_models": self._completed_models,
            "total_models": self._total_models,
            "percent": self._percent,
            "approx_download_mb": 935,
            "message": self._message,
            "last_error": self._last_error,
            "can_retry": self._can_retry,
            "attempts": self._attempts,
            "used_network_download": self._used_network_download,
            "started_at_utc": self._started_at_utc,
            "finished_at_utc": self._finished_at_utc,
            "init_duration_sec": self._init_duration_sec,
            "prewarm_duration_sec": self._prewarm_duration_sec,
        }

    def _update(self, **kwargs: Any) -> None:
        with self._lock:
            for k, v in kwargs.items():
                setattr(self, f"_{k}", v)

    def _run_worker(self) -> None:
        t0 = time.perf_counter()
        cache_dir = get_model_cache_dir()
        specs = get_approved_model_specs()
        total = len(specs)
        self._update(total_models=total)

        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            summary = inspect_all_models(cache_dir, verify_checksums=True)
            if _all_models_verified(summary):
                self._update(
                    used_network_download=False,
                    completed_models=total,
                    percent=85,
                    current_model=None,
                    current_repo=None,
                    state="verifying",
                    message="All 5 offline speech models verified cleanly in local cache.",
                )
            else:
                self._update(used_network_download=True, state="downloading")
                manifest: Dict[str, Any] = {
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "cache_dir": str(cache_dir),
                    "whisper_model": get_whisper_model_size(),
                    "kokoro_variant": get_kokoro_variant(),
                    "models": {},
                }
                for idx, spec in enumerate(specs):
                    self._update(
                        state="downloading",
                        current_model=spec.model_id,
                        current_repo=spec.repo_id,
                        completed_models=idx,
                        percent=min(82, 10 + int((idx / max(1, total)) * 70)),
                        message=f"Initializing {spec.model_id} ({idx + 1}/{total})...",
                    )
                    manifest["models"][spec.model_id] = download_and_verify_spec(
                        spec,
                        cache_dir,
                        force=False,
                        retries=3,
                        log_fn=lambda msg: print(f"[model-init] {msg}", flush=True),
                    )
                (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                self._update(
                    state="verifying",
                    current_model=None,
                    current_repo=None,
                    completed_models=total,
                    percent=85,
                    message="Verifying downloaded model checksums...",
                )
                post = inspect_all_models(cache_dir, verify_checksums=True)
                if not _all_models_verified(post):
                    raise RuntimeError("Post-download verification reported missing or invalid model files.")

            if self.is_prewarm_enabled():
                self._update(
                    state="prewarming",
                    percent=92,
                    message="Warming local speech recognition and synthesis engines...",
                )
                from voice.providers import get_voice_router

                t_pw0 = time.perf_counter()
                get_voice_router().prewarm()
                pw_sec = round(time.perf_counter() - t_pw0, 2)
                self._update(prewarm_duration_sec=pw_sec)

            total_sec = round(time.perf_counter() - t0, 2)
            self._update(
                state="ready",
                running=False,
                current_model=None,
                current_repo=None,
                completed_models=total,
                percent=100,
                can_retry=False,
                last_error=None,
                finished_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                init_duration_sec=total_sec,
                message="All 5 local speech models verified and ready offline.",
            )
        except Exception as exc:
            err_txt = str(exc)
            total_sec = round(time.perf_counter() - t0, 2)
            print(f"[model-init][ERROR] {err_txt}", flush=True)
            self._update(
                state="error",
                running=False,
                can_retry=True,
                last_error=err_txt,
                finished_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                init_duration_sec=total_sec,
                message=f"Model setup paused due to error: {err_txt}",
            )


_INITIALIZER: Optional[ModelInitializer] = None
_INIT_LOCK = threading.Lock()


def get_model_initializer() -> ModelInitializer:
    global _INITIALIZER
    with _INIT_LOCK:
        if _INITIALIZER is None:
            _INITIALIZER = ModelInitializer()
        return _INITIALIZER
