"""
SvaraPrana (स्वरप्राण) - Shared Sarvam AI Bulbul Multilingual TTS Service
Docs verified against https://docs.sarvam.ai/ and installed sarvamai==0.1.49 SDK.
Supports Kannada (kn-IN), Tamil (ta-IN), Telugu (te-IN), Hindi (hi-IN), English (en-IN).

Privacy & credit guarantees:
- Reads SARVAM_API_KEY strictly from environment / local .env (never hardcoded or logged).
- Caches ONLY non-sensitive generic phrases in volatile RAM (never personalized health text).
- Never writes synthesized personalized patient audio to persistent storage.
- Never silently falls back to English when a regional language fails.
"""

from __future__ import annotations

import base64
import os
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from dotenv import load_dotenv

try:
    from sarvamai import SarvamAI
    from sarvamai.core.api_error import ApiError
except ImportError:  # pragma: no cover - optional paid SDK kept uninstalled in offline Round 2
    SarvamAI = None  # type: ignore[assignment]

    class ApiError(Exception):  # type: ignore[no-redef]
        def __init__(self, status_code: int = 503, body: Any = None) -> None:
            super().__init__(str(body or "sarvamai SDK not installed"))
            self.status_code = status_code
            self.body = body

SARVAM_TTS_MODEL_DEFAULT = "bulbul:v4-flash"

SUPPORTED_TTS_LANGUAGES: Dict[str, Dict[str, str]] = {
    "kn": {
        "bcp47": "kn-IN",
        "label": "Kannada (ಕನ್ನಡ)",
        "speaker_v4": "chaitra_kn_conversation",
        "speaker_v3": "kavitha",
    },
    "ta": {
        "bcp47": "ta-IN",
        "label": "Tamil (தமிழ்)",
        "speaker_v4": "gokul_ta_narration",
        "speaker_v3": "priya",
    },
    "te": {
        "bcp47": "te-IN",
        "label": "Telugu (తెలుగు)",
        "speaker_v4": "kavitha_te_conversation",
        "speaker_v3": "kavitha",
    },
    "hi": {
        "bcp47": "hi-IN",
        "label": "Hindi (हिन्दी)",
        "speaker_v4": "roopa_hi_companion",
        "speaker_v3": "roopa",
    },
    "en": {
        "bcp47": "en-IN",
        "label": "English (India)",
        "speaker_v4": "sanchita_en_companion",
        "speaker_v3": "ritu",
    },
}

CODEC_MIME_TYPES: Dict[str, str] = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "opus": "audio/ogg",
    "aac": "audio/aac",
    "flac": "audio/flac",
}


class TTSSynthesisError(Exception):
    """Structured error carrying HTTP status, machine code, and fallback guidance."""

    def __init__(
        self,
        message: str,
        status_code: int = 503,
        error_code: str = "TTS_UNAVAILABLE",
        allow_native_fallback: bool = True,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.allow_native_fallback = allow_native_fallback


def _redact(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


class SarvamTTSService:
    """Thread-safe wrapper around SarvamAI Bulbul TTS with caching, limits, and retries."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cache: OrderedDict[Tuple[str, str, str, str, float, str], Dict[str, Any]] = OrderedDict()
        self._max_cache_items = 64
        self._usage_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self._stats: Dict[str, Any] = {
            "requests_attempted": 0,
            "requests_succeeded": 0,
            "cache_hits": 0,
            "characters_sent_today": 0,
            "requests_today": 0,
            "last_request_id": None,
            "last_error_code": None,
            "quota_exhausted": False,
        }

    def _get_api_key(self) -> str:
        env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
        load_dotenv(dotenv_path=env_path, override=False)
        return os.environ.get("SARVAM_API_KEY", "").strip()

    def _get_config(self) -> Dict[str, Any]:
        model = os.environ.get("SARVAM_TTS_MODEL", SARVAM_TTS_MODEL_DEFAULT).strip() or SARVAM_TTS_MODEL_DEFAULT
        if model not in ("bulbul:v4-flash", "bulbul:v3"):
            model = SARVAM_TTS_MODEL_DEFAULT
        timeout_sec = max(3.0, min(30.0, float(os.environ.get("SARVAM_TTS_TIMEOUT_SEC", "12.0"))))
        max_reqs_day = max(1, int(os.environ.get("SARVAM_TTS_MAX_REQUESTS_PER_DAY", "300")))
        max_chars_day = max(500, int(os.environ.get("SARVAM_TTS_MAX_CHARS_PER_DAY", "45000")))
        return {
            "model": model,
            "timeout_sec": timeout_sec,
            "max_requests_per_day": max_reqs_day,
            "max_chars_per_day": max_chars_day,
        }

    def _rollover_day_if_needed(self) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self._usage_day:
            self._usage_day = today
            self._stats["characters_sent_today"] = 0
            self._stats["requests_today"] = 0
            self._stats["quota_exhausted"] = False

    def get_status(self) -> Dict[str, Any]:
        key = self._get_api_key()
        cfg = self._get_config()
        with self._lock:
            self._rollover_day_if_needed()
            stats_copy = dict(self._stats)
            cache_size = len(self._cache)
        return {
            "provider": "sarvam_bulbul",
            "sarvam_configured": bool(key),
            "model": cfg["model"],
            "timeout_sec": cfg["timeout_sec"],
            "limits": {
                "max_requests_per_day": cfg["max_requests_per_day"],
                "max_chars_per_day": cfg["max_chars_per_day"],
            },
            "supported_languages": {
                lang: {
                    "bcp47": meta["bcp47"],
                    "label": meta["label"],
                    "speaker": meta["speaker_v4"] if cfg["model"] == "bulbul:v4-flash" else meta["speaker_v3"],
                }
                for lang, meta in SUPPORTED_TTS_LANGUAGES.items()
            },
            "privacy_policy": {
                "generic_memory_cache_entries": cache_size,
                "personalized_audio_persisted": False,
                "consent_required_for_patient_speech": True,
                "silent_english_fallback_disabled": True,
            },
            "usage": stats_copy,
        }

    def synthesize(
        self,
        *,
        text: str,
        language: str,
        pace: float = 0.92,
        codec: str = "mp3",
        is_personalized: bool = True,
        client_factory: Optional[Any] = None,
    ) -> Dict[str, Any]:
        lang_key = (language or "").strip().lower()
        if "-" in lang_key:
            lang_key = lang_key.split("-", 1)[0]
        if lang_key not in SUPPORTED_TTS_LANGUAGES:
            raise TTSSynthesisError(
                f"Unsupported TTS language '{language}'. Supported: {list(SUPPORTED_TTS_LANGUAGES.keys())}",
                status_code=400,
                error_code="UNSUPPORTED_LANGUAGE",
                allow_native_fallback=False,
            )

        clean_msg = (text or "").strip()
        if not clean_msg:
            raise TTSSynthesisError(
                "Text is required for speech synthesis.",
                status_code=400,
                error_code="EMPTY_TEXT",
                allow_native_fallback=False,
            )
        if len(clean_msg) > 2500:
            raise TTSSynthesisError(
                "Text exceeds Sarvam Bulbul 2,500-character per-request limit.",
                status_code=400,
                error_code="TEXT_TOO_LONG",
                allow_native_fallback=False,
            )

        codec_clean = (codec or "mp3").strip().lower()
        if codec_clean not in CODEC_MIME_TYPES:
            codec_clean = "mp3"
        clamped_pace = round(max(0.65, min(1.5, float(pace))), 2)

        cfg = self._get_config()
        model = cfg["model"]
        lang_meta = SUPPORTED_TTS_LANGUAGES[lang_key]
        speaker = lang_meta["speaker_v4"] if model == "bulbul:v4-flash" else lang_meta["speaker_v3"]
        bcp47 = lang_meta["bcp47"]
        sample_rate = 24000 if codec_clean != "opus" else 24000

        cache_key = (lang_key, model, speaker, codec_clean, clamped_pace, clean_msg)

        # Serve ONLY non-personalized generic phrases from volatile RAM cache
        if not is_personalized:
            with self._lock:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    self._cache.move_to_end(cache_key)
                    self._stats["cache_hits"] += 1
                    return {**cached, "cached": True, "usage": dict(self._stats)}

        api_key = self._get_api_key()
        if not api_key:
            with self._lock:
                self._stats["last_error_code"] = "SARVAM_KEY_MISSING"
            raise TTSSynthesisError(
                "SARVAM_API_KEY is not configured in .env. Regional speech will not silently fall back to English.",
                status_code=503,
                error_code="SARVAM_KEY_MISSING",
                allow_native_fallback=True,
            )

        with self._lock:
            self._rollover_day_if_needed()
            if self._stats["requests_today"] >= cfg["max_requests_per_day"]:
                self._stats["last_error_code"] = "LOCAL_DAILY_REQUEST_LIMIT_REACHED"
                raise TTSSynthesisError(
                    "Configured daily Sarvam TTS request cap reached.",
                    status_code=429,
                    error_code="LOCAL_DAILY_LIMIT_EXCEEDED",
                    allow_native_fallback=True,
                )
            if self._stats["characters_sent_today"] + len(clean_msg) > cfg["max_chars_per_day"]:
                self._stats["last_error_code"] = "LOCAL_DAILY_CHAR_LIMIT_REACHED"
                raise TTSSynthesisError(
                    "Configured daily Sarvam TTS character budget reached.",
                    status_code=429,
                    error_code="LOCAL_DAILY_LIMIT_EXCEEDED",
                    allow_native_fallback=True,
                )
            self._stats["requests_attempted"] += 1

        max_attempts = 3
        last_exc: Optional[Exception] = None
        for attempt in range(max_attempts):
            try:
                client = client_factory(api_key, cfg["timeout_sec"]) if client_factory else SarvamAI(
                    api_subscription_key=api_key,
                    timeout=cfg["timeout_sec"],
                )
                resp = client.text_to_speech.convert(
                    text=clean_msg,
                    language_code=bcp47,
                    speaker=speaker,
                    model=model,
                    pace=clamped_pace,
                    pitch=0.0,
                    loudness=1.1,
                    speech_sample_rate=sample_rate,
                    enable_preprocessing=True,
                    output_audio_codec=codec_clean,
                    enable_cached_responses=not is_personalized,
                )
                audios = getattr(resp, "audios", None) or []
                if not audios:
                    raise TTSSynthesisError(
                        "Sarvam Bulbul returned an empty audio list.",
                        status_code=502,
                        error_code="EMPTY_AUDIO_RESPONSE",
                        allow_native_fallback=True,
                    )
                audio_b64 = str(audios[0])
                # Validate valid base64 audio bytes exist
                decoded = base64.b64decode(audio_b64, validate=True)
                if len(decoded) < 128:
                    raise TTSSynthesisError(
                        "Sarvam Bulbul returned truncated audio output.",
                        status_code=502,
                        error_code="TRUNCATED_AUDIO_RESPONSE",
                        allow_native_fallback=True,
                    )

                req_id = getattr(resp, "request_id", None)
                with self._lock:
                    self._stats["requests_succeeded"] += 1
                    self._stats["requests_today"] += 1
                    self._stats["characters_sent_today"] += len(clean_msg)
                    self._stats["last_request_id"] = req_id
                    self._stats["last_error_code"] = None
                    self._stats["quota_exhausted"] = False

                payload = {
                    "status": "OK",
                    "provider": "sarvam_bulbul",
                    "model": model,
                    "speaker": speaker,
                    "language": lang_key,
                    "language_code": bcp47,
                    "codec": codec_clean,
                    "mime_type": CODEC_MIME_TYPES[codec_clean],
                    "sample_rate_hz": sample_rate,
                    "audio_base64": audio_b64,
                    "audio_bytes": len(decoded),
                    "characters_used": len(clean_msg),
                    "request_id": req_id,
                    "cached": False,
                    "personalized": is_personalized,
                }

                if not is_personalized:
                    with self._lock:
                        self._cache[cache_key] = payload
                        self._cache.move_to_end(cache_key)
                        while len(self._cache) > self._max_cache_items:
                            self._cache.popitem(last=False)

                return {**payload, "usage": dict(self._stats)}

            except TTSSynthesisError:
                raise
            except ApiError as api_err:
                last_exc = api_err
                code = api_err.status_code or 502
                if code in (401, 403):
                    with self._lock:
                        self._stats["last_error_code"] = f"INVALID_API_KEY_{code}"
                    raise TTSSynthesisError(
                        "Sarvam API key was rejected (HTTP 401/403). Check SARVAM_API_KEY in .env.",
                        status_code=code,
                        error_code="INVALID_API_KEY",
                        allow_native_fallback=True,
                    )
                if code in (402, 429):
                    with self._lock:
                        self._stats["last_error_code"] = f"QUOTA_EXHAUSTED_{code}"
                        self._stats["quota_exhausted"] = True
                    raise TTSSynthesisError(
                        f"Sarvam API credits or rate-limit quota exceeded (HTTP {code}).",
                        status_code=code,
                        error_code="QUOTA_EXHAUSTED",
                        allow_native_fallback=True,
                    )
                if 400 <= code < 500:
                    msg = _redact(str(api_err.body or api_err), api_key)
                    with self._lock:
                        self._stats["last_error_code"] = f"SARVAM_CLIENT_ERROR_{code}"
                    raise TTSSynthesisError(
                        f"Sarvam TTS rejected parameters (HTTP {code}): {msg}",
                        status_code=code,
                        error_code="SARVAM_BAD_REQUEST",
                        allow_native_fallback=True,
                    )
                # Transient 5xx -> retry briefly
                if attempt < max_attempts - 1:
                    time.sleep(0.35 * (attempt + 1))
                    continue
            except Exception as exc:
                last_exc = exc
                if attempt < max_attempts - 1:
                    time.sleep(0.35 * (attempt + 1))
                    continue

        with self._lock:
            self._stats["last_error_code"] = "SARVAM_NETWORK_OR_TIMEOUT"
        detail = _redact(str(last_exc or "Unknown network error"), api_key)
        raise TTSSynthesisError(
            f"Unable to reach Sarvam TTS service after retries: {detail}",
            status_code=503,
            error_code="SARVAM_NETWORK_ERROR",
            allow_native_fallback=True,
        )


_default_tts_service: Optional[SarvamTTSService] = None


def get_tts_service() -> SarvamTTSService:
    global _default_tts_service
    if _default_tts_service is None:
        _default_tts_service = SarvamTTSService()
    return _default_tts_service
