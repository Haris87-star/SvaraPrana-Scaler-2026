"""
SvaraPrana (स्वरप्राण) - Modular Zero-Cost Voice Architecture Interfaces (Round 2 Phase 1)
Defines offline STT and TTS abstractions and exposes candidate readiness without
downloading model weights, enabling paid Sarvam AI, or integrating unofficial Edge TTS.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

SUPPORTED_VOICE_LANGUAGES = ("kn", "ta", "te", "hi", "en")


def normalize_language_code(lang: Optional[str], default: str = "kn") -> str:
    """Normalizes UI/BCP-47 locale tags strictly onto supported SvaraPrana languages."""
    raw = (lang or default).strip().lower().replace("_", "-")
    base = raw.split("-")[0]
    if base in SUPPORTED_VOICE_LANGUAGES:
        return base
    return default if default in SUPPORTED_VOICE_LANGUAGES else "kn"

PHASE_2_STT_CANDIDATES: Dict[str, Dict[str, str]] = {
    "primary": {
        "id": "Systran/faster-whisper-small",
        "license": "MIT",
        "runtime": "CTranslate2 (CPU INT8 fallback / CUDA 12 optional)",
        "languages": "kn, ta, te, hi, en + code-mixed",
    },
    "fallback": {
        "id": "Systran/faster-whisper-base",
        "license": "MIT",
        "runtime": "CTranslate2 low-memory CPU INT8",
        "languages": "kn, ta, te, hi, en",
    },
}

PHASE_2_TTS_CANDIDATES: Dict[str, Dict[str, str]] = {
    "kn": {
        "bcp47": "kn-IN",
        "candidate": "ai4bharat/vits_rasa_13",
        "license": "CC-BY-4.0",
        "fallback": "Matching native kn-IN device/browser voice (never English)",
    },
    "ta": {
        "bcp47": "ta-IN",
        "candidate": "ai4bharat/vits_rasa_13",
        "license": "CC-BY-4.0",
        "fallback": "Matching native ta-IN device/browser voice (never English)",
    },
    "te": {
        "bcp47": "te-IN",
        "candidate": "ai4bharat/vits_rasa_13",
        "license": "CC-BY-4.0",
        "fallback": "Matching native te-IN device/browser voice (never English)",
    },
    "hi": {
        "bcp47": "hi-IN",
        "candidate": "hexgrad/Kokoro-82M (pure-Python Devanagari->IPA frontend, zero GPL)",
        "license": "Apache-2.0",
        "fallback": "Matching native hi-IN device/browser voice (never English)",
    },
    "en": {
        "bcp47": "en-IN",
        "candidate": "hexgrad/Kokoro-82M",
        "license": "Apache-2.0",
        "fallback": "Matching native en-IN/en device/browser voice",
    },
}


class BaseSTTProvider(ABC):
    """Modular speech recognition interface for Phase 2 local Faster-Whisper integration."""

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def transcribe(self, audio_bytes: bytes, *, language: str = "kn", sample_rate: int = 16000) -> Dict[str, Any]:
        raise NotImplementedError


class BaseTTSProvider(ABC):
    """Modular speech synthesis interface for Phase 2 offline VITS Rasa 13 & Kokoro-82M."""

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def synthesize(self, *, text: str, language: str, pace: float = 0.92, codec: str = "mp3") -> Dict[str, Any]:
        raise NotImplementedError


class Phase1OfflineSTTPlaceholder(BaseSTTProvider):
    """Honest Phase 1 STT placeholder — never fabricates transcripts when inactive."""

    def get_status(self) -> Dict[str, Any]:
        return {
            "provider": "offline_phase1_placeholder",
            "ready": False,
            "weights_downloaded": False,
            "candidates": PHASE_2_STT_CANDIDATES,
            "note": "Phase 1 foundation ready. Faster-Whisper Small integrates in Phase 2 without downloading weights on startup.",
        }

    def transcribe(self, audio_bytes: bytes, *, language: str = "kn", sample_rate: int = 16000) -> Dict[str, Any]:
        raise NotImplementedError(
            "Local Faster-Whisper STT activates in Phase 2. Phase 1 never simulates transcripts."
        )


class Phase1OfflineTTSPlaceholder(BaseTTSProvider):
    """Honest Phase 1 TTS placeholder enforcing zero paid APIs and no silent English fallback."""

    def __init__(self, model_cache_dir: Optional[str] = None) -> None:
        self.model_cache_dir = model_cache_dir or os.environ.get("SVARAPRANA_MODEL_CACHE_DIR", "./model_cache")

    def get_status(self) -> Dict[str, Any]:
        return {
            "provider": "offline_phase1_placeholder",
            "mode": "offline_phase1",
            "ready": False,
            "sarvam_enabled": False,
            "sarvam_configured": False,
            "edge_tts_excluded": True,
            "paid_apis_enabled": False,
            "weights_downloaded": False,
            "model_cache_dir": self.model_cache_dir,
            "model": "VITS Rasa 13 + Kokoro-82M (Phase 2 Pending)",
            "supported_languages": PHASE_2_TTS_CANDIDATES,
            "privacy_policy": {
                "personalized_audio_persisted": False,
                "consent_required_for_patient_speech": True,
                "silent_english_fallback_disabled": True,
            },
        }

    def synthesize(self, *, text: str, language: str, pace: float = 0.92, codec: str = "mp3") -> Dict[str, Any]:
        raise NotImplementedError(
            "Offline TTS engines (AI4Bharat VITS Rasa 13 / Kokoro-82M) activate in Phase 2. Use matching-locale native TTS only when installed."
        )


class VoiceProviderRouter:
    """Routes STT/TTS requests via offline local models; keeps paid Sarvam disabled and Edge TTS excluded."""

    def __init__(self) -> None:
        from voice.local_stt import LocalFasterWhisperSTT
        from voice.offline_tts import LocalOfflineTTS

        self.stt_provider: BaseSTTProvider = LocalFasterWhisperSTT()
        self.tts_provider: BaseTTSProvider = LocalOfflineTTS()

    @staticmethod
    def is_sarvam_explicitly_enabled() -> bool:
        flag = os.environ.get("SVARAPRANA_SARVAM_ENABLED", "false").strip().lower()
        provider = os.environ.get("SVARAPRANA_TTS_PROVIDER", "local_offline").strip().lower()
        return flag in ("1", "true", "yes") and provider == "sarvam"

    def get_tts_status(self) -> Dict[str, Any]:
        status = self.tts_provider.get_status()
        status["sarvam_enabled"] = self.is_sarvam_explicitly_enabled()
        return status

    def get_stt_status(self) -> Dict[str, Any]:
        return self.stt_provider.get_status()

    def prewarm(self) -> Dict[str, Any]:
        """Warms locally cached offline STT/TTS engines without downloading anything."""
        stt_info = self.stt_provider.prewarm() if hasattr(self.stt_provider, "prewarm") else {"prewarmed": False}
        tts_info = self.tts_provider.prewarm() if hasattr(self.tts_provider, "prewarm") else {"prewarmed": False}
        return {"stt": stt_info, "tts": tts_info}


_default_router: Optional[VoiceProviderRouter] = None


def get_voice_router() -> VoiceProviderRouter:
    global _default_router
    if _default_router is None:
        _default_router = VoiceProviderRouter()
    return _default_router
