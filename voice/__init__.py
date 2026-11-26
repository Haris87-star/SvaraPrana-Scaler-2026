"""
SvaraPrana Voice-First Multilingual NLU, Phase 1 Offline Provider Interfaces & Conversation Engine
Scaler × Wispr Flow Hackathon 2026
"""

from .intent_nlu import (
    SUPPORTED_LANGUAGES,
    VoiceConversationEngine,
    classify_multilingual_intent,
    get_localized_system_message,
    transcribe_audio_if_configured,
)
from .providers import (
    PHASE_2_STT_CANDIDATES,
    PHASE_2_TTS_CANDIDATES,
    SUPPORTED_VOICE_LANGUAGES,
    BaseSTTProvider,
    BaseTTSProvider,
    Phase1OfflineSTTPlaceholder,
    Phase1OfflineTTSPlaceholder,
    VoiceProviderRouter,
    get_voice_router,
)
from .sarvam_tts import (
    SUPPORTED_TTS_LANGUAGES,
    SarvamTTSService,
    TTSSynthesisError,
    get_tts_service,
)

__all__ = [
    "BaseSTTProvider",
    "BaseTTSProvider",
    "PHASE_2_STT_CANDIDATES",
    "PHASE_2_TTS_CANDIDATES",
    "Phase1OfflineSTTPlaceholder",
    "Phase1OfflineTTSPlaceholder",
    "SUPPORTED_LANGUAGES",
    "SUPPORTED_TTS_LANGUAGES",
    "SUPPORTED_VOICE_LANGUAGES",
    "SarvamTTSService",
    "TTSSynthesisError",
    "VoiceConversationEngine",
    "VoiceProviderRouter",
    "classify_multilingual_intent",
    "get_localized_system_message",
    "get_tts_service",
    "get_voice_router",
    "transcribe_audio_if_configured",
]
