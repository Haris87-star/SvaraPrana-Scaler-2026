"""
SvaraPrana (स्वरप्राण) - Production FastAPI Backend, Voice Engine & Telephony Gateway
Scaler × Wispr Flow Hackathon 2026
Author: Harish Hari (Principal Software Engineer & Technical Designer)
"""

from __future__ import annotations

import hmac
import os
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=False)

from dsp.acoustic_features import (
    SAMPLE_RATE_GSM,
    assess_audio_quality,
    decode_audio_payload,
    extract_acoustic_biomarkers,
    zero_audio_buffer,
)
from dsp.bayesian_latency import evaluate_cognitive_hesitation
from dsp.escalation_matrix import (
    dispatch_emergency_protocols,
    evaluate_safety_tier,
    generate_whatsapp_caregiver_digest,
)
from dsp.pharmacy_reconciliation import reconcile_blister_pack_velocity
from security.judge_demo import (
    JudgeDemoBodyLimitMiddleware,
    get_max_tts_chars,
    is_judge_demo_mode,
    judge_demo_security_middleware,
    validate_judge_demo_config,
)
from storage.db import (
    VALID_ADHERENCE_STATUSES,
    clean_text,
    get_current_visitor_id,
    get_db,
)
from telephony.gateway import get_telephony_gateway
from voice.concurrency import InferenceBusyError, get_inference_coordinator
from voice.intent_nlu import (
    SUPPORTED_LANGUAGES,
    VoiceConversationEngine,
    classify_multilingual_intent,
    get_localized_system_message,
    normalize_language_code,
)
from voice.model_initializer import get_model_initializer
from voice.model_registry import inspect_all_models
from voice.offline_tts import OfflineTTSError
from voice.providers import get_voice_router
from voice.sarvam_tts import TTSSynthesisError, get_tts_service


def _inference_busy_response(language: str, exc: InferenceBusyError) -> JSONResponse:
    lang = normalize_language_code(language, fallback="en") or "en"
    busy_notices = {
        "kn": "ಸರ್ವರ್ ಇನ್ನೊಂದು ಧ್ವನಿ ಪರಿಶೀಲನೆಯನ್ನು ಪೂರ್ಣಗೊಳಿಸುತ್ತಿದೆ. ದಯವಿಟ್ಟು ಸ್ವಲ್ಪ ಸಮಯದ ನಂತರ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.",
        "ta": "மற்றொரு குரல் சரிபார்ப்பு செயலில் உள்ளது. தயவுசெய்து சில நொடிகளில் மீண்டும் முயற்சிக்கவும்.",
        "te": "సర్వర్ మరొక వాయిస్ చెక్-ఇన్‌ను పూర్తి చేస్తోంది. దయచేసి కొద్దిసేపట్లో మళ్లీ ప్రయత్నించండి.",
        "hi": "सर्वर अभी एक अन्य वॉइस जांच पूरी कर रहा है। कृपया थोड़ी देर बाद फिर प्रयास करें।",
        "en": "Voice engine is finishing another check-in. Please wait a moment and try again.",
    }
    return JSONResponse(
        status_code=503,
        headers={"Retry-After": "3"},
        content={
            "status": "BUSY",
            "error_code": "VOICE_ENGINE_BUSY",
            "detail": str(exc),
            "message": str(exc),
            "localized_notice": busy_notices.get(lang, busy_notices["en"]),
            "retry_after_sec": 3,
        },
    )


def _start_background_prewarm() -> None:
    if get_model_initializer().is_auto_init_enabled():
        get_model_initializer().start_in_background()
        return

    if os.getenv("SVARAPRANA_PREWARM_MODELS", "false").strip().lower() not in ("1", "true", "yes"):
        return

    def _worker() -> None:
        try:
            get_voice_router().prewarm()
        except Exception:
            pass

    threading.Thread(target=_worker, name="svaraprana-prewarm", daemon=True).start()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    validate_judge_demo_config()
    _start_background_prewarm()
    yield


_demo_mode_active = is_judge_demo_mode()

app = FastAPI(
    title="SvaraPrana Voice-First Healthcare & Telephony API",
    description="Voice-first eldercare companion with genuine acoustic analysis, multilingual NLU, SQLite persistence, and modular offline voice interfaces.",
    version="3.1.0-round2-phase1",
    lifespan=_lifespan,
    docs_url=None if _demo_mode_active else "/docs",
    redoc_url=None if _demo_mode_active else "/redoc",
    openapi_url=None if _demo_mode_active else "/openapi.json",
)

app.add_middleware(JudgeDemoBodyLimitMiddleware)
app.middleware("http")(judge_demo_security_middleware)

_PROTECTED_PATH_PREFIXES = (
    "/api/patients",
    "/api/medications",
    "/api/adherence",
    "/api/logs",
    "/api/reminders",
    "/api/refills",
    "/api/care-circle",
    "/api/escalations",
    "/api/audit",
    "/api/voice",
    "/api/dsp",
    "/api/stt",
    "/api/tts/synthesize",
    "/api/telephony/call",
    "/api/parent-enquiry",
    "/api/models/retry-init",
)


@app.middleware("http")
async def public_deployment_access_guard(request: Request, call_next):
    """
    Allows zero-secret local demo execution while protecting patient endpoints
    when SVARAPRANA_PUBLIC_DEPLOY=true or SVARAPRANA_API_AUTH_TOKEN is configured.
    Bypassed in SVARAPRANA_JUDGE_DEMO mode where judge demo security middleware governs access.
    """
    if is_judge_demo_mode() or request.method == "OPTIONS":
        return await call_next(request)

    path = request.url.path
    if any(path.startswith(prefix) for prefix in _PROTECTED_PATH_PREFIXES):
        public_deploy = os.environ.get("SVARAPRANA_PUBLIC_DEPLOY", "false").strip().lower() in ("1", "true", "yes")
        expected_token = os.environ.get("SVARAPRANA_API_AUTH_TOKEN", "").strip()
        if public_deploy and not expected_token:
            return JSONResponse(
                status_code=503,
                content={"detail": "Public deployment requires SVARAPRANA_API_AUTH_TOKEN to protect patient endpoints."},
            )
        if expected_token:
            auth_header = request.headers.get("Authorization", "")
            supplied = auth_header[7:].strip() if auth_header.startswith("Bearer ") else ""
            if not supplied or not hmac.compare_digest(supplied, expected_token):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Valid Bearer token required to access patient endpoints."},
                )
    return await call_next(request)


_raw_origins = os.environ.get(
    "SVARAPRANA_ALLOWED_ORIGINS",
    "http://localhost:8010,http://127.0.0.1:8010,http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000",
)
_allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=("*" not in _allowed_origins),
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Idempotency-Key"],
)


# --------------------------------------------------------------------------
# Request Schemas
# --------------------------------------------------------------------------
class PatientUpsertRequest(BaseModel):
    id: Optional[str] = Field(default=None, max_length=64)
    name: str = Field(..., min_length=1, max_length=120)
    relation: str = Field(default="Parent", max_length=60)
    age: int = Field(default=70, ge=1, le=120)
    phone: str = Field(..., min_length=8, max_length=24)
    language: str = Field(default="kn", max_length=10)
    caregiver_language: str = Field(default="en", max_length=10)
    timezone: Optional[str] = Field(default="Asia/Kolkata", max_length=64)
    city: str = Field(default="", max_length=120)
    address: str = Field(default="", max_length=240)
    phone_type: str = Field(default="Feature / Keypad Phone", max_length=80)
    consent_voice: bool = True
    consent_telemetry: bool = True


class PatientLanguagesRequest(BaseModel):
    elder_language: Optional[str] = Field(default=None, max_length=10)
    caregiver_language: Optional[str] = Field(default=None, max_length=10)


class ConsentRequest(BaseModel):
    consent_voice: bool
    consent_telemetry: bool


class MedicationCreateRequest(BaseModel):
    patient_id: str = Field(default="amma_savithri", max_length=64)
    name: str = Field(..., min_length=1, max_length=120)
    dosage: str = Field(default="", max_length=60)
    slot: str = Field(default="Morning", max_length=30)
    scheduled_time: Optional[str] = Field(default=None, max_length=20)
    routine_anchor: str = Field(default="", max_length=140)
    pack_size: int = Field(default=30, ge=1, le=365)
    daily_dosage: int = Field(default=1, ge=1, le=10)
    tablets_remaining: Optional[int] = Field(default=None, ge=0, le=365)
    jan_aushadhi_price: float = Field(default=0.0, ge=0.0, le=100000.0)
    retail_mrp: float = Field(default=0.0, ge=0.0, le=100000.0)

    @field_validator("name")
    @classmethod
    def _validate_med_name(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Medication name cannot be empty or whitespace")
        return cleaned

    @field_validator("slot")
    @classmethod
    def _validate_slot(cls, value: str) -> str:
        allowed = {"morning": "Morning", "afternoon": "Afternoon", "evening": "Evening", "night": "Night"}
        key = value.strip().lower()
        if key not in allowed:
            raise ValueError("slot must be Morning, Afternoon, Evening, or Night")
        return allowed[key]


class AdherenceLogRequest(BaseModel):
    patient_id: str = Field(default="amma_savithri", max_length=64)
    medication_id: Optional[int] = None
    slot_name: str = Field(default="Morning", max_length=40)
    medication_name: str = Field(..., min_length=1, max_length=120)
    status: str = Field(default="TAKEN_CONFIRMED", max_length=48)
    confirmation_method: str = Field(default="manual_caregiver", max_length=40)
    transcript: str = Field(default="", max_length=500)
    detected_language: str = Field(default="en", max_length=10)
    intent: str = Field(default="CONFIRM_TAKEN", max_length=40)
    latency_sec: Optional[float] = Field(default=None, ge=0.0, le=60.0)
    hesitation_flagged: bool = False
    idempotency_key: Optional[str] = Field(default=None, max_length=128)

    @field_validator("status")
    @classmethod
    def _validate_adherence_status(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned not in VALID_ADHERENCE_STATUSES:
            raise ValueError(f"Unsupported adherence status '{cleaned}'")
        return cleaned


class ReminderCreateRequest(BaseModel):
    patient_id: str = Field(default="amma_savithri", max_length=64)
    medication_id: Optional[int] = None
    title: str = Field(..., min_length=1, max_length=160)
    scheduled_time: str = Field(default="08:00", max_length=20)
    channel: str = Field(default="voice_demo", max_length=40)


class ReminderPatchRequest(BaseModel):
    status: str = Field(..., max_length=32)


class RefillItem(BaseModel):
    medication_id: Optional[int] = None
    name: str = Field(..., min_length=1, max_length=120)
    pack_size: int = Field(default=30, ge=1, le=365)
    jan_aushadhi_price: float = Field(default=0.0, ge=0.0, le=50000.0)
    retail_mrp: float = Field(default=0.0, ge=0.0, le=50000.0)


class RefillRequestCreate(BaseModel):
    patient_id: str = Field(default="amma_savithri", max_length=64)
    pharmacy_name: str = Field(default="Jan Aushadhi Kendra (Partner Network)", max_length=160)
    items: List[RefillItem] = Field(..., min_length=1)
    caregiver_name: str = Field(default="", max_length=120)
    notes: str = Field(default="", max_length=240)


class RefillApprovalRequest(BaseModel):
    approved_by: str = Field(..., min_length=1, max_length=120)
    approve: bool = True


class CareContactRequest(BaseModel):
    id: Optional[int] = None
    patient_id: str = Field(default="amma_savithri", max_length=64)
    name: str = Field(..., min_length=1, max_length=120)
    role: str = Field(default="Caregiver", max_length=100)
    phone: str = Field(..., min_length=8, max_length=24)
    priority: int = Field(default=2, ge=1, le=5)


class DSPAnalyzeRequest(BaseModel):
    patient_id: Optional[str] = Field(default=None, max_length=64)
    audio_samples: Optional[List[float]] = Field(default=None, max_length=1_440_000)
    audio_base64: Optional[str] = Field(default=None, max_length=14_500_000)
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    response_latency_ms: Optional[float] = Field(default=None, ge=0.0, le=60000.0)
    uncertain_utterance: bool = False
    # Optional test-fixture selector for automated unit tests ONLY when no mic audio is supplied
    preset_scenario: Optional[str] = Field(default=None, max_length=40)


class BayesianEvalRequest(BaseModel):
    observed_latency_ms: Optional[float] = Field(default=None, ge=0.0, le=60000.0)
    vocal_jitter_pct: Optional[float] = Field(default=None, ge=0.0, le=50.0)
    pause_duration_ms: float = Field(default=0.0, ge=0.0, le=30000.0)
    uncertain_utterance: bool = False
    elder_profile_id: str = Field(default="amma_savithri", max_length=64)


class SafetyTierRequest(BaseModel):
    vitality_composite: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    latency_ms: Optional[float] = Field(default=None, ge=0.0, le=60000.0)
    hnr_db: Optional[float] = Field(default=None, ge=0.0, le=60.0)
    missed_calls_count: int = Field(default=0, ge=0, le=50)
    explicit_emergency_flag: bool = False
    acute_trauma_flag: bool = False
    hesitation_flagged: bool = False


class WhatsAppDigestRequest(BaseModel):
    elder_name: str = Field(default="Savithri Devi", max_length=120)
    vitality_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    jitter_pct: Optional[float] = Field(default=None, ge=0.0, le=50.0)
    shimmer_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    hnr_db: Optional[float] = Field(default=None, ge=0.0, le=60.0)
    latency_ms: Optional[float] = Field(default=None, ge=0.0, le=60000.0)
    routine_confirmed: bool = True
    caregiver_name: str = Field(default="Caregiver", max_length=120)


class PharmacyReconcileRequest(BaseModel):
    elder_id: str = Field(default="amma_savithri", max_length=64)
    medication_name: str = Field(default="Telmisartan 40mg", max_length=120)
    dispatch_date_iso: str = Field(..., min_length=10, max_length=10)
    pack_size_tablets: int = Field(default=30, ge=1, le=365)
    daily_dosage: int = Field(default=1, ge=1, le=10)
    elder_reported_compliance_pct: float = Field(default=100.0, ge=0.0, le=100.0)


class EmergencyDispatchRequest(BaseModel):
    patient_id: str = Field(default="amma_savithri", max_length=64)
    elder_name: Optional[str] = Field(default=None, max_length=120)
    primary_child_phone: Optional[str] = Field(default=None, max_length=32)
    neighbor_name: Optional[str] = Field(default=None, max_length=120)
    trigger_reason: str = Field(default="Explicit emergency trigger from care app", max_length=240)
    latitude: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    location_source: str = Field(default="UNAVAILABLE", max_length=40)
    is_simulation: bool = True


class VoiceSessionStartRequest(BaseModel):
    patient_id: str = Field(default="amma_savithri", max_length=64)
    language: Optional[str] = Field(default=None, max_length=10)
    mode: str = Field(default="VOICE_DEMO", max_length=32)
    include_tts: bool = False
    tts_codec: str = Field(default="mp3", max_length=12)
    tts_early_chunk: bool = False


class VoiceTurnRequest(BaseModel):
    transcript: Optional[str] = Field(default=None, max_length=1000)
    dtmf_digit: Optional[str] = Field(default=None, max_length=4)
    audio_samples: Optional[List[float]] = Field(default=None, max_length=1_440_000)
    audio_base64: Optional[str] = Field(default=None, max_length=14_500_000)
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    response_latency_ms: Optional[float] = Field(default=None, ge=0.0, le=60000.0)
    language: Optional[str] = Field(default=None, max_length=10)
    asr_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    request_id: Optional[str] = Field(default=None, max_length=64)
    cancelled: bool = False
    include_tts: bool = False
    tts_codec: str = Field(default="mp3", max_length=12)
    tts_early_chunk: bool = False


class SessionLanguageRequest(BaseModel):
    language: str = Field(..., min_length=2, max_length=10)


class TTSSynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500)
    language: str = Field(default="kn", max_length=10)
    patient_id: Optional[str] = Field(default=None, max_length=64)
    session_id: Optional[str] = Field(default=None, max_length=64)
    pace: float = Field(default=0.92, ge=0.65, le=1.5)
    codec: str = Field(default="mp3", max_length=12)
    is_personalized: Optional[bool] = None


class SpeechToTextRequest(BaseModel):
    patient_id: str = Field(default="amma_savithri", max_length=64)
    transcript: Optional[str] = Field(default=None, max_length=1000)
    audio_base64: Optional[str] = Field(default=None, max_length=14_500_000)
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    dtmf_digit: Optional[str] = Field(default=None, max_length=4)
    language: str = Field(default="kn", max_length=10)
    expected_medicines: Optional[List[str]] = None


class TelephonyCallRequest(BaseModel):
    patient_id: str = Field(default="amma_savithri", max_length=64)
    phone_number: Optional[str] = Field(default=None, max_length=24)
    language: Optional[str] = Field(default=None, max_length=10)
    preferred_provider: str = Field(default="auto", max_length=20)


# --------------------------------------------------------------------------
# Synthetic Calibration Fixtures (ONLY used when explicitly requested for DSP tests)
# --------------------------------------------------------------------------
def _build_calibration_signal(scenario: str, duration_sec: float = 1.0, fs: int = SAMPLE_RATE_GSM) -> np.ndarray:
    t = np.linspace(0, duration_sec, int(fs * duration_sec), endpoint=False)
    rng = np.random.default_rng(42)
    if scenario == "normal":
        f0 = 160.0
        phase = 2 * np.pi * np.cumsum(f0 + 1.1 * np.sin(2 * np.pi * 5 * t)) / fs
        harmonics = 0.8 * np.sin(phase) + 0.35 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)
        return (harmonics + rng.normal(0, 0.015, len(t))).astype(np.float32) * 0.7
    if scenario == "hesitant":
        # Signal with a real 0.85s pause gap inside the utterance
        sig = np.zeros(len(t), dtype=np.float32)
        seg = int(0.35 * fs)
        phase = 2 * np.pi * 172.0 * t[:seg]
        sig[:seg] = (0.65 * np.sin(phase) + rng.normal(0, 0.03, seg)).astype(np.float32)
        return sig
    if scenario == "silent":
        return rng.normal(0, 0.0005, len(t)).astype(np.float32)
    raise ValueError(f"Unknown calibration scenario '{scenario}'. Supply real microphone/telephony audio.")


# --------------------------------------------------------------------------
# System & Health Endpoints
# --------------------------------------------------------------------------
@app.get("/api/system/health")
def get_system_health():
    gateway = get_telephony_gateway()
    caps = gateway.get_capabilities()
    router = get_voice_router()
    sarvam_on = router.is_sarvam_explicitly_enabled()
    tts_status = get_tts_service().get_status() if sarvam_on else router.get_tts_status()
    stt_status = router.get_stt_status()
    stt_configured = bool(stt_status.get("ready"))
    model_init = get_model_initializer().get_status()
    concurrency = get_inference_coordinator().get_stats()
    public_deploy = os.environ.get("SVARAPRANA_PUBLIC_DEPLOY", "false").strip().lower() in ("1", "true", "yes")
    auth_configured = bool(os.environ.get("SVARAPRANA_API_AUTH_TOKEN", "").strip())
    demo_active = is_judge_demo_mode()
    return {
        "status": "OPERATIONAL",
        "service": "SvaraPrana Voice-First Eldercare Backend",
        "event": "Scaler × Wispr Flow Hackathon 2026",
        "version": "3.2.0-round2-phase2",
        "telephony": caps,
        "tts": tts_status,
        "stt": stt_status,
        "model_init": model_init,
        "concurrency": concurrency,
        "server_stt_configured": stt_configured,
        "secret_free_startup": True,
        "paid_apis_enabled": bool(sarvam_on),
        "edge_tts_excluded": True,
        "supported_languages": list(SUPPORTED_LANGUAGES.keys()),
        "security_posture": {
            "public_deploy_mode": public_deploy,
            "bearer_auth_configured": auth_configured,
            "judge_demo_mode": demo_active,
            "unauthenticated_patient_access_blocked_in_public_mode": True,
            "demo_isolation": "PER_VISITOR_EPHEMERAL_SQLITE" if demo_active else "SHARED_LOCAL",
        },
        "dpdp_privacy": {
            "consent_required": True,
            "audio_storage_policy": "EPHEMERAL_RAM_ZEROED_ZERO_DISK_WRITES",
            "data_deletion_endpoint": "/api/patients/{patient_id}/data",
            "demo_notice": (
                "Interactive demonstration using fictional patient data. Please do not share real medical or personal information."
                if demo_active
                else None
            ),
        },
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime()),
    }


@app.get("/api/models/status")
def get_models_status():
    return {
        "initializer": get_model_initializer().get_status(),
        "inventory": inspect_all_models(verify_checksums=False),
    }


@app.post("/api/models/retry-init")
def retry_model_init():
    status = get_model_initializer().start_in_background(force_retry=True)
    return {
        "status": "STARTED" if status.get("running") else status.get("state", "IDLE").upper(),
        "model_init": status,
    }


@app.get("/api/tts/status")
def get_tts_status():
    router = get_voice_router()
    if router.is_sarvam_explicitly_enabled():
        return get_tts_service().get_status()
    return router.get_tts_status()


@app.post("/api/tts/synthesize")
def synthesize_tts_endpoint(req: TTSSynthesizeRequest):
    if is_judge_demo_mode() and len(req.text) > get_max_tts_chars():
        raise HTTPException(
            status_code=400,
            detail=f"TTS text exceeds maximum allowed length of {get_max_tts_chars()} characters in demo mode.",
        )
    db = get_db()
    resolved_patient_id = req.patient_id
    if req.session_id and not resolved_patient_id:
        sess = db.get_voice_session(req.session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="Unknown session_id")
        resolved_patient_id = sess["patient_id"]

    if resolved_patient_id:
        patient = db.get_patient(resolved_patient_id)
        if not patient:
            raise HTTPException(status_code=404, detail=f"Unknown patient_id: {resolved_patient_id}")
        if not patient.get("consent_voice"):
            raise HTTPException(
                status_code=403,
                detail="Voice processing consent is required before speech synthesis.",
            )

    router = get_voice_router()
    has_patient_context = bool(resolved_patient_id or req.session_id)
    personalized = True if has_patient_context else (req.is_personalized if req.is_personalized is not None else True)

    if not router.is_sarvam_explicitly_enabled():
        try:
            t_q0 = time.perf_counter()
            with get_inference_coordinator().acquire("tts"):
                q_wait_ms = round((time.perf_counter() - t_q0) * 1000.0, 2)
                t_s0 = time.perf_counter()
                out = router.tts_provider.synthesize(
                    text=req.text,
                    language=req.language,
                    pace=req.pace,
                    codec=req.codec,
                    is_personalized=personalized,
                )
                tts_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)
            out["timings_ms"] = {"queue_wait_ms": q_wait_ms, "tts_ms": tts_ms}
            return out
        except InferenceBusyError as exc:
            return _inference_busy_response(req.language, exc)
        except OfflineTTSError as exc:
            payload = exc.to_payload()
            return JSONResponse(
                status_code=exc.http_status,
                content={
                    "status": "ERROR",
                    "error_code": payload["error_code"],
                    "detail": payload["message"],
                    "message": payload["message"],
                    "localized_notice": payload["localized_notice"],
                    "allow_native_fallback": payload["allow_native_fallback"],
                    "silent_english_fallback": False,
                    "sarvam_enabled": False,
                    "edge_tts_excluded": True,
                },
            )

    try:
        return get_tts_service().synthesize(
            text=req.text,
            language=req.language,
            pace=req.pace,
            codec=req.codec,
            is_personalized=personalized,
        )
    except TTSSynthesisError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "status": "ERROR",
                "error_code": exc.error_code,
                "detail": exc.message,
                "message": exc.message,
                "localized_notice": get_localized_system_message(req.language, "tts_unavailable"),
                "allow_native_fallback": exc.allow_native_fallback,
                "silent_english_fallback": False,
            },
        )


@app.get("/api/telephony/status")
def get_telephony_status():
    return get_telephony_gateway().get_capabilities()


# --------------------------------------------------------------------------
# Patients, Consent & DPDP Data Deletion
# --------------------------------------------------------------------------
@app.get("/api/patients")
def list_patients():
    return {"patients": get_db().list_patients()}


@app.post("/api/patients")
def create_or_update_patient(req: PatientUpsertRequest):
    try:
        patient = get_db().upsert_patient(req.model_dump())
        return {"status": "SAVED", "patient": patient}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.put("/api/patients/{patient_id}")
def update_patient(patient_id: str, req: PatientUpsertRequest):
    data = req.model_dump()
    data["id"] = patient_id
    try:
        patient = get_db().upsert_patient(data)
        return {"status": "UPDATED", "patient": patient}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/patients/{patient_id}/consent")
def update_patient_consent(patient_id: str, req: ConsentRequest):
    try:
        patient = get_db().update_consent(patient_id, req.consent_voice, req.consent_telemetry)
        return {"status": "CONSENT_UPDATED", "patient": patient}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.patch("/api/patients/{patient_id}/languages")
def update_patient_languages_endpoint(patient_id: str, req: PatientLanguagesRequest):
    elder_lang = normalize_language_code(req.elder_language, fallback=None) if req.elder_language else None
    caregiver_lang = normalize_language_code(req.caregiver_language, fallback=None) if req.caregiver_language else None
    if req.elder_language and not elder_lang:
        raise HTTPException(status_code=400, detail=f"Unsupported elder_language: {req.elder_language}")
    if req.caregiver_language and not caregiver_lang:
        raise HTTPException(status_code=400, detail=f"Unsupported caregiver_language: {req.caregiver_language}")
    try:
        patient = get_db().update_patient_languages(
            patient_id,
            elder_language=elder_lang,
            caregiver_language=caregiver_lang,
        )
        return {"status": "LANGUAGES_UPDATED", "patient": patient}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.delete("/api/patients/{patient_id}/data")
def delete_patient_data(patient_id: str):
    try:
        summary = get_db().delete_patient_telemetry_data(patient_id)
        return {"status": "ERASED", "patient_id": patient_id, "deleted_counts": summary}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/patients/{patient_id}/overview")
def get_patient_overview(patient_id: str):
    t0 = time.perf_counter()
    db = get_db()
    ov_data = db.get_patient_overview_data(patient_id)
    if not ov_data:
        raise HTTPException(status_code=404, detail=f"Patient '{patient_id}' not found")
    patient = ov_data["patient"]
    meds = ov_data["medications"]
    active_sessions = ov_data["active_sessions"]
    pending_conf_med_ids = set()
    now_epoch = time.time()
    for sess in active_sessions:
        sctx = sess.get("context") or {}
        exp = sctx.get("expires_at_epoch")
        if exp is None or now_epoch <= float(exp):
            pc = sctx.get("pending_confirmation")
            if isinstance(pc, dict) and pc.get("medication_id") is not None:
                pending_conf_med_ids.add(pc["medication_id"])
    for m in meds:
        if m.get("adherence_state") == "NOT_YET_CHECKED_IN" and m["id"] in pending_conf_med_ids:
            m["adherence_state"] = "PENDING_CONFIRMATION"

    logs = ov_data["adherence_logs"]
    reminders = ov_data["reminders"]
    refills = ov_data["refill_requests"]
    care_circle = ov_data["care_circle"]
    escalations = ov_data["escalations"]
    audits = ov_data["audit_events"]

    taken_today = sum(1 for m in meds if m.get("taken_today"))
    total_meds = len(meds)
    adherence_today_pct = round((taken_today / total_meds) * 100.0, 1) if total_meds > 0 else 0.0
    caregiver_followup = ov_data["caregiver_followup"]
    schedule_summary = ov_data["schedule_summary"]
    # Sync per-med state/label consistently with caregiver follow-up intelligence
    state_by_mid: Dict[int, Dict[str, Any]] = {}
    for bucket_name in (
        "confirmed_items",
        "reported_not_taken_items",
        "uncertain_items",
        "unresolved_confirmations",
        "unable_to_complete_items",
        "not_yet_checked_in_items",
    ):
        for item in caregiver_followup.get(bucket_name, []):
            state_by_mid[int(item["medication_id"])] = item
    for m in meds:
        synced = state_by_mid.get(int(m["id"]))
        if synced:
            m["adherence_state"] = synced["state"]
            m["adherence_state_label"] = synced["state_label"]
            m["followup_reason"] = synced.get("reason", "")

    return {
        "patient": patient,
        "medications": meds,
        "schedule_summary": schedule_summary,
        "adherence_summary_today": {
            "verified_count": taken_today,
            "total_medications": total_meds,
            "adherence_pct": adherence_today_pct,
        },
        "caregiver_followup": caregiver_followup,
        "adherence_logs": logs,
        "reminders": reminders,
        "refill_requests": refills,
        "care_circle": care_circle,
        "escalations": escalations,
        "audit_events": audits,
        "telephony": get_telephony_gateway().get_capabilities(),
        "timings_ms": {
            "overview_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    }


# --------------------------------------------------------------------------
# Medications, Adherence Logs & Reminders
# --------------------------------------------------------------------------
@app.get("/api/medications")
def list_medications(patient_id: str = Query(default="amma_savithri")):
    return {"medications": get_db().list_medications(patient_id)}


@app.post("/api/medications")
def add_medication(req: MedicationCreateRequest):
    try:
        med = get_db().add_medication(req.model_dump())
        return {"status": "ADDED", "medication": med}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/medications/{med_id}")
def delete_medication(med_id: int):
    if not get_db().delete_medication(med_id):
        raise HTTPException(status_code=404, detail="Medication not found")
    return {"status": "REMOVED", "id": med_id}


@app.get("/api/adherence/logs")
@app.get("/api/logs")
def get_adherence_logs(patient_id: Optional[str] = Query(default=None), limit: int = Query(default=50, ge=1, le=200)):
    return {"logs": get_db().list_adherence_logs(patient_id=patient_id, limit=limit)}


@app.post("/api/adherence/log")
def log_adherence(req: AdherenceLogRequest, request: Request):
    idem_key = req.idempotency_key or request.headers.get("X-Idempotency-Key")
    try:
        record = get_db().record_adherence(
            patient_id=req.patient_id,
            medication_id=req.medication_id,
            slot_name=req.slot_name,
            medication_name=req.medication_name,
            status=req.status,
            confirmation_method=req.confirmation_method,
            transcript=req.transcript,
            detected_language=req.detected_language,
            intent=req.intent,
            latency_sec=req.latency_sec,
            hesitation_flagged=req.hesitation_flagged,
            idempotency_key=idem_key,
        )
        return {"status": "RECORDED", "record": record}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/reminders")
def list_reminders(patient_id: str = Query(default="amma_savithri")):
    return {"reminders": get_db().list_reminders(patient_id)}


@app.post("/api/reminders")
def create_reminder(req: ReminderCreateRequest):
    try:
        rem = get_db().create_reminder(req.model_dump())
        return {"status": "SCHEDULED", "reminder": rem}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.patch("/api/reminders/{reminder_id}")
def update_reminder(reminder_id: int, req: ReminderPatchRequest):
    try:
        rem = get_db().update_reminder_status(reminder_id, req.status)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not rem:
        raise HTTPException(status_code=404, detail="Reminder not found")
    return {"status": "UPDATED", "reminder": rem}


# --------------------------------------------------------------------------
# Jan Aushadhi Refill Workflow (With Caregiver Approval) & Care Circle
# --------------------------------------------------------------------------
@app.get("/api/refills")
def list_refills(patient_id: str = Query(default="amma_savithri")):
    return {"refill_requests": get_db().list_refill_requests(patient_id)}


@app.post("/api/refills/request")
def create_refill_request(req: RefillRequestCreate):
    try:
        refill = get_db().create_refill_request(
            patient_id=req.patient_id,
            pharmacy_name=req.pharmacy_name,
            items=[item.model_dump() for item in req.items],
            caregiver_name=req.caregiver_name,
            notes=req.notes,
        )
        return {"status": "PENDING_CAREGIVER_APPROVAL", "refill_request": refill}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/refills/{refill_id}/approve")
def approve_refill(refill_id: int, req: RefillApprovalRequest):
    updated = get_db().approve_refill_request(refill_id, approved_by=req.approved_by, approve=req.approve)
    if not updated:
        raise HTTPException(status_code=404, detail="Refill request not found")
    return {"status": updated["status"], "refill_request": updated}


@app.get("/api/care-circle")
def list_care_circle(patient_id: str = Query(default="amma_savithri")):
    return {"care_circle": get_db().list_care_circle(patient_id)}


@app.post("/api/care-circle")
def upsert_care_circle(req: CareContactRequest):
    try:
        contact = get_db().upsert_care_contact(req.model_dump())
        return {"status": "SAVED", "contact": contact}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --------------------------------------------------------------------------
# Genuine Acoustic DSP, Hesitation, Escalation & Voice Session Endpoints
# --------------------------------------------------------------------------
@app.post("/api/dsp/analyze")
def analyze_acoustic_signal(req: DSPAnalyzeRequest):
    """
    Analyzes genuine microphone or telephony audio samples in volatile RAM,
    computes measurable acoustic features gated by signal quality, and zeroes the buffer.
    """
    db = get_db()
    if req.patient_id:
        patient = db.get_patient(req.patient_id)
        if not patient:
            raise HTTPException(status_code=404, detail="Unknown patient_id")
        if not patient.get("consent_telemetry"):
            raise HTTPException(status_code=403, detail="Telemetry consent required before acoustic analysis")

    is_calibration = False
    try:
        if req.audio_samples is not None or req.audio_base64 is not None:
            audio, fs = decode_audio_payload(
                audio_samples=req.audio_samples,
                audio_base64=req.audio_base64,
                sample_rate=req.sample_rate,
            )
        elif req.preset_scenario:
            is_calibration = True
            fs = SAMPLE_RATE_GSM
            audio = _build_calibration_signal(req.preset_scenario, duration_sec=1.2, fs=fs)
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide real audio_samples or audio_base64 PCM/WAV payload for acoustic analysis.",
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    biomarkers = extract_acoustic_biomarkers(
        audio,
        fs=fs,
        response_latency_ms=req.response_latency_ms,
        zero_after_extract=True,
    )

    hesitation_result = evaluate_cognitive_hesitation(
        observed_latency_ms=req.response_latency_ms,
        vocal_jitter_pct=biomarkers["jitter_pct"],
        elder_profile_id=req.patient_id or "amma_savithri",
        pause_duration_ms=biomarkers["pause_duration_ms"],
        uncertain_utterance=req.uncertain_utterance,
    )

    safety_tier = evaluate_safety_tier(
        vitality_composite=None,
        latency_ms=req.response_latency_ms,
        hnr_db=biomarkers["hnr_db"],
        hesitation_flagged=hesitation_result.get("needs_clarification", False),
    )

    return {
        "status": "SUCCESS",
        "is_calibration_fixture": is_calibration,
        "biomarkers": biomarkers,
        "hesitation_assessment": hesitation_result,
        "safety_tier": safety_tier,
        "ephemeral_destruction_receipt": biomarkers["ram_destruction"],
    }


@app.post("/api/bayesian/evaluate")
def evaluate_bayesian_endpoint(req: BayesianEvalRequest):
    return evaluate_cognitive_hesitation(
        observed_latency_ms=req.observed_latency_ms,
        vocal_jitter_pct=req.vocal_jitter_pct,
        elder_profile_id=req.elder_profile_id,
        pause_duration_ms=req.pause_duration_ms,
        uncertain_utterance=req.uncertain_utterance,
    )


@app.post("/api/escalation/evaluate")
def evaluate_escalation_endpoint(req: SafetyTierRequest):
    return evaluate_safety_tier(
        vitality_composite=req.vitality_composite,
        latency_ms=req.latency_ms,
        hnr_db=req.hnr_db,
        missed_calls_count=req.missed_calls_count,
        explicit_emergency_flag=req.explicit_emergency_flag,
        acute_trauma_flag=req.acute_trauma_flag,
        hesitation_flagged=req.hesitation_flagged,
    )


@app.post("/api/whatsapp/digest")
def create_whatsapp_digest_endpoint(req: WhatsAppDigestRequest):
    return generate_whatsapp_caregiver_digest(
        elder_name=req.elder_name,
        vitality_score=req.vitality_score,
        acoustic_summary={
            "jitter_pct": req.jitter_pct,
            "shimmer_pct": req.shimmer_pct,
            "hnr_db": req.hnr_db,
            "latency_ms": req.latency_ms,
        },
        routine_confirmed=req.routine_confirmed,
        caregiver_name=req.caregiver_name,
    )


@app.post("/api/pharmacy/reconcile")
def reconcile_pharmacy_endpoint(req: PharmacyReconcileRequest):
    try:
        return reconcile_blister_pack_velocity(
            elder_id=req.elder_id,
            medication_name=req.medication_name,
            dispatch_date_iso=req.dispatch_date_iso,
            pack_size_tablets=req.pack_size_tablets,
            daily_dosage=req.daily_dosage,
            elder_reported_compliance_pct=req.elder_reported_compliance_pct,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid date format (expected YYYY-MM-DD): {exc}")


@app.get("/api/escalations")
def list_escalations(patient_id: str = Query(default="amma_savithri")):
    return {"escalations": get_db().list_escalations(patient_id)}


@app.post("/api/emergency/dispatch")
def emergency_dispatch_endpoint(req: EmergencyDispatchRequest):
    db = get_db()
    patient = db.get_patient(req.patient_id)
    elder_name = req.elder_name or (patient["name"] if patient else "Elder")
    circle = db.list_care_circle(req.patient_id) if patient else []
    primary = circle[0] if circle else {}
    neighbor = next((c for c in circle if "neighbor" in c.get("role", "").lower()), {})

    protocol = dispatch_emergency_protocols(
        elder_name=elder_name,
        contact_details={
            "primary_child_name": primary.get("name", "Caregiver"),
            "primary_child_phone": req.primary_child_phone or primary.get("phone"),
            "neighbor_name": req.neighbor_name or neighbor.get("name", "Local Neighbor"),
            "neighbor_phone": neighbor.get("phone"),
            "latitude": req.latitude,
            "longitude": req.longitude,
            "location_source": req.location_source,
            "address": patient.get("address") if patient else "",
            "city": patient.get("city") if patient else "",
        },
        is_simulation=req.is_simulation,
    )
    if patient:
        record = db.record_escalation(
            patient_id=req.patient_id,
            tier=3,
            trigger_reason=req.trigger_reason,
            mode=protocol["mode"],
            ambulance_status=protocol["ambulance_dispatch_mode"],
            location_source=protocol["location_source"],
            latitude=req.latitude,
            longitude=req.longitude,
            caregiver_notified=True,
            notes="Simulated 108 protocol; caregiver must dial 108 directly for live EMS.",
        )
        protocol["escalation_record"] = record
    return protocol


@app.post("/api/escalations/{escalation_id}/resolve")
def resolve_escalation(escalation_id: int, notes: str = Query(default="")):
    row = get_db().resolve_escalation(escalation_id, notes=notes)
    if not row:
        raise HTTPException(status_code=404, detail="Escalation not found")
    return {"status": "RESOLVED", "escalation": row}


@app.get("/api/audit")
def get_audit_events(patient_id: Optional[str] = Query(default=None)):
    return {"audit_events": get_db().list_audit_events(patient_id=patient_id)}


# --------------------------------------------------------------------------
# Voice-First Session & Multilingual STT / NLU Endpoints
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Phase 6.2: Voice Diagnostic Endpoint (read-only — NEVER modifies DB records)
# --------------------------------------------------------------------------
_DIAGNOSTIC_ACKS: Dict[str, str] = {
    "kn": "ಧ್ವನಿ ಪರೀಕ್ಷೆ ಪೂರ್ಣಗೊಂಡಿದೆ.",
    "ta": "குரல் சோதனை முடிந்தது.",
    "te": "వాయిస్ పరీక్ష పూర్తయింది.",
    "hi": "आवाज़ जांच पूरी हो गई है।",
    "en": "Voice diagnostic check complete.",
}


class VoiceDiagnosticRequest(BaseModel):
    language: str = Field(default="kn", max_length=10, description="Target language code (kn/ta/te/hi/en)")
    audio_base64: Optional[str] = Field(default=None, max_length=14_500_000, description="Base64-encoded audio payload (WebM/WAV/PCM)")
    sample_rate: int = Field(default=48000, ge=8000, le=96000)
    text_input: Optional[str] = Field(default=None, max_length=500, description="Optional manual transcript for NLU test without audio")
    include_tts: bool = Field(default=True, description="Synthesize non-personalized diagnostic playback acknowledgment")
    tts_codec: str = Field(default="mp3", max_length=12)

    @field_validator("language")
    @classmethod
    def _check_lang(cls, v: str) -> str:
        from voice.intent_nlu import normalize_language_code
        code = normalize_language_code(v, fallback=None)
        if code is None:
            raise ValueError(f"Unsupported language: {v}")
        return code


@app.post("/api/voice/diagnostic")
def voice_diagnostic(req: VoiceDiagnosticRequest):
    """
    Phase 6.2 isolated voice diagnostic: returns STT metadata, signal quality, NLU classification,
    and optional non-personalized TTS playback WITHOUT reading/writing any patient/medication record.
    """
    import time as _time
    t0 = _time.perf_counter()
    req_lang = req.language
    result: Dict[str, Any] = {
        "diagnostic": True,
        "language": req_lang,
        "db_modified": False,
        "timestamp_utc": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
    }

    # ---------- STT path ----------
    stt_res: Optional[Dict[str, Any]] = None
    audio_quality: Optional[Dict[str, Any]] = None
    transcript: str = clean_text(req.text_input, 500) if req.text_input else ""

    if req.audio_base64 and not transcript:
        audio: Optional[np.ndarray] = None
        try:
            audio, fs = decode_audio_payload(
                audio_base64=req.audio_base64,
                sample_rate=req.sample_rate,
                target_sr=16000,
            )
            audio_quality = assess_audio_quality(audio, fs=fs, language=req_lang)
            with get_inference_coordinator().acquire("diagnostic_stt"):
                stt_res = get_voice_router().stt_provider.transcribe(
                    b"",
                    language=req_lang,
                    sample_rate=fs,
                    audio_array=audio,
                    quality_report=audio_quality,
                )
            if stt_res.get("transcribed") and stt_res.get("transcript"):
                transcript = stt_res["transcript"]
        except InferenceBusyError as exc:
            return _inference_busy_response(req_lang, exc)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        finally:
            if audio is not None:
                zero_audio_buffer(audio)

    # ---------- NLU path (isolated empty med list, zero DB access) ----------
    nlu: Optional[Dict[str, Any]] = None
    if transcript:
        nlu = classify_multilingual_intent(transcript=transcript, language=req_lang, medications=[])

    # ---------- Generic non-personalized TTS check (optional) ----------
    tts_diag: Optional[Dict[str, Any]] = None
    if req.include_tts:
        ack_text = _DIAGNOSTIC_ACKS.get(req_lang, _DIAGNOSTIC_ACKS["en"])
        t_tts0 = _time.perf_counter()
        try:
            with get_inference_coordinator().acquire("diagnostic_tts"):
                tts_out = get_voice_router().tts_provider.synthesize(
                    text=ack_text,
                    language=req_lang,
                    pace=0.92,
                    codec="wav" if str(req.tts_codec).strip().lower() == "wav" else "mp3",
                    is_personalized=False,
                )
            tts_ms = round((_time.perf_counter() - t_tts0) * 1000.0, 2)
            tts_diag = {
                "ok": bool(tts_out.get("ok")),
                "provider": tts_out.get("provider"),
                "model": tts_out.get("model"),
                "codec": tts_out.get("codec"),
                "mime_type": tts_out.get("mime_type"),
                "tts_ms": tts_ms,
                "inference_ms": tts_out.get("inference_ms"),
                "cached": bool(tts_out.get("cached")),
                "duration_sec": tts_out.get("duration_sec"),
                "audio_bytes": tts_out.get("audio_bytes"),
                "audio_base64": tts_out.get("audio_base64"),
            }
        except InferenceBusyError as exc:
            return _inference_busy_response(req_lang, exc)
        except OfflineTTSError as exc:
            tts_diag = {
                "ok": False,
                "error_code": exc.error_code,
                "error": exc.message,
                "tts_ms": round((_time.perf_counter() - t_tts0) * 1000.0, 2),
            }

    elapsed_ms = round((_time.perf_counter() - t0) * 1000.0, 2)

    result.update({
        "transcript": transcript or "",
        "stt": {
            "provider": (stt_res or {}).get("provider"),
            "transcribed": stt_res.get("transcribed") if stt_res else None,
            "requested_language": req_lang,
            "detected_language": (stt_res or {}).get("detected_language"),
            "language_probability": (stt_res or {}).get("language_probability"),
            "stt_ms": (stt_res or {}).get("stt_ms"),
            "confidence": (stt_res or {}).get("confidence"),
            "cross_script_fallback": (stt_res or {}).get("cross_script_fallback", False),
            "error_code": (stt_res or {}).get("error_code"),
            "error": (stt_res or {}).get("error"),
            "model": (stt_res or {}).get("model"),
            "device": (stt_res or {}).get("device"),
        } if stt_res is not None else None,
        "audio_quality": {
            "duration_sec": (audio_quality or {}).get("duration_sec"),
            "rms_energy": (audio_quality or {}).get("rms_energy"),
            "voiced_duration_sec": (audio_quality or {}).get("voiced_duration_sec"),
            "primary_issue": (audio_quality or {}).get("primary_issue"),
            "acceptable_for_stt": (audio_quality or {}).get("acceptable_for_stt"),
            "signal_quality": (audio_quality or {}).get("signal_quality"),
        } if audio_quality is not None else None,
        "nlu": {
            "intent": (nlu or {}).get("intent"),
            "confidence": (nlu or {}).get("confidence"),
            "detected_language": (nlu or {}).get("detected_language"),
            "cross_script_phonetic": (nlu or {}).get("cross_script_phonetic"),
            "needs_clarification": (nlu or {}).get("needs_clarification"),
            "emergency_detected": (nlu or {}).get("emergency_detected"),
        } if nlu is not None else None,
        "tts": tts_diag,
        "total_ms": elapsed_ms,
    })
    return result


_TTS_CONTINUATIONS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_TTS_CONT_LOCK = threading.Lock()


def _split_first_tts_sentence(text: str) -> Tuple[str, str]:
    clean = (text or "").strip()
    if len(clean) < 55:
        return clean, ""
    parts = re.split(r"(?<=[.!?।])\s+", clean, maxsplit=1)
    if len(parts) == 2:
        first, rest = parts[0].strip(), parts[1].strip()
        if len(first) >= 12 and len(rest) >= 10:
            return first, rest
    return clean, ""


def _synthesize_inline_tts(
    *,
    text: str,
    language: str,
    codec: str = "mp3",
    is_personalized: bool = True,
    allow_early_chunk: bool = False,
) -> Tuple[Optional[Dict[str, Any]], float, float]:
    """Synthesizes TTS inline for /start and /turn; supports early first-sentence playback."""
    clean_txt = (text or "").strip()
    if not clean_txt:
        return None, 0.0, 0.0
    pref_codec = "wav" if str(codec or "mp3").strip().lower() == "wav" else "mp3"
    first_txt, rest_txt = _split_first_tts_sentence(clean_txt) if allow_early_chunk else (clean_txt, "")
    router = get_voice_router()
    t_q0 = time.perf_counter()
    try:
        with get_inference_coordinator().acquire("inline_tts"):
            q_wait_ms = round((time.perf_counter() - t_q0) * 1000.0, 2)
            t_s0 = time.perf_counter()
            if not router.is_sarvam_explicitly_enabled():
                out = router.tts_provider.synthesize(
                    text=first_txt,
                    language=language,
                    pace=0.92,
                    codec=pref_codec,
                    is_personalized=is_personalized,
                )
            else:
                out = get_tts_service().synthesize(
                    text=first_txt,
                    language=language,
                    pace=0.92,
                    codec=pref_codec,
                    is_personalized=is_personalized,
                )
            tts_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)
    except (InferenceBusyError, OfflineTTSError, TTSSynthesisError) as exc:
        q_wait_ms = round((time.perf_counter() - t_q0) * 1000.0, 2)
        err_code = getattr(exc, "error_code", "TTS_INLINE_UNAVAILABLE")
        return {
            "ok": False,
            "error_code": err_code,
            "detail": str(exc),
            "allow_native_fallback": getattr(exc, "allow_native_fallback", True),
            "silent_english_fallback": False,
        }, q_wait_ms, 0.0

    if rest_txt and out.get("ok"):
        token = f"ttsc_{uuid.uuid4().hex[:14]}"
        ev = threading.Event()
        current_vid = get_current_visitor_id()
        with _TTS_CONT_LOCK:
            now_mono = time.monotonic()
            expired = [k for k, v in _TTS_CONTINUATIONS.items() if now_mono > v["expires_at"]]
            for k in expired:
                _TTS_CONTINUATIONS.pop(k, None)
            while len(_TTS_CONTINUATIONS) >= 16:
                _TTS_CONTINUATIONS.popitem(last=False)
            _TTS_CONTINUATIONS[token] = {
                "event": ev,
                "expires_at": now_mono + 45.0,
                "payload": None,
                "visitor_id": current_vid,
            }

        def _bg_cont() -> None:
            payload: Dict[str, Any]
            try:
                with get_inference_coordinator().acquire("tts_continuation"):
                    if not router.is_sarvam_explicitly_enabled():
                        payload = router.tts_provider.synthesize(
                            text=rest_txt,
                            language=language,
                            pace=0.92,
                            codec=pref_codec,
                            is_personalized=is_personalized,
                        )
                    else:
                        payload = get_tts_service().synthesize(
                            text=rest_txt,
                            language=language,
                            pace=0.92,
                            codec=pref_codec,
                            is_personalized=is_personalized,
                        )
            except Exception as exc:
                payload = {"ok": False, "error_code": "TTS_CONTINUATION_FAILED", "detail": str(exc)}
            with _TTS_CONT_LOCK:
                slot = _TTS_CONTINUATIONS.get(token)
                if slot is not None:
                    slot["payload"] = payload
            ev.set()

        threading.Thread(target=_bg_cont, name=f"tts-cont-{token}", daemon=True).start()
        out["partial"] = True
        out["continuation_token"] = token
    else:
        out["partial"] = False
    return out, q_wait_ms, tts_ms


@app.get("/api/tts/continuation/{token}")
def get_tts_continuation(token: str):
    """Fetches & consumes bounded volatile second-sentence audio continuation in RAM."""
    with _TTS_CONT_LOCK:
        entry = _TTS_CONTINUATIONS.get(token)
    if entry is None:
        return {"ok": False, "reason": "EXPIRED_OR_CONSUMED"}
    if is_judge_demo_mode():
        curr_vid = get_current_visitor_id()
        if entry.get("visitor_id") and entry["visitor_id"] != curr_vid:
            raise HTTPException(status_code=404, detail="TTS continuation not found")
    entry["event"].wait(timeout=15.0)
    with _TTS_CONT_LOCK:
        popped = _TTS_CONTINUATIONS.pop(token, None)
    if not popped or popped.get("payload") is None:
        return {"ok": False, "reason": "TIMEOUT"}
    return popped["payload"]


@app.post("/api/voice/session/start")
def start_voice_session(req: VoiceSessionStartRequest):
    t0 = time.perf_counter()
    engine = VoiceConversationEngine(get_db())
    try:
        started = engine.start_session(patient_id=req.patient_id, mode=req.mode, language=req.language)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    nlu_db_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    q_wait_ms = 0.0
    tts_ms = 0.0
    if req.include_tts:
        tts_payload, q_wait_ms, tts_ms = _synthesize_inline_tts(
            text=started.get("assistant_reply", ""),
            language=started.get("language", "kn"),
            codec=req.tts_codec,
            is_personalized=True,
            allow_early_chunk=req.tts_early_chunk,
        )
        started["tts"] = tts_payload
    started["timings_ms"] = {
        "queue_wait_ms": q_wait_ms,
        "audio_decode_quality_ms": 0.0,
        "stt_ms": 0.0,
        "nlu_db_ms": nlu_db_ms,
        "tts_ms": tts_ms,
        "backend_total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return started


@app.patch("/api/voice/session/{session_id}/language")
def update_voice_session_language(session_id: str, req: SessionLanguageRequest):
    engine = VoiceConversationEngine(get_db())
    try:
        return engine.set_session_language(session_id=session_id, language=req.language)
    except ValueError as exc:
        code = 404 if "Unknown session_id" in str(exc) else 400
        raise HTTPException(status_code=code, detail=str(exc))


@app.post("/api/voice/session/{session_id}/turn")
def process_voice_turn(session_id: str, req: VoiceTurnRequest):
    t0 = time.perf_counter()
    db = get_db()
    session = db.get_voice_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Voice session not found")
    patient = db.get_patient(session["patient_id"])
    if not patient or not patient.get("consent_voice"):
        raise HTTPException(status_code=403, detail="Voice consent is required for this session")

    sess_lang = normalize_language_code(session.get("language"), fallback="kn") or "kn"
    effective_lang = normalize_language_code(req.language, fallback=sess_lang) or sess_lang

    transcript = clean_text(req.transcript, 1000) if req.transcript else None
    acoustic_summary: Optional[Dict[str, Any]] = None
    audio_quality: Optional[Dict[str, Any]] = None
    hesitation_assessment: Optional[Dict[str, Any]] = None
    stt_info: Optional[Dict[str, Any]] = None
    audio_sha256: Optional[str] = None
    queue_wait_ms = 0.0
    audio_decode_quality_ms = 0.0
    stt_ms = 0.0

    if not req.cancelled and (req.audio_samples is not None or req.audio_base64 is not None):
        import hashlib as _hashlib

        audio: Optional[np.ndarray] = None
        try:
            t_dec0 = time.perf_counter()
            audio, fs = decode_audio_payload(
                audio_samples=req.audio_samples,
                audio_base64=req.audio_base64,
                sample_rate=req.sample_rate,
                target_sr=16000,
            )
            if req.audio_base64:
                b64_clean = req.audio_base64.strip()
                if b64_clean.startswith("data:") and ";base64," in b64_clean[:96]:
                    b64_clean = b64_clean.split(";base64,", 1)[1]
                audio_sha256 = _hashlib.sha256(b64_clean.encode("ascii", errors="ignore")).hexdigest()
            elif len(audio) > 0:
                audio_sha256 = _hashlib.sha256(np.clip(audio[: min(len(audio), 480000)], -1.0, 1.0).tobytes()).hexdigest()

            audio_quality = assess_audio_quality(audio, fs=fs, language=effective_lang)
            audio_decode_quality_ms = round((time.perf_counter() - t_dec0) * 1000.0, 2)
            if not transcript:
                t_q0 = time.perf_counter()
                with get_inference_coordinator().acquire("voice_turn_stt"):
                    queue_wait_ms = round(queue_wait_ms + (time.perf_counter() - t_q0) * 1000.0, 2)
                    t_stt0 = time.perf_counter()
                    stt_info = get_voice_router().stt_provider.transcribe(
                        b"",
                        language=effective_lang,
                        sample_rate=fs,
                        audio_array=audio,
                        quality_report=audio_quality,
                    )
                    stt_ms = round((time.perf_counter() - t_stt0) * 1000.0, 2)
                if stt_info.get("transcribed") and stt_info.get("transcript"):
                    transcript = stt_info["transcript"]
            acoustic_summary = extract_acoustic_biomarkers(
                audio,
                fs=fs,
                response_latency_ms=req.response_latency_ms,
                zero_after_extract=False,
            )
        except InferenceBusyError as exc:
            return _inference_busy_response(effective_lang, exc)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        finally:
            if audio is not None:
                zero_audio_buffer(audio)

    if req.response_latency_ms is not None or acoustic_summary is not None:
        hesitation_assessment = evaluate_cognitive_hesitation(
            observed_latency_ms=req.response_latency_ms,
            vocal_jitter_pct=None,
            elder_profile_id=session["patient_id"],
            pause_duration_ms=acoustic_summary.get("pause_duration_ms", 0.0) if acoustic_summary else 0.0,
        )

    t_nlu0 = time.perf_counter()
    engine = VoiceConversationEngine(db)
    try:
        result = engine.process_turn(
            session_id=session_id,
            transcript=transcript,
            dtmf_digit=req.dtmf_digit,
            response_latency_ms=req.response_latency_ms,
            acoustic_summary=acoustic_summary,
            hesitation_assessment=hesitation_assessment,
            override_language=effective_lang,
            stt_info=stt_info,
            audio_sha256=audio_sha256,
            audio_quality=audio_quality,
            request_id=req.request_id,
            cancelled=req.cancelled,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    nlu_db_ms = round((time.perf_counter() - t_nlu0) * 1000.0, 2)

    if isinstance(result.get("nlu"), dict):
        if req.asr_confidence is not None:
            result["nlu"]["asr_confidence"] = round(float(req.asr_confidence), 3)
        elif stt_info and stt_info.get("confidence") is not None:
            result["nlu"]["asr_confidence"] = round(float(stt_info["confidence"]), 3)
    result["acoustic_summary"] = acoustic_summary
    result["audio_quality"] = audio_quality
    result["hesitation_assessment"] = hesitation_assessment
    if stt_info:
        result["stt_provider"] = stt_info

    tts_ms = 0.0
    if req.include_tts and not req.cancelled and result.get("assistant_reply"):
        tts_payload, tts_q_ms, tts_ms = _synthesize_inline_tts(
            text=result["assistant_reply"],
            language=result.get("reply_language") or effective_lang,
            codec=req.tts_codec,
            is_personalized=True,
            allow_early_chunk=req.tts_early_chunk,
        )
        queue_wait_ms = round(queue_wait_ms + tts_q_ms, 2)
        result["tts"] = tts_payload

    result["timings_ms"] = {
        "queue_wait_ms": queue_wait_ms,
        "audio_decode_quality_ms": audio_decode_quality_ms,
        "stt_ms": stt_ms,
        "nlu_db_ms": nlu_db_ms,
        "tts_ms": tts_ms,
        "tts_cache_hit": bool((result.get("tts") or {}).get("cached")) if isinstance(result.get("tts"), dict) else False,
        "backend_total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return result


@app.post("/api/stt/transcribe")
def transcribe_and_evaluate_semantic(req: SpeechToTextRequest):
    """
    Multilingual intent & medication entity extraction without hardcoded fake transcripts.
    Requires genuine spoken transcript, DTMF digit, or audio payload with configured STT.
    """
    db = get_db()
    patient = db.get_patient(req.patient_id)
    if patient and not patient.get("consent_voice"):
        raise HTTPException(status_code=403, detail="Voice processing consent required before transcription")
    meds = db.list_medications(req.patient_id)
    if req.expected_medicines:
        meds = [{"id": None, "name": m, "dosage": "", "slot": "Daily", "routine_anchor": ""} for m in req.expected_medicines]

    req_lang = normalize_language_code(req.language, fallback="kn") or "kn"
    transcript = clean_text(req.transcript, 1000) if req.transcript else ""
    stt_provider = "client_speech_api"
    stt_res: Optional[Dict[str, Any]] = None
    audio_quality: Optional[Dict[str, Any]] = None

    if not transcript and req.audio_base64:
        audio: Optional[np.ndarray] = None
        try:
            audio, fs = decode_audio_payload(audio_base64=req.audio_base64, sample_rate=req.sample_rate, target_sr=16000)
            audio_quality = assess_audio_quality(audio, fs=fs, language=req_lang)
            with get_inference_coordinator().acquire("stt_transcribe"):
                stt_res = get_voice_router().stt_provider.transcribe(
                    b"",
                    language=req_lang,
                    sample_rate=fs,
                    audio_array=audio,
                    quality_report=audio_quality,
                )
            stt_provider = stt_res["provider"]
            if stt_res.get("transcribed") and stt_res.get("transcript"):
                transcript = stt_res["transcript"]
            elif not req.dtmf_digit:
                return {
                    "status": "CLARIFICATION_NEEDED",
                    "stt_provider": stt_provider,
                    "stt_details": stt_res,
                    "audio_quality": audio_quality,
                    "reason": (audio_quality or {}).get("localized_message") or stt_res.get("note") or stt_res.get("error") or "Unable to transcribe audio",
                    "transcript": "",
                    "intent": "SILENCE_OR_EMPTY",
                    "needs_clarification": True,
                }
        except InferenceBusyError as exc:
            return _inference_busy_response(req_lang, exc)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        finally:
            if audio is not None:
                zero_audio_buffer(audio)

    nlu = classify_multilingual_intent(
        transcript=transcript,
        language=req_lang,
        medications=meds,
        dtmf_digit=req.dtmf_digit,
    )
    if stt_res and stt_res.get("confidence") is not None:
        nlu["asr_confidence"] = round(float(stt_res["confidence"]), 3)
    return {
        "status": "CLARIFICATION_NEEDED" if nlu["needs_clarification"] else "PROCESSED",
        "stt_provider": stt_provider,
        "stt_details": stt_res,
        "audio_quality": audio_quality,
        "language": req_lang,
        "transcript": transcript,
        "nlu": nlu,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


# --------------------------------------------------------------------------
# Modular Telephony Gateway & Webhooks (Twilio / Exotel / Voice Demo Fallback)
# --------------------------------------------------------------------------
@app.post("/api/telephony/call")
@app.post("/api/parent-enquiry/call")
def initiate_telephony_call(req: TelephonyCallRequest):
    db = get_db()
    patient = db.get_patient(req.patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail=f"Unknown patient_id: {req.patient_id}")
    if not patient.get("consent_voice"):
        raise HTTPException(status_code=403, detail="Voice call consent must be enabled first.")

    target_phone = req.phone_number or patient["phone"]
    language = (req.language or patient["language"] or "kn").lower()

    engine = VoiceConversationEngine(db)
    gateway = get_telephony_gateway()
    caps = gateway.get_capabilities()
    demo_or_live_mode = caps["active_mode"]

    session_start = engine.start_session(patient_id=patient["id"], mode=demo_or_live_mode, language=language)
    call_result = gateway.initiate_outbound_call(
        to_phone=target_phone,
        session_id=session_start["session_id"],
        language=language,
        preferred_provider=req.preferred_provider,
    )
    return {
        **call_result,
        "patient": patient,
        "language": language,
        "initial_prompt": session_start["assistant_reply"],
        "active_medication": session_start["active_medication"],
        "bcp47": session_start["bcp47"],
    }


@app.post("/api/telephony/twilio/voice")
@app.post("/voice-webhook")
async def twilio_voice_webhook(
    request: Request,
    session_id: Optional[str] = Query(default=None),
    patient_id: str = Query(default="amma_savithri"),
    language: Optional[str] = Query(default=None),
):
    db = get_db()
    engine = VoiceConversationEngine(db)
    gateway = get_telephony_gateway()
    if os.environ.get("SVARAPRANA_ENFORCE_TWILIO_SIGNATURE", "false").strip().lower() in ("1", "true", "yes"):
        form_data = dict(await request.form())
        sig = request.headers.get("X-Twilio-Signature")
        if not gateway.validate_twilio_signature(str(request.url), form_data, sig):
            raise HTTPException(status_code=403, detail="Invalid X-Twilio-Signature")

    if session_id and db.get_voice_session(session_id):
        session = db.get_voice_session(session_id)
        prompt = session["turns"][-1]["text"] if session and session["turns"] else "Hello, this is SvaraPrana."
        lang = session["language"] if session else (language or "kn")
        sid = session_id
    else:
        started = engine.start_session(patient_id=patient_id, mode="LIVE_TELEPHONY_TWILIO", language=language)
        sid = started["session_id"]
        prompt = started["assistant_reply"]
        lang = started["language"]

    gather_url = f"/api/telephony/twilio/gather?session_id={sid}"
    twiml = gateway.build_twiml_gather(prompt_text=prompt, language=lang, action_url=gather_url)
    return Response(content=twiml, media_type="application/xml")


@app.post("/api/telephony/twilio/gather")
@app.post("/process-response")
async def twilio_gather_webhook(
    request: Request,
    session_id: Optional[str] = Query(default=None),
    Digits: Optional[str] = Form(default=None),
    SpeechResult: Optional[str] = Form(default=None),
):
    db = get_db()
    engine = VoiceConversationEngine(db)
    gateway = get_telephony_gateway()
    if os.environ.get("SVARAPRANA_ENFORCE_TWILIO_SIGNATURE", "false").strip().lower() in ("1", "true", "yes"):
        form_data = dict(await request.form())
        sig = request.headers.get("X-Twilio-Signature")
        if not gateway.validate_twilio_signature(str(request.url), form_data, sig):
            raise HTTPException(status_code=403, detail="Invalid X-Twilio-Signature")

    if not session_id:
        started = engine.start_session(patient_id="amma_savithri", mode="LIVE_TELEPHONY_TWILIO", language="kn")
        session_id = started["session_id"]

    turn = engine.process_turn(
        session_id=session_id,
        transcript=SpeechResult,
        dtmf_digit=Digits,
    )
    is_done = turn["session"]["status"] in ("COMPLETED", "ENDED", "ESCALATED")
    twiml = gateway.build_twiml_gather(
        prompt_text=turn["assistant_reply"],
        language=turn["reply_language"],
        action_url=f"/api/telephony/twilio/gather?session_id={session_id}",
        hangup_after=is_done,
    )
    return Response(content=twiml, media_type="application/xml")


# --------------------------------------------------------------------------
# Static Assets & Multi-Platform Client Serving
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "public")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
ROOT_INDEX = os.path.join(BASE_DIR, "index.html")

if os.path.exists(ASSETS_DIR):
    app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")

if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


_NO_STORE_HEADERS = {"Cache-Control": "no-store, no-cache, must-revalidate"}


@app.get("/")
@app.get("/index.html")
def serve_index():
    if os.path.exists(ROOT_INDEX):
        return FileResponse(ROOT_INDEX, headers=_NO_STORE_HEADERS)
    return FileResponse(os.path.join(STATIC_DIR, "index.html"), headers=_NO_STORE_HEADERS)


@app.get("/favicon.ico")
@app.get("/favicon.png")
def serve_favicon():
    root_ico = os.path.join(BASE_DIR, "favicon.ico")
    if os.path.exists(root_ico):
        return FileResponse(root_ico, media_type="image/x-icon")
    root_favicon = os.path.join(BASE_DIR, "favicon.png")
    if os.path.exists(root_favicon):
        return FileResponse(root_favicon, media_type="image/png")
    return FileResponse(os.path.join(STATIC_DIR, "favicon.png"), media_type="image/png")


@app.get("/manifest.json")
def serve_manifest_json():
    root_manifest = os.path.join(BASE_DIR, "manifest.json")
    if os.path.exists(root_manifest):
        return FileResponse(root_manifest, media_type="application/manifest+json")
    return FileResponse(os.path.join(STATIC_DIR, "manifest.json"), media_type="application/manifest+json")


@app.get("/manifest.webmanifest")
def serve_manifest():
    return FileResponse(os.path.join(STATIC_DIR, "manifest.webmanifest"), media_type="application/manifest+json")


@app.get("/service-worker.js")
def serve_sw():
    root_sw = os.path.join(BASE_DIR, "service-worker.js")
    if os.path.exists(root_sw):
        return FileResponse(root_sw, media_type="application/javascript", headers=_NO_STORE_HEADERS)
    return FileResponse(os.path.join(STATIC_DIR, "service-worker.js"), media_type="application/javascript", headers=_NO_STORE_HEADERS)


@app.get("/SvaraPrana_Hackathon_Proposal.pdf")
def serve_proposal_pdf():
    pdf_path = os.path.join(BASE_DIR, "SvaraPrana_Hackathon_Proposal.pdf")
    if os.path.exists(pdf_path):
        return FileResponse(pdf_path, media_type="application/pdf", filename="SvaraPrana_Hackathon_Proposal.pdf")
    raise HTTPException(status_code=404, detail="Proposal PDF not found")


@app.get("/download/windows-launcher")
def download_windows_launcher():
    launcher_path = os.path.join(BASE_DIR, "SvaraPrana-Launcher.bat")
    if os.path.exists(launcher_path):
        return FileResponse(launcher_path, media_type="application/x-bat", filename="SvaraPrana-Launcher.bat")
    raise HTTPException(status_code=404, detail="Windows launcher script not bundled. Start via docker compose or server.py.")


@app.get("/download/app-release.apk")
def download_release_apk():
    apk_paths = [
        os.path.join(BASE_DIR, "build", "app", "outputs", "flutter-apk", "app-release.apk"),
        os.path.join(BASE_DIR, "app-release.apk"),
        os.path.join(BASE_DIR, "public", "app-release.apk"),
    ]
    for p in apk_paths:
        if os.path.exists(p):
            return FileResponse(p, media_type="application/vnd.android.package-archive", filename="SvaraPrana-app-release.apk")
    raise HTTPException(status_code=404, detail="Release APK not found. Compile with 'flutter build apk --release'.")


if os.path.exists(STATIC_DIR):
    app.mount("/public", StaticFiles(directory=STATIC_DIR), name="public_direct")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8010"))
    print("\n" + "=" * 70)
    print("SvaraPrana (स्वरप्राण) - Voice-First Healthcare Companion Server")
    print("Scaler × Wispr Flow Hackathon 2026")
    print("=" * 70)
    print(f"Web Interface : http://localhost:{port}")
    print(f"API Docs      : http://localhost:{port}/docs")
    print(f"System Health : http://localhost:{port}/api/system/health")
    print("=" * 70 + "\n")
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
