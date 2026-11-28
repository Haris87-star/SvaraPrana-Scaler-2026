"""
Comprehensive pytest integration & unit test suite for SvaraPrana.
Scaler × Wispr Flow Hackathon 2026
Covers acoustic DSP, multilingual voice turns, duplicate adherence protection,
reminders, caregiver-approved Jan Aushadhi refills, honest emergency simulation,
telephony gateway failover, DPDP consent/deletion, and input validation.
"""

from __future__ import annotations

import base64
import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

import storage.db as db_mod
from dsp.acoustic_features import extract_acoustic_biomarkers
from dsp.bayesian_latency import evaluate_cognitive_hesitation
from server import app
from voice.intent_nlu import classify_multilingual_intent


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Creates an isolated temporary SQLite database per test function with deterministic Morning clock."""
    db_file = tmp_path / "test_svaraprana.db"
    monkeypatch.setenv("SVARAPRANA_DB_PATH", str(db_file))
    monkeypatch.setenv("SVARAPRANA_ALLOW_TEST_CLOCK", "true")
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-28T08:15:00+05:30")
    for key in (
        "TWILIO_ACCOUNT_SID",
        "TWILIO_AUTH_TOKEN",
        "TWILIO_FROM_NUMBER",
        "EXOTEL_SID",
        "EXOTEL_API_KEY",
        "EXOTEL_API_TOKEN",
        "EXOTEL_FROM_NUMBER",
        "PUBLIC_BASE_URL",
        "OPENAI_API_KEY",
        "SARVAM_API_KEY",
        "SVARAPRANA_SARVAM_ENABLED",
        "SVARAPRANA_TTS_PROVIDER",
        "SVARAPRANA_PUBLIC_DEPLOY",
        "SVARAPRANA_API_AUTH_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)
    if db_mod._default_db is not None:
        db_mod._default_db.close()
    db_mod._default_db = None
    yield TestClient(app)
    if db_mod._default_db is not None:
        db_mod._default_db.close()
    db_mod._default_db = None


def _make_wav_base64(freq_hz: float = 170.0, duration_sec: float = 0.8, sample_rate: int = 16000) -> str:
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    tone = (0.55 * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(tone.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_system_health_and_branding(client: TestClient):
    resp = client.get("/api/system/health", headers={"Origin": "http://localhost:62487"})
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:62487"
    body = resp.json()
    assert body["service"] == "SvaraPrana Voice-First Eldercare Backend"
    assert body["event"] == "Scaler × Wispr Flow Hackathon 2026"
    assert set(body["supported_languages"]) == {"kn", "ta", "te", "hi", "en"}
    assert body["dpdp_privacy"]["audio_storage_policy"] == "EPHEMERAL_RAM_ZEROED_ZERO_DISK_WRITES"


def test_dsp_rejects_silence_and_processes_real_audio(client: TestClient):
    # Pure silence should NOT fabricate F0 or jitter
    silent = np.zeros(8000, dtype=np.float32)
    silent_res = extract_acoustic_biomarkers(silent, fs=16000)
    assert silent_res["signal_quality"] == "SILENT"
    assert silent_res["measurable"] is False
    assert silent_res["f0_hz"] is None
    assert silent_res["jitter_pct"] is None

    # Real WAV tone via API extracts measurable pitch and zeroes RAM buffer
    wav_b64 = _make_wav_base64(freq_hz=175.0, duration_sec=0.8, sample_rate=16000)
    api_res = client.post(
        "/api/dsp/analyze",
        json={"patient_id": "amma_savithri", "audio_base64": wav_b64, "sample_rate": 16000, "response_latency_ms": 520.0},
    )
    assert api_res.status_code == 200
    data = api_res.json()
    assert data["is_calibration_fixture"] is False
    assert data["biomarkers"]["measurable"] is True
    assert 160.0 <= data["biomarkers"]["f0_hz"] <= 190.0
    assert data["ephemeral_destruction_receipt"]["final_checksum"] == 0
    assert data["ephemeral_destruction_receipt"]["dpdp_compliant"] is True


def test_hesitation_never_claims_deception():
    res = evaluate_cognitive_hesitation(
        observed_latency_ms=2300.0,
        vocal_jitter_pct=2.8,
        pause_duration_ms=980.0,
        uncertain_utterance=True,
    )
    assert res["status"] == "HESITATION_GENTLE_FOLLOWUP"
    assert res["needs_clarification"] is True
    assert res["recommend_caregiver_followup"] is True
    assert "do not detect deception" in res["clinical_disclaimer"].lower()


@pytest.mark.parametrize(
    "text,lang,expected_intent",
    [
        ("ಹೌದು, ಬೆಳಗ್ಗೆ ತಗೊಂಡೆ", "kn", "CONFIRM_TAKEN"),
        ("ಇಲ್ಲ, ಇನ್ನೂ ತಗೊಂಡಿಲ್ಲ", "kn", "DENY_OR_SKIPPED"),
        ("ஆமாம் சாப்பிட்டேன்", "ta", "CONFIRM_TAKEN"),
        ("illa innu edukkalai", "ta", "DENY_OR_SKIPPED"),
        ("అవును వేసుకున్నాను", "te", "CONFIRM_TAKEN"),
        ("ఇంకా వేసుకోలేదు", "te", "DENY_OR_SKIPPED"),
        ("हाँ दवाई ले ली", "hi", "CONFIRM_TAKEN"),
        ("नहीं अभी नहीं ली", "hi", "DENY_OR_SKIPPED"),
        ("Yes I took my morning medicine", "en", "CONFIRM_TAKEN"),
        ("I haven't taken it yet", "en", "DENY_OR_SKIPPED"),
        ("maybe, I don't remember", "en", "UNCERTAIN_RESPONSE"),
        ("mattomme heli", "kn", "REPEAT_OR_CLARIFY"),
        ("medicine khatam ho gaya refill chahiye", "hi", "REFILL_REQUEST"),
        ("chest pain help me", "en", "EMERGENCY_SOS"),
        ("ಎದೆ ನೋವು ಆಂಬ್ಯುಲೆನ್ಸ್", "kn", "EMERGENCY_SOS"),
    ],
)
def test_multilingual_and_mixed_intent_classification(text: str, lang: str, expected_intent: str):
    out = classify_multilingual_intent(transcript=text, language=lang)
    assert out["intent"] == expected_intent


def test_voice_session_silence_dtmf_and_emergency(client: TestClient):
    start = client.post("/api/voice/session/start", json={"patient_id": "appa_ramaswamy", "language": "ta"})
    assert start.status_code == 200
    sess_id = start.json()["session_id"]

    # Turn 1: Silence triggers gentle retry without fake confirmation
    silence_turn = client.post(f"/api/voice/session/{sess_id}/turn", json={"transcript": ""})
    assert silence_turn.status_code == 200
    assert silence_turn.json()["nlu"]["intent"] == "SILENCE_OR_EMPTY"
    assert silence_turn.json()["adherence_logged"] == []

    # Turn 2: DTMF 0 triggers repeat/clarify, NOT emergency SOS
    repeat_turn = client.post(f"/api/voice/session/{sess_id}/turn", json={"dtmf_digit": "0"})
    assert repeat_turn.status_code == 200
    assert repeat_turn.json()["nlu"]["intent"] == "REPEAT_OR_CLARIFY"
    assert repeat_turn.json()["escalation"] is None

    # Turn 3: Real Tamil speech confirms active medication
    confirm_turn = client.post(
        f"/api/voice/session/{sess_id}/turn",
        json={"transcript": "ஆமாம் சாப்பிட்டேன்", "response_latency_ms": 510.0},
    )
    assert confirm_turn.status_code == 200
    assert confirm_turn.json()["nlu"]["intent"] == "CONFIRM_TAKEN"
    assert confirm_turn.json()["adherence_logged"][0]["status"] == "TAKEN_CONFIRMED"

    # Turn 4: Explicit emergency logs simulated Tier 3 escalation without fake GPS
    sos_turn = client.post(
        f"/api/voice/session/{sess_id}/turn",
        json={"transcript": "nenju vali help"},
    )
    assert sos_turn.status_code == 200
    esc = sos_turn.json()["escalation"]
    assert esc["tier"] == 3
    assert esc["ambulance_status"] == "SIMULATED_ONLY_CAREGIVER_MUST_DIAL_108"
    assert esc["location_source"] == "REGISTERED_ADDRESS_ONLY"
    assert esc["latitude"] is None and esc["longitude"] is None


def test_duplicate_adherence_prevention_and_reminders(client: TestClient):
    meds_before = client.get("/api/medications?patient_id=amma_savithri").json()["medications"]
    first_med = meds_before[0]
    initial_stock = first_med["tablets_remaining"]

    payload = {
        "patient_id": "amma_savithri",
        "medication_id": first_med["id"],
        "slot_name": first_med["slot"],
        "medication_name": f"{first_med['name']} {first_med['dosage']}",
        "status": "TAKEN_CONFIRMED",
        "confirmation_method": "pytest_check",
        "idempotency_key": "unique-dose-key-001",
    }
    r1 = client.post("/api/adherence/log", json=payload)
    assert r1.status_code == 200
    assert r1.json()["record"]["duplicate_prevented"] is False

    r2 = client.post("/api/adherence/log", json=payload)
    assert r2.status_code == 200
    assert r2.json()["record"]["duplicate_prevented"] is True

    meds_after = client.get("/api/medications?patient_id=amma_savithri").json()["medications"]
    updated_med = next(m for m in meds_after if m["id"] == first_med["id"])
    assert updated_med["tablets_remaining"] == initial_stock - first_med["daily_dosage"]

    # Reminder creation + COMPLETED transition
    rem = client.post(
        "/api/reminders",
        json={"patient_id": "amma_savithri", "title": "Hydration Check", "scheduled_time": "16:00"},
    )
    assert rem.status_code == 200
    rem_id = rem.json()["reminder"]["id"]
    patched = client.patch(f"/api/reminders/{rem_id}", json={"status": "COMPLETED"})
    assert patched.status_code == 200
    assert patched.json()["reminder"]["status"] == "COMPLETED"


def test_jan_aushadhi_refill_requires_caregiver_approval(client: TestClient):
    meds = client.get("/api/medications?patient_id=amma_savithri").json()["medications"]
    med = meds[0]
    create_resp = client.post(
        "/api/refills/request",
        json={
            "patient_id": "amma_savithri",
            "pharmacy_name": "Jan Aushadhi Kendra Indiranagar",
            "items": [
                {
                    "medication_id": med["id"],
                    "name": med["name"],
                    "pack_size": med["pack_size"],
                    "jan_aushadhi_price": med["jan_aushadhi_price"],
                    "retail_mrp": med["retail_mrp"],
                }
            ],
            "caregiver_name": "Harish Hari",
        },
    )
    assert create_resp.status_code == 200
    refill = create_resp.json()["refill_request"]
    assert refill["status"] == "PENDING_CAREGIVER_APPROVAL"
    assert refill["caregiver_approved"] == 0

    approve_resp = client.post(
        f"/api/refills/{refill['id']}/approve",
        json={"approved_by": "Harish Hari", "approve": True},
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["refill_request"]["status"] == "APPROVED_FOR_PHARMACY"
    assert approve_resp.json()["refill_request"]["caregiver_approved"] == 1


def test_honest_emergency_never_fabricates_gps(client: TestClient):
    no_gps = client.post(
        "/api/emergency/dispatch",
        json={"patient_id": "amma_savithri", "trigger_reason": "Simulated check without GPS", "is_simulation": True},
    )
    assert no_gps.status_code == 200
    body = no_gps.json()
    assert body["coordinates_available"] is False
    assert body["coordinates"] is None
    assert body["location_source"] == "REGISTERED_ADDRESS_ONLY"
    assert body["ambulance_confirmed"] is False

    with_gps = client.post(
        "/api/emergency/dispatch",
        json={
            "patient_id": "amma_savithri",
            "trigger_reason": "Simulated check with real device GPS",
            "latitude": 12.9784,
            "longitude": 77.6408,
            "location_source": "DEVICE_GPS",
            "is_simulation": True,
        },
    )
    assert with_gps.status_code == 200
    body2 = with_gps.json()
    assert body2["coordinates_available"] is True
    assert "12.978400" in body2["coordinates"]


def test_telephony_gateway_demo_vs_configured_twilio(client: TestClient, monkeypatch):
    demo_status = client.get("/api/telephony/status").json()
    assert demo_status["active_mode"] == "VOICE_DEMO_MODE"
    assert demo_status["live_telephony_available"] is False

    demo_call = client.post("/api/telephony/call", json={"patient_id": "amma_savithri", "language": "kn"})
    assert demo_call.status_code == 200
    assert demo_call.json()["is_live_cellular_call"] is False
    assert demo_call.json()["call_mode"] == "VOICE_DEMO_MODE"

    # Simulate configured Twilio credentials (webhook TwiML generation without external network call)
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC_TEST_SID")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "test_auth_token")
    monkeypatch.setenv("TWILIO_FROM_NUMBER", "+15005550006")
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://example.org")

    live_caps = client.get("/api/telephony/status").json()
    assert live_caps["active_mode"] == "LIVE_TELEPHONY_TWILIO"
    assert live_caps["live_telephony_available"] is True

    twiml_resp = client.post("/api/telephony/twilio/voice?session_id=demo_sess&language=hi")
    assert twiml_resp.status_code == 200
    assert "application/xml" in twiml_resp.headers["content-type"]
    assert "<Gather" in twiml_resp.text and 'language="hi-IN"' in twiml_resp.text


def test_consent_gating_validation_and_dpdp_deletion(client: TestClient):
    # Disable consent -> voice session & DSP telemetry blocked cleanly with 403
    consent_off = client.post(
        "/api/patients/amma_savithri/consent",
        json={"consent_voice": False, "consent_telemetry": False},
    )
    assert consent_off.status_code == 200

    blocked_voice = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "kn"})
    assert blocked_voice.status_code == 403

    blocked_stt = client.post("/api/stt/transcribe", json={"patient_id": "amma_savithri", "transcript": "yes"})
    assert blocked_stt.status_code == 403

    blocked_dsp = client.post(
        "/api/dsp/analyze",
        json={"patient_id": "amma_savithri", "audio_samples": [0.1] * 2000, "sample_rate": 16000},
    )
    assert blocked_dsp.status_code == 403

    # Input validation: invalid sample rate rejected with 422/400
    bad_sr = client.post("/api/dsp/analyze", json={"audio_samples": [0.1] * 100, "sample_rate": 1000})
    assert bad_sr.status_code in (400, 422)

    # DPDP Right to Erasure
    erased = client.delete("/api/patients/amma_savithri/data")
    assert erased.status_code == 200
    assert erased.json()["status"] == "ERASED"
    logs_after = client.get("/api/adherence/logs?patient_id=amma_savithri").json()["logs"]
    assert logs_after == []


def test_sarvam_tts_all_languages_cache_policy_and_failures(client: TestClient, monkeypatch, tmp_path):
    import types
    import voice.sarvam_tts as tts_mod
    from voice.sarvam_tts import ApiError

    monkeypatch.setattr(tts_mod, "load_dotenv", lambda *args, **kwargs: False)
    tts_mod._default_tts_service = None

    # 0. By default in Round 2 Phase 2, Sarvam is disabled & Edge TTS excluded
    default_status = client.get("/api/tts/status")
    assert default_status.status_code == 200
    assert default_status.json()["sarvam_enabled"] is False
    assert default_status.json()["edge_tts_excluded"] is True
    assert default_status.json()["paid_apis_enabled"] is False

    # Empty uncached model directory must fail gracefully with 503 & matching native fallback only (no downloads)
    monkeypatch.setenv("SVARAPRANA_MODEL_CACHE_DIR", str(tmp_path / "empty_cache"))
    default_synth = client.post(
        "/api/tts/synthesize",
        json={"text": "ನಮಸ್ಕಾರ ಅಮ್ಮ", "language": "kn", "patient_id": "amma_savithri"},
    )
    assert default_synth.status_code == 503
    assert default_synth.json()["error_code"] == "OFFLINE_TTS_MODEL_NOT_CACHED"
    assert default_synth.json()["silent_english_fallback"] is False
    assert default_synth.json()["allow_native_fallback"] is True

    # Enable optional Sarvam path explicitly for regression verification only
    monkeypatch.setenv("SVARAPRANA_SARVAM_ENABLED", "true")
    monkeypatch.setenv("SVARAPRANA_TTS_PROVIDER", "sarvam")

    # 1. Missing API key returns structured 503 with native fallback enabled and NO silent English fallback
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    status_missing = client.get("/api/tts/status")
    assert status_missing.status_code == 200
    assert status_missing.json()["sarvam_configured"] is False
    assert status_missing.json()["privacy_policy"]["silent_english_fallback_disabled"] is True

    missing_resp = client.post(
        "/api/tts/synthesize",
        json={"text": "ನಮಸ್ಕಾರ ಅಮ್ಮ", "language": "kn", "patient_id": "amma_savithri"},
    )
    assert missing_resp.status_code == 503
    missing_body = missing_resp.json()
    assert missing_body["error_code"] == "SARVAM_KEY_MISSING"
    assert missing_body["allow_native_fallback"] is True
    assert missing_body["silent_english_fallback"] is False
    assert any(0x0C80 <= ord(ch) <= 0x0CFF for ch in missing_body["localized_notice"])

    # 2. Successful mocked synthesis across all 5 languages + generic vs personalized cache behavior
    monkeypatch.setenv("SARVAM_API_KEY", "sk_test_secret_value_123")
    calls = []
    fake_mp3_b64 = base64.b64encode(b"ID3" + b"\x00" * 240).decode("ascii")

    class _FakeTTS:
        def convert(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(request_id=f"req_{len(calls)}", audios=[fake_mp3_b64])

    class _FakeClient:
        def __init__(self, **kwargs):
            self.text_to_speech = _FakeTTS()

    monkeypatch.setattr(tts_mod, "SarvamAI", _FakeClient)

    expected_locales = {
        "kn": ("kn-IN", "ನಮಸ್ಕಾರ, ದಯವಿಟ್ಟು ಮಾತ್ರೆ ತೆಗೆದುಕೊಳ್ಳಿ."),
        "ta": ("ta-IN", "வணக்கம், காலை மருந்து சாப்பிட்டீர்களா?"),
        "te": ("te-IN", "నమస్కారం, ఉదయం మందు వేసుకున్నారా?"),
        "hi": ("hi-IN", "नमस्ते, क्या आपने सुबह की दवाई ली?"),
        "en": ("en-IN", "Hello, did you take your morning tablet?"),
    }
    for lang, (expected_bcp47, sample_text) in expected_locales.items():
        r = client.post(
            "/api/tts/synthesize",
            json={"text": sample_text, "language": lang, "patient_id": "amma_savithri", "is_personalized": True},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["provider"] == "sarvam_bulbul"
        assert body["model"] == "bulbul:v4-flash"
        assert body["language_code"] == expected_bcp47
        assert body["audio_bytes"] >= 128
        assert body["cached"] is False

    # Personalized repeat MUST NOT hit RAM cache
    r_pers_repeat = client.post(
        "/api/tts/synthesize",
        json={"text": expected_locales["kn"][1], "language": "kn", "patient_id": "amma_savithri", "is_personalized": True},
    )
    assert r_pers_repeat.status_code == 200
    assert r_pers_repeat.json()["cached"] is False
    assert len(calls) == 6

    # Non-personalized generic phrase SHOULD cache in volatile RAM
    r_gen_1 = client.post(
        "/api/tts/synthesize",
        json={"text": "ದಯವಿಟ್ಟು ಮತ್ತೊಮ್ಮೆ ಹೇಳಿ.", "language": "kn", "is_personalized": False},
    )
    r_gen_2 = client.post(
        "/api/tts/synthesize",
        json={"text": "ದಯವಿಟ್ಟು ಮತ್ತೊಮ್ಮೆ ಹೇಳಿ.", "language": "kn", "is_personalized": False},
    )
    assert r_gen_1.status_code == 200 and r_gen_1.json()["cached"] is False
    assert r_gen_2.status_code == 200 and r_gen_2.json()["cached"] is True
    assert len(calls) == 7

    # 3. Consent blocked (403) before any Sarvam call
    client.post("/api/patients/amma_savithri/consent", json={"consent_voice": False, "consent_telemetry": True})
    blocked = client.post(
        "/api/tts/synthesize",
        json={"text": "ನಮಸ್ಕಾರ", "language": "kn", "patient_id": "amma_savithri"},
    )
    assert blocked.status_code == 403
    assert len(calls) == 7
    client.post("/api/patients/amma_savithri/consent", json={"consent_voice": True, "consent_telemetry": True})

    # 4. Invalid API key (401) & redaction + Quota exhausted (429) + Bounded retries (503)
    class _AuthFailTTS:
        def convert(self, **kwargs):
            raise ApiError(status_code=401, body={"message": "Bad key sk_test_secret_value_123"})

    class _AuthFailClient:
        def __init__(self, **kwargs):
            self.text_to_speech = _AuthFailTTS()

    monkeypatch.setattr(tts_mod, "SarvamAI", _AuthFailClient)
    auth_fail = client.post("/api/tts/synthesize", json={"text": "ನಮಸ್ಕಾರ", "language": "kn"})
    assert auth_fail.status_code == 401
    assert auth_fail.json()["error_code"] == "INVALID_API_KEY"
    assert auth_fail.json()["allow_native_fallback"] is True
    assert "sk_test_secret_value_123" not in auth_fail.text

    class _QuotaFailTTS:
        def convert(self, **kwargs):
            raise ApiError(status_code=429, body={"message": "Rate limit exceeded"})

    class _QuotaFailClient:
        def __init__(self, **kwargs):
            self.text_to_speech = _QuotaFailTTS()

    monkeypatch.setattr(tts_mod, "SarvamAI", _QuotaFailClient)
    quota_fail = client.post("/api/tts/synthesize", json={"text": "வணக்கம்", "language": "ta"})
    assert quota_fail.status_code == 429
    assert quota_fail.json()["error_code"] == "QUOTA_EXHAUSTED"

    class _NoCreditsFailTTS:
        def convert(self, **kwargs):
            raise ApiError(status_code=402, body={"error": {"message": "No credits available.", "code": "insufficient_quota_error"}})

    class _NoCreditsFailClient:
        def __init__(self, **kwargs):
            self.text_to_speech = _NoCreditsFailTTS()

    monkeypatch.setattr(tts_mod, "SarvamAI", _NoCreditsFailClient)
    no_credits = client.post("/api/tts/synthesize", json={"text": "ಹೌದು ತಗೊಂಡೆ", "language": "kn"})
    assert no_credits.status_code == 402
    assert no_credits.json()["error_code"] == "QUOTA_EXHAUSTED"
    assert no_credits.json()["allow_native_fallback"] is True

    monkeypatch.setattr(tts_mod.time, "sleep", lambda _s: None)
    net_attempts = {"count": 0}

    class _NetFailTTS:
        def convert(self, **kwargs):
            net_attempts["count"] += 1
            raise RuntimeError("Simulated socket timeout with sk_test_secret_value_123")

    class _NetFailClient:
        def __init__(self, **kwargs):
            self.text_to_speech = _NetFailTTS()

    monkeypatch.setattr(tts_mod, "SarvamAI", _NetFailClient)
    net_fail = client.post("/api/tts/synthesize", json={"text": "నమస్కారం", "language": "te"})
    assert net_fail.status_code == 503
    assert net_fail.json()["error_code"] == "SARVAM_NETWORK_ERROR"
    assert net_attempts["count"] == 3
    assert "sk_test_secret_value_123" not in net_fail.text

    # 5. Daily request budget limit enforcement & unsupported language validation
    monkeypatch.setattr(tts_mod, "SarvamAI", _FakeClient)
    monkeypatch.setenv("SARVAM_TTS_MAX_REQUESTS_PER_DAY", "7")
    cap_resp = client.post("/api/tts/synthesize", json={"text": "नमस्ते", "language": "hi"})
    assert cap_resp.status_code == 429
    assert cap_resp.json()["error_code"] == "LOCAL_DAILY_LIMIT_EXCEEDED"

    bad_lang = client.post("/api/tts/synthesize", json={"text": "Bonjour", "language": "fr"})
    assert bad_lang.status_code == 400
    assert bad_lang.json()["error_code"] == "UNSUPPORTED_LANGUAGE"
    assert bad_lang.json()["allow_native_fallback"] is False
    tts_mod._default_tts_service = None


@pytest.mark.parametrize(
    "lang,unicode_range,confirm_text,deny_text,unclear_text,refill_text,sos_text",
    [
        ("kn", (0x0C80, 0x0CFF), "ಹೌದು, ಮಾತ್ರೆ ತಗೊಂಡೆ", "ಇಲ್ಲ ಇನ್ನೂ ತಗೊಂಡಿಲ್ಲ", "ಗೊತ್ತಿಲ್ಲ ಸ್ವಲ್ಪ ಅನುಮಾನ", "ಮಾತ್ರೆ ಖಾಲಿ ಆಗಿದೆ ರೀಫಿಲ್ ಬೇಕು", "ಎದೆ ನೋವು ಸಹಾಯ ಮಾಡಿ"),
        ("ta", (0x0B80, 0x0BFF), "ஆமாம் சாப்பிட்டேன்", "இல்ல இன்னும் எடுக்கல", "தெரியல சந்தேகமா இருக்கு", "மாத்திரை முடிஞ்சு போச்சு ரீஃபில் வேணும்", "நெஞ்சு வலி உதவி செய்யுங்கள்"),
        ("te", (0x0C00, 0x0C7F), "అవును మందు వేసుకున్నాను", "ఇంకా వేసుకోలేదు", "తెలియదు గుర్తులేదు", "మాత్రలు అయిపోయాయి రీఫిల్ కావాలి", "ఛాతీ నొప్పి సహాయం చేయండి"),
        ("hi", (0x0900, 0x097F), "हाँ दवाई ले ली है", "नहीं अभी नहीं ली", "पता नहीं याद नहीं आ रहा", "दवाई खत्म हो गई रीफिल चाहिए", "सीने में दर्द मदद कीजिए"),
        ("en", (0x0041, 0x007A), "Yes I took my morning tablet", "No I skipped it today", "Maybe I am not sure", "My tablets finished need a refill", "Chest pain help me immediately"),
    ],
)
def test_complete_multilingual_conversations_and_independent_languages(
    client: TestClient,
    lang: str,
    unicode_range,
    confirm_text: str,
    deny_text: str,
    unclear_text: str,
    refill_text: str,
    sos_text: str,
):
    lo, hi = unicode_range

    def _has_target_script(s: str) -> bool:
        return any(lo <= ord(ch) <= hi for ch in s)

    # Independent caregiver UI language vs elder spoken language
    lang_upd = client.patch(
        "/api/patients/amma_savithri/languages",
        json={"elder_language": lang, "caregiver_language": "en" if lang != "en" else "hi"},
    )
    assert lang_upd.status_code == 200
    assert lang_upd.json()["patient"]["language"] == lang
    assert lang_upd.json()["patient"]["caregiver_language"] == ("en" if lang != "en" else "hi")

    start = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": lang})
    assert start.status_code == 200
    sess_id = start.json()["session_id"]
    greeting = start.json()["assistant_reply"]
    assert _has_target_script(greeting)
    if lang != "en":
        assert "your caregiver" not in greeting.lower()

    for spoken, expected_intent in [
        (unclear_text, "UNCERTAIN_RESPONSE"),
        (deny_text, "DENY_OR_SKIPPED"),
        (refill_text, "REFILL_REQUEST"),
        (confirm_text, "CONFIRM_TAKEN"),
        ("", "SILENCE_OR_EMPTY"),
        (sos_text, "EMERGENCY_SOS"),
    ]:
        turn = client.post(
            f"/api/voice/session/{sess_id}/turn",
            json={"transcript": spoken, "language": lang, "asr_confidence": 0.91},
        )
        assert turn.status_code == 200
        data = turn.json()
        assert data["reply_language"] == lang
        assert data["nlu"]["intent"] == expected_intent
        assert _has_target_script(data["assistant_reply"])
        if lang != "en":
            assert "your caregiver" not in data["assistant_reply"].lower()


def test_live_mid_session_language_switch_without_restart(client: TestClient):
    start = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "kn"})
    assert start.status_code == 200
    sess_id = start.json()["session_id"]

    # Switch mid-session from Kannada -> Telugu without starting a new session
    switched = client.patch(f"/api/voice/session/{sess_id}/language", json={"language": "te"})
    assert switched.status_code == 200
    assert switched.json()["session_id"] == sess_id
    assert switched.json()["language"] == "te"
    assert any(0x0C00 <= ord(ch) <= 0x0C7F for ch in switched.json()["assistant_reply"])

    # Subsequent turn on the same session responds in Telugu and handles audio_samples cleanly
    samples = (0.3 * np.sin(2.0 * np.pi * 165.0 * np.linspace(0, 0.5, 8000))).tolist()
    turn = client.post(
        f"/api/voice/session/{sess_id}/turn",
        json={"transcript": "అవును వేసుకున్నాను", "audio_samples": samples, "sample_rate": 16000, "asr_confidence": 0.88},
    )
    assert turn.status_code == 200
    assert turn.json()["reply_language"] == "te"
    assert any(0x0C00 <= ord(ch) <= 0x0C7F for ch in turn.json()["assistant_reply"])


def test_phase1_medication_bugs_soft_delete_and_stock_transitions(client: TestClient):
    # 1. Omitted tablets_remaining (defaults to None in Pydantic) succeeds and equals pack_size
    add_res = client.post(
        "/api/medications",
        json={
            "patient_id": "amma_savithri",
            "name": "Amlodipine",
            "dosage": "5mg",
            "slot": "Morning",
            "scheduled_time": "08:30",
        },
    )
    assert add_res.status_code == 200
    med = add_res.json()["medication"]
    assert med["pack_size"] == 30
    assert med["tablets_remaining"] == 30
    med_id = med["id"]

    # 2. Invalid whitespace name or bad slot rejected cleanly with 422
    bad_name = client.post(
        "/api/medications",
        json={"patient_id": "amma_savithri", "name": "   ", "dosage": "5mg", "slot": "Morning"},
    )
    assert bad_name.status_code == 422
    bad_slot = client.post(
        "/api/medications",
        json={"patient_id": "amma_savithri", "name": "Calcium", "dosage": "500mg", "slot": "Midnight"},
    )
    assert bad_slot.status_code == 422

    # 3. Soft-delete then re-add same medication & slot (even different case) must succeed without IntegrityError
    del_res = client.delete(f"/api/medications/{med_id}")
    assert del_res.status_code == 200
    readd_res = client.post(
        "/api/medications",
        json={
            "patient_id": "amma_savithri",
            "name": "amlodipine",
            "dosage": "5mg",
            "slot": "morning",
            "pack_size": 14,
            "daily_dosage": 2,
        },
    )
    assert readd_res.status_code == 200
    readded = readd_res.json()["medication"]
    assert readded["tablets_remaining"] == 14
    readded_id = readded["id"]

    # 4. Ambiguous / invalid adherence states NEVER mark taken_today=True or decrement tablets
    bad_status = client.post(
        "/api/adherence/log",
        json={
            "patient_id": "amma_savithri",
            "medication_id": readded_id,
            "medication_name": "amlodipine 5mg",
            "status": "BOGUS_STATUS",
        },
    )
    assert bad_status.status_code == 422

    uncertain_log = client.post(
        "/api/adherence/log",
        json={
            "patient_id": "amma_savithri",
            "medication_id": readded_id,
            "medication_name": "amlodipine 5mg",
            "status": "UNCERTAIN_NEEDS_FOLLOWUP",
        },
    )
    assert uncertain_log.status_code == 200
    meds_now = client.get("/api/medications?patient_id=amma_savithri").json()["medications"]
    cur = next(m for m in meds_now if m["id"] == readded_id)
    assert cur["taken_today"] is False
    assert cur["tablets_remaining"] == 14

    # 5. Same-day transition UNCERTAIN_NEEDS_FOLLOWUP -> TAKEN_CONFIRMED decrements stock once;
    #    duplicate TAKEN_CONFIRMED -> TAKEN_CONFIRMED is prevented; undo -> SKIPPED_OR_PENDING restores stock.
    confirm_log = client.post(
        "/api/adherence/log",
        json={
            "patient_id": "amma_savithri",
            "medication_id": readded_id,
            "medication_name": "amlodipine 5mg",
            "status": "TAKEN_CONFIRMED",
        },
    )
    assert confirm_log.status_code == 200
    assert confirm_log.json()["record"]["duplicate_prevented"] is False
    meds_after = client.get("/api/medications?patient_id=amma_savithri").json()["medications"]
    cur = next(m for m in meds_after if m["id"] == readded_id)
    assert cur["taken_today"] is True
    assert cur["tablets_remaining"] == 12

    dup_confirm = client.post(
        "/api/adherence/log",
        json={
            "patient_id": "amma_savithri",
            "medication_id": readded_id,
            "medication_name": "amlodipine 5mg",
            "status": "TAKEN_CONFIRMED",
        },
    )
    assert dup_confirm.status_code == 200
    assert dup_confirm.json()["record"]["duplicate_prevented"] is True

    undo_log = client.post(
        "/api/adherence/log",
        json={
            "patient_id": "amma_savithri",
            "medication_id": readded_id,
            "medication_name": "amlodipine 5mg",
            "status": "SKIPPED_OR_PENDING",
        },
    )
    assert undo_log.status_code == 200
    meds_restored = client.get("/api/medications?patient_id=amma_savithri").json()["medications"]
    cur = next(m for m in meds_restored if m["id"] == readded_id)
    assert cur["taken_today"] is False
    assert cur["tablets_remaining"] == 14


def test_phase1_voice_interfaces_guardrails_security_and_docker_config(client: TestClient, monkeypatch):
    import os
    import yaml
    from voice.providers import Phase1OfflineSTTPlaceholder, Phase1OfflineTTSPlaceholder, get_voice_router

    # Offline Phase 1 placeholders refuse to fabricate speech or transcripts
    stt_p = Phase1OfflineSTTPlaceholder()
    tts_p = Phase1OfflineTTSPlaceholder()
    with pytest.raises(NotImplementedError):
        stt_p.transcribe(b"\x00\x01", language="kn")
    with pytest.raises(NotImplementedError):
        tts_p.synthesize(text="ನಮಸ್ಕಾರ", language="kn")

    health = client.get("/api/system/health").json()
    assert health["paid_apis_enabled"] is False
    assert health["edge_tts_excluded"] is True
    assert health["secret_free_startup"] is True
    assert get_voice_router().get_tts_status()["sarvam_enabled"] is False

    # Medical dosage advice request refuses cleanly and never logs dose taken
    start = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "kn"})
    sess_id = start.json()["session_id"]
    med_q = client.post(
        f"/api/voice/session/{sess_id}/turn",
        json={"transcript": "Should I double dose my tablet today?"},
    )
    assert med_q.status_code == 200
    assert med_q.json()["nlu"]["intent"] == "MEDICAL_ADVICE_REQUESTED"
    assert med_q.json()["adherence_logged"] == []

    # Hesitant acoustic speech triggers clarification and never marks taken_today=True
    wav_b64 = _make_wav_base64(freq_hz=175.0, duration_sec=0.8, sample_rate=16000)
    hesitant_turn = client.post(
        f"/api/voice/session/{sess_id}/turn",
        json={"transcript": "yes", "audio_base64": wav_b64, "sample_rate": 16000, "response_latency_ms": 3800.0},
    )
    assert hesitant_turn.status_code == 200
    if hesitant_turn.json()["adherence_logged"]:
        assert hesitant_turn.json()["adherence_logged"][0]["status"] != "TAKEN_CONFIRMED"

    # Public deployment safety guard: / and /api/system/health remain secret-free, patient APIs gated
    monkeypatch.setenv("SVARAPRANA_PUBLIC_DEPLOY", "true")
    monkeypatch.delenv("SVARAPRANA_API_AUTH_TOKEN", raising=False)
    assert client.get("/").status_code == 200
    assert client.get("/api/system/health").status_code == 200
    assert client.get("/api/patients").status_code == 503

    monkeypatch.setenv("SVARAPRANA_API_AUTH_TOKEN", "round2-secret-token")
    assert client.get("/api/patients").status_code == 401
    assert client.get("/api/patients", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/patients", headers={"Authorization": "Bearer round2-secret-token"}).status_code == 200

    # Docker Compose & .dockerignore checks
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root_dir, "docker-compose.yml"), "r", encoding="utf-8") as f:
        dc = yaml.safe_load(f)
    svc = dc["services"]["svaraprana"]
    assert "${SVARAPRANA_PORT:-8010}:8000" in svc["ports"]
    assert "./data:/app/data" in svc["volumes"]
    assert "./model_cache:/app/model_cache" in svc["volumes"]
    assert svc["environment"]["SVARAPRANA_SARVAM_ENABLED"] == "false"

    with open(os.path.join(root_dir, ".dockerignore"), "r", encoding="utf-8") as f:
        di = f.read()
    for excluded in ("*.apk", "download", "flutter", "build", ".venv", ".git"):
        assert excluded in di


def test_phase2_local_tts_all_five_languages_privacy_and_validation(client: TestClient, monkeypatch, tmp_path):
    from voice.model_registry import inspect_all_models

    # Start clean uncached state verification (must never auto-download)
    empty_cache = tmp_path / "no_models"
    monkeypatch.setenv("SVARAPRANA_MODEL_CACHE_DIR", str(empty_cache))
    health_uncached = client.get("/api/system/health").json()
    assert health_uncached["tts"]["ready"] is False
    assert health_uncached["stt"]["ready"] is False
    assert health_uncached["secret_free_startup"] is True

    # Switch back to real workspace model_cache for genuine 5-language verification
    monkeypatch.delenv("SVARAPRANA_MODEL_CACHE_DIR", raising=False)
    inv = inspect_all_models()
    if not inv["tts"]["all_languages_ready"]:
        pytest.skip("model_cache weights not present on this host")

    samples = {
        "kn": ("ai4bharat/vits_rasa_13", "kn-IN", "ನಮಸ್ಕಾರ ಅಮ್ಮ, ನೀವು 500 mg ಮಾತ್ರೆ ತೆಗೆದುಕೊಂಡಿದ್ದೀರಾ?"),
        "ta": ("ai4bharat/vits_rasa_13", "ta-IN", "வணக்கம் அம்மா, இன்று காலை 500 mg மாத்திரை சாப்பிட்டீர்களா?"),
        "te": ("ai4bharat/vits_rasa_13", "te-IN", "నమస్కారం అమ్మ, మీరు 500 mg మాత్ర వేసుకున్నారా?"),
        "hi": ("hexgrad/Kokoro-82M", "hi-IN", "नमस्ते अम्मा, क्या आपने आज सुबह की 500 mg दवाई ली है?"),
        "en": ("hexgrad/Kokoro-82M", "en-IN", "Good morning Amma, did you take your 500 mg tablet at 08:00 AM?"),
    }
    for lang, (expected_model, expected_bcp47, text) in samples.items():
        r = client.post(
            "/api/tts/synthesize",
            json={"text": text, "language": lang, "patient_id": "amma_savithri", "codec": "mp3", "is_personalized": True},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["provider"] == "local_offline_tts"
        assert body["model"] == expected_model
        assert body["language"] == lang
        assert body["language_code"] == expected_bcp47
        assert body["silent_english_fallback"] is False
        assert body["cached"] is False
        assert body["audio_bytes"] >= 1024
        audio_bytes = base64.b64decode(body["audio_base64"])
        assert len(audio_bytes) == body["audio_bytes"]

    # Personalized repeat stays uncached in RAM
    r_pers2 = client.post(
        "/api/tts/synthesize",
        json={"text": samples["en"][2], "language": "en", "patient_id": "amma_savithri", "is_personalized": True},
    )
    assert r_pers2.status_code == 200
    assert r_pers2.json()["cached"] is False

    # Non-personalized generic phrase caches in volatile RAM on 2nd call
    r_gen1 = client.post(
        "/api/tts/synthesize",
        json={"text": "ದಯವಿಟ್ಟು ಮತ್ತೊಮ್ಮೆ ಹೇಳಿ.", "language": "kn", "is_personalized": False},
    )
    r_gen2 = client.post(
        "/api/tts/synthesize",
        json={"text": "ದಯವಿಟ್ಟು ಮತ್ತೊಮ್ಮೆ ಹೇಳಿ.", "language": "kn", "is_personalized": False},
    )
    assert r_gen1.status_code == 200 and r_gen2.status_code == 200
    assert r_gen1.json()["cached"] is False
    assert r_gen2.json()["cached"] is True

    # Empty text rejected cleanly
    empty_res = client.post(
        "/api/tts/synthesize",
        json={"text": "   ", "language": "hi", "patient_id": "amma_savithri"},
    )
    assert empty_res.status_code == 400


def test_phase2_audio_decoding_silence_guard_and_end_to_end_stt_nlu(client: TestClient, monkeypatch, tmp_path):
    import io
    import av
    from voice.model_registry import inspect_all_models
    from dsp.acoustic_features import decode_audio_bytes

    # 1. Over-30s audio payload rejected cleanly with 400
    long_wav_buf = io.BytesIO()
    with wave.open(long_wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x00\x00" * (8000 * 32))
    start = client.post("/api/voice/session/start", json={"patient_id": "appa_ramaswamy", "language": "en"})
    assert start.status_code == 200
    sess_id = start.json()["session_id"]

    over_limit = client.post(
        f"/api/voice/session/{sess_id}/turn",
        json={"audio_base64": base64.b64encode(long_wav_buf.getvalue()).decode("ascii"), "sample_rate": 8000},
    )
    assert over_limit.status_code == 400

    # 2. Pure digital silence MUST return SILENCE_DETECTED and NEVER log medication taken
    silence_buf = io.BytesIO()
    with wave.open(silence_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000)
    silence_res = client.post(
        f"/api/voice/session/{sess_id}/turn",
        json={"audio_base64": base64.b64encode(silence_buf.getvalue()).decode("ascii"), "sample_rate": 16000},
    )
    assert silence_res.status_code == 200
    s_body = silence_res.json()
    assert s_body["nlu"]["intent"] == "SILENCE_OR_EMPTY"
    assert s_body["adherence_logged"] == []
    assert s_body["stt_provider"]["transcribed"] is False
    assert s_body["stt_provider"]["error_code"] == "SILENCE_DETECTED"

    # 3. Uncached STT fails gracefully without fabricating transcript
    monkeypatch.setenv("SVARAPRANA_MODEL_CACHE_DIR", str(tmp_path / "empty_stt"))
    wav_b64 = _make_wav_base64(freq_hz=175.0, duration_sec=0.8, sample_rate=16000)
    uncached_stt = client.post(
        "/api/stt/transcribe",
        json={"patient_id": "appa_ramaswamy", "audio_base64": wav_b64, "language": "en"},
    )
    assert uncached_stt.status_code == 200
    assert uncached_stt.json()["intent"] == "SILENCE_OR_EMPTY"
    assert uncached_stt.json()["stt_details"]["error_code"] == "STT_MODEL_NOT_CACHED"
    monkeypatch.delenv("SVARAPRANA_MODEL_CACHE_DIR", raising=False)

    inv = inspect_all_models()
    if not (inv["stt"]["cached"] and inv["tts"]["all_languages_ready"]):
        pytest.skip("Offline STT/TTS models not cached on host")

    # 4. Real end-to-end TTS -> compressed Ogg/Opus -> PyAV decode -> Faster-Whisper STT -> NLU -> SQLite adherence
    before_ov = client.get("/api/patients/appa_ramaswamy/overview").json()
    before_stock = next(m for m in before_ov["medications"] if "amlodipine" in m["name"].lower())["tablets_remaining"]

    tts_aff = client.post(
        "/api/tts/synthesize",
        json={
            "text": "Yes, I took my morning Amlodipine tablet today.",
            "language": "en",
            "patient_id": "appa_ramaswamy",
            "codec": "wav",
            "is_personalized": True,
        },
    )
    assert tts_aff.status_code == 200
    wav_raw = base64.b64decode(tts_aff.json()["audio_base64"])
    pcm_f32, sr = decode_audio_bytes(wav_raw)
    ogg_buf = io.BytesIO()
    with av.open(ogg_buf, mode="w", format="ogg") as container:
        stream = container.add_stream("libopus", rate=48000)
        stream.layout = "mono"
        resamp = av.AudioResampler(format="s16", layout="mono", rate=48000)
        pcm_i16 = (np.clip(pcm_f32, -1.0, 1.0) * 32767.0).astype(np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(pcm_i16, format="s16", layout="mono")
        frame.sample_rate = sr
        for rf in resamp.resample(frame):
            for pkt in stream.encode(rf):
                container.mux(pkt)
        for rf in resamp.resample(None):
            for pkt in stream.encode(rf):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)

    ogg_b64 = base64.b64encode(ogg_buf.getvalue()).decode("ascii")
    turn_res = client.post(
        f"/api/voice/session/{sess_id}/turn",
        json={"audio_base64": ogg_b64, "sample_rate": 48000, "response_latency_ms": 520.0},
    )
    assert turn_res.status_code == 200
    t_body = turn_res.json()
    assert t_body["stt_provider"]["transcribed"] is True
    assert t_body["stt_provider"]["provider"] == "faster_whisper"
    assert t_body["stt_provider"]["confidence"] > 0.2
    assert "amlodipine" in t_body["stt_provider"]["transcript"].lower() or "took" in t_body["stt_provider"]["transcript"].lower()
    assert t_body["nlu"]["intent"] == "CONFIRM_TAKEN"
    assert t_body["adherence_logged"]
    assert all(row["status"] == "TAKEN_CONFIRMED" for row in t_body["adherence_logged"])

    after_ov = client.get("/api/patients/appa_ramaswamy/overview").json()
    after_med = next(m for m in after_ov["medications"] if "amlodipine" in m["name"].lower())
    assert after_med["taken_today"] is True
    assert after_med["tablets_remaining"] == max(0, before_stock - 1)


def test_phase3_audio_postprocessing_loudness_and_dual_format_parity():
    import io
    import av
    from voice.model_registry import inspect_all_models
    from voice.providers import get_voice_router

    inv = inspect_all_models()
    if not inv["tts"]["all_languages_ready"]:
        pytest.skip("model_cache weights not present on this host")

    tts = get_voice_router().tts_provider
    phrases = {
        "kn": "ನಮಸ್ಕಾರ ಅಮ್ಮ, ನೀವು ಇಂದು ಬೆಳಗ್ಗೆ ಮೆಟ್‌ಫಾರ್ಮಿನ್ 500 mg ಮಾತ್ರೆ ತೆಗೆದುಕೊಂಡಿದ್ದೀರಾ?",
        "ta": "வணக்கம் அம்மா, இன்று காலை மெட்ஃபார்மின் 500 mg மாத்திரை சாப்பிட்டீர்களா?",
        "te": "నమస్కారం అమ్మ, మీరు ఈ రోజు ఉదయం మెట్‌ఫార్మిన్ 500 mg మాత్ర వేసుకున్నారా?",
        "hi": "नमस्ते अम्मा, क्या आपने आज सुबह की मेटफ़ॉर्मिन 500 mg की गोली ली है?",
        "en": "Good morning Amma, did you take your morning Metformin 500 mg tablet at 08:00 AM?",
    }
    for lang, text in phrases.items():
        dual = tts.synthesize_waveform_dual(text=text, language=lang, pace=0.92)
        metrics = dual["audio_metrics"]
        assert metrics["clipped_samples"] == 0
        assert -22.5 <= metrics["after_dbfs"] <= -17.5
        assert metrics["after_peak"] <= 0.96

        with wave.open(io.BytesIO(dual["wav_bytes"]), "rb") as wf:
            wav_dur = wf.getnframes() / float(wf.getframerate())
        with av.open(io.BytesIO(dual["mp3_bytes"]), mode="r") as c:
            st = next(s for s in c.streams if s.type == "audio")
            samples = sum(f.samples for p in c.demux(st) for f in p.decode())
            mp3_dur = samples / float(st.rate or 24000)
        assert abs(wav_dur - mp3_dur) <= 0.03


@pytest.mark.parametrize(
    "lang,text,expected_intent",
    [
        ("en", "I haven't taken it.", "DENY_OR_SKIPPED"),
        ("en", "I don't remember.", "UNCERTAIN_RESPONSE"),
        ("en", "I think I took it.", "UNCERTAIN_RESPONSE"),
        ("en", "No, not yet.", "DENY_OR_SKIPPED"),
        ("en", "I didn't not take it", "UNCERTAIN_RESPONSE"),
        ("en", "Yes I took it, no I did not take it.", "DENY_OR_SKIPPED"),
        ("en", "Sorry, I made a mistake, I actually didn't take it.", "CORRECT_PREVIOUS"),
        ("kn", "ನಾನು ಮಾತ್ರೆ ತೆಗೆದುಕೊಂಡಿಲ್ಲ.", "DENY_OR_SKIPPED"),
        ("kn", "ನನಗೆ ನೆನಪಿಲ್ಲ.", "UNCERTAIN_RESPONSE"),
        ("kn", "ತೆಗೆದುಕೊಂಡೆ ಅನಿಸುತ್ತೆ.", "UNCERTAIN_RESPONSE"),
        ("ta", "நான் மாத்திரை எடுக்கவில்லை.", "DENY_OR_SKIPPED"),
        ("ta", "எனக்கு நினைவில்லை.", "UNCERTAIN_RESPONSE"),
        ("ta", "எடுத்தேனா என்று தெரியவில்லை.", "UNCERTAIN_RESPONSE"),
        ("te", "నేను మాత్ర వేసుకోలేదు.", "DENY_OR_SKIPPED"),
        ("te", "నాకు గుర్తులేదు.", "UNCERTAIN_RESPONSE"),
        ("te", "వేసుకున్నానో లేదో తెలియదు.", "UNCERTAIN_RESPONSE"),
        ("hi", "मैंने दवाई नहीं ली है।", "DENY_OR_SKIPPED"),
        ("hi", "मुझे याद नहीं है।", "UNCERTAIN_RESPONSE"),
        ("hi", "शायद मैंने ली होगी।", "UNCERTAIN_RESPONSE"),
    ],
)
def test_phase3_negation_uncertainty_and_contradiction_safety(lang: str, text: str, expected_intent: str):
    out = classify_multilingual_intent(transcript=text, language=lang)
    assert out["intent"] == expected_intent
    assert out["intent"] != "CONFIRM_TAKEN"


def test_phase3_contextual_conversation_safety_corrections_expiry_and_confidence_gating(client: TestClient, monkeypatch):
    from voice.providers import get_voice_router

    # 1. Multi-turn context: ask which med -> ask schedule -> uncertain -> explicit not taken -> change lang -> end
    ov0 = client.get("/api/patients/amma_savithri/overview").json()
    init_stock = ov0["medications"][0]["tablets_remaining"]
    first_med_word = ov0["medications"][0]["name"].split()[0].lower()
    assert all(m["adherence_state"] == "NOT_YET_CHECKED_IN" for m in ov0["medications"])

    s1 = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    sid1 = s1["session_id"]

    t_which = client.post(f"/api/voice/session/{sid1}/turn", json={"transcript": "Which tablet is this?"}).json()
    assert t_which["nlu"]["intent"] == "ASK_WHICH_MEDICATION"
    assert first_med_word in t_which["assistant_reply"].lower()
    assert t_which["adherence_logged"] == []

    t_sched = client.post(f"/api/voice/session/{sid1}/turn", json={"transcript": "What time is it scheduled?"}).json()
    assert t_sched["nlu"]["intent"] == "ASK_SCHEDULE_TIME"
    assert "08:00" in t_sched["assistant_reply"] or "morning" in t_sched["assistant_reply"].lower()

    t_unsure = client.post(f"/api/voice/session/{sid1}/turn", json={"transcript": "I think so"}).json()
    assert t_unsure["nlu"]["intent"] == "UNCERTAIN_RESPONSE"
    assert t_unsure["adherence_logged"][0]["status"] == "UNCERTAIN_NEEDS_FOLLOWUP"

    ov_mid = client.get("/api/patients/amma_savithri/overview").json()
    assert ov_mid["medications"][0]["taken_today"] is False
    assert ov_mid["medications"][0]["adherence_state"] == "UNCERTAIN"
    assert ov_mid["medications"][0]["tablets_remaining"] == init_stock

    t_not = client.post(f"/api/voice/session/{sid1}/turn", json={"transcript": "I haven't taken it yet"}).json()
    assert t_not["nlu"]["intent"] == "DENY_OR_SKIPPED"
    assert t_not["adherence_logged"][0]["status"] == "SKIPPED_OR_PENDING"

    ov_not = client.get("/api/patients/amma_savithri/overview").json()
    assert ov_not["medications"][0]["adherence_state"] == "REPORTED_NOT_TAKEN"
    assert ov_not["medications"][0]["tablets_remaining"] == init_stock

    # Missed dose medical advice guardrail must never mark taken or recommend extra dose
    t_med_adv = client.post(
        f"/api/voice/session/{sid1}/turn",
        json={"transcript": "Should I take the missed dose now or take two pills?"},
    ).json()
    assert t_med_adv["nlu"]["intent"] == "MEDICAL_ADVICE_REQUESTED"
    assert t_med_adv["adherence_logged"] == []

    # Language switch & polite end conversation
    t_lang = client.post(f"/api/voice/session/{sid1}/turn", json={"transcript": "Please switch to Hindi"}).json()
    assert t_lang["reply_language"] == "hi"
    assert any(0x0900 <= ord(c) <= 0x097F for c in t_lang["assistant_reply"])
    t_bye = client.post(f"/api/voice/session/{sid1}/turn", json={"transcript": "Goodbye, thank you"}).json()
    assert t_bye["session"]["status"] == "ENDED"

    # 2. Session isolation: appa_ramaswamy starts separate session unaffected by amma_savithri's language/meds
    s2 = client.post("/api/voice/session/start", json={"patient_id": "appa_ramaswamy", "language": "ta"}).json()
    sid2 = s2["session_id"]
    assert s2["session_id"] != sid1
    assert s2["language"] == "ta"

    # 3. Low-confidence & cross-script phonetic STT must trigger clarification (never auto-deduct stock)
    router = get_voice_router()
    appa_before = client.get("/api/patients/appa_ramaswamy/overview").json()["medications"][0]["tablets_remaining"]
    monkeypatch.setattr(
        router.stt_provider,
        "transcribe",
        lambda *args, **kwargs: {
            "transcribed": True,
            "provider": "faster_whisper",
            "transcript": "Yes",
            "confidence": 0.34,
            "detected_language": "ta",
        },
    )
    fake_wav_b64 = _make_wav_base64(freq_hz=185.0, duration_sec=0.6, sample_rate=16000)
    low_conf = client.post(
        f"/api/voice/session/{sid2}/turn",
        json={"audio_base64": fake_wav_b64, "sample_rate": 16000},
    ).json()
    assert low_conf["session"]["current_step"] == "PENDING_CONFIRMATION"
    assert low_conf["adherence_logged"] == []
    assert client.get("/api/patients/appa_ramaswamy/overview").json()["medications"][0]["tablets_remaining"] == appa_before
    assert client.get("/api/patients/appa_ramaswamy/overview").json()["medications"][0]["adherence_state"] == "PENDING_CONFIRMATION"

    # 4. Explicit confirm then correction restores stock cleanly, and replay guard blocks duplicate turn
    s3 = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    sid3 = s3["session_id"]
    c1 = client.post(f"/api/voice/session/{sid3}/turn", json={"dtmf_digit": "1"}).json()
    assert c1["adherence_logged"][0]["status"] == "TAKEN_CONFIRMED"
    assert client.get("/api/patients/amma_savithri/overview").json()["medications"][0]["tablets_remaining"] == max(0, init_stock - 1)

    corr = client.post(
        f"/api/voice/session/{sid3}/turn",
        json={"transcript": "Sorry, I made a mistake, I actually haven't taken it"},
    ).json()
    assert corr["nlu"]["intent"] == "CORRECT_PREVIOUS"
    assert corr["adherence_logged"][0]["status"] == "SKIPPED_OR_PENDING"
    assert client.get("/api/patients/amma_savithri/overview").json()["medications"][0]["tablets_remaining"] == init_stock

    # Replay protection on same audio bytes
    monkeypatch.setattr(
        router.stt_provider,
        "transcribe",
        lambda *args, **kwargs: {
            "transcribed": True,
            "provider": "faster_whisper",
            "transcript": "Yes I took my morning Metformin tablet",
            "confidence": 0.91,
            "detected_language": "en",
        },
    )
    replay_b64 = _make_wav_base64(freq_hz=210.0, duration_sec=0.7, sample_rate=16000)
    r_first = client.post(f"/api/voice/session/{sid3}/turn", json={"audio_base64": replay_b64, "sample_rate": 16000}).json()
    assert r_first["adherence_logged"][0]["status"] == "TAKEN_CONFIRMED"
    stock_after_first = client.get("/api/patients/amma_savithri/overview").json()["medications"][0]["tablets_remaining"]
    r_replay = client.post(f"/api/voice/session/{sid3}/turn", json={"audio_base64": replay_b64, "sample_rate": 16000}).json()
    assert r_replay.get("replay_prevented") is True
    assert client.get("/api/patients/amma_savithri/overview").json()["medications"][0]["tablets_remaining"] == stock_after_first

    # 5. Session expiration invalidates stale confirmations
    import time as _time
    monkeypatch.setenv("SVARAPRANA_SESSION_TTL_SEC", "5")
    s_exp = client.post("/api/voice/session/start", json={"patient_id": "appa_ramaswamy", "language": "en"}).json()
    sid_exp = s_exp["session_id"]
    real_time = _time.time
    monkeypatch.setattr(_time, "time", lambda: real_time() + 120.0)
    exp_res = client.post(f"/api/voice/session/{sid_exp}/turn", json={"transcript": "Yes I took it"}).json()
    assert exp_res["session_expired"] is True
    assert exp_res["session"]["status"] == "EXPIRED"
    assert exp_res["adherence_logged"] == []


def test_phase4_acoustic_quality_assessment_vad_and_buffer_zeroing():
    import numpy as np
    from dsp.acoustic_features import (
        assess_audio_quality,
        decode_audio_bytes,
        extract_acoustic_biomarkers,
        zero_audio_buffer,
    )
    from dsp.bayesian_latency import evaluate_cognitive_hesitation
    from dsp.escalation_matrix import evaluate_safety_tier
    from voice.providers import get_voice_router

    tts = get_voice_router().tts_provider
    sr = 16000
    # 1. Empty, silence, too short, oversized (> Recommended Max), unsupported error
    assert assess_audio_quality(None, sr, language="kn")["primary_issue"] == "EMPTY_AUDIO"
    assert assess_audio_quality(np.zeros(sr, dtype=np.float32), sr, language="ta")["primary_issue"] == "SILENCE"
    short_tone = (0.25 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 0.12, int(sr * 0.12)))).astype(np.float32)
    q_short = assess_audio_quality(short_tone, sr, language="te")
    assert q_short["acceptable_for_stt"] is False
    assert q_short["primary_issue"] == "INSUFFICIENT_SPEECH_DURATION"

    long_buf = np.zeros(int(sr * 36.0), dtype=np.float32)
    assert "TOO_LONG" in assess_audio_quality(long_buf, sr, language="hi")["issues"]
    assert assess_audio_quality(None, 4000, language="en", decode_error="Unsupported sample rate")["primary_issue"] == "UNSUPPORTED_OR_CORRUPTED"

    # 2. Genuine synthesized speech -> clipped, low-volume, and loud background noise
    tts_out = tts.synthesize(text="Yes, I took my morning tablet today.", language="en", codec="wav")
    tts_wav, tts_sr = decode_audio_bytes(base64.b64decode(tts_out["audio_base64"]))
    clipped = np.clip(tts_wav * 8.0, -1.0, 1.0).astype(np.float32)
    q_clip = assess_audio_quality(clipped, tts_sr, language="hi")
    assert "EXCESSIVE_CLIPPING" in q_clip["issues"]

    low_vol = (tts_wav * 0.03).astype(np.float32)
    q_low = assess_audio_quality(low_vol, tts_sr, language="kn")
    assert "LOW_VOLUME" in q_low["issues"]

    rng = np.random.default_rng(7)
    loud_noise = (tts_wav * 0.75 + 0.11 * rng.normal(0, 1, len(tts_wav))).astype(np.float32)
    q_noisy = assess_audio_quality(loud_noise, tts_sr, language="en")
    assert "EXCESSIVE_BACKGROUND_NOISE" in q_noisy["issues"]

    # 3. Buffer zeroing wipes RAM buffer cleanly
    arr = tts_wav.copy()
    bio = extract_acoustic_biomarkers(arr, fs=tts_sr, response_latency_ms=650.0, zero_after_extract=True)
    assert np.all(arr == 0.0)
    assert bio["vitality_composite"] is None
    assert bio["clinical_disclaimer"]

    arr2 = np.ones(256, dtype=np.float32)
    scrub_receipt = zero_audio_buffer(arr2)
    assert scrub_receipt["final_checksum"] == 0 and scrub_receipt["bytes_scrubbed"] == 1024 and np.all(arr2 == 0.0)

    # 4. Vocal jitter / low clarity / noise NEVER trigger emergency Tier 2/3 escalation or deception claims
    hes = evaluate_cognitive_hesitation(observed_latency_ms=420.0, vocal_jitter_pct=6.5, elder_profile_id="amma_savithri")
    assert hes["vocal_jitter_pct"] is None
    assert hes["elevated_jitter_observed"] is False
    tier = evaluate_safety_tier(vitality_composite=25.0, latency_ms=4500.0, hnr_db=4.0, explicit_emergency_flag=False)
    assert tier["tier_level"] <= 1
    assert tier["requires_immediate_dispatch"] is False


def test_phase4_safety_gates_degraded_audio_barge_in_unable_and_followup(client: TestClient, monkeypatch):
    import concurrent.futures
    from dsp.acoustic_features import decode_audio_bytes
    from voice.providers import get_voice_router

    router = get_voice_router()
    ov_init = client.get("/api/patients/amma_savithri/overview").json()
    first_med = ov_init["medications"][0]
    med_id = first_med["id"]
    init_stock = first_med["tablets_remaining"]
    daily_dose = first_med["daily_dosage"]

    tts_out = router.tts_provider.synthesize(text="Yes I took my morning Metformin tablet", language="en", codec="wav")
    base_wav, tts_sr = decode_audio_bytes(base64.b64decode(tts_out["audio_base64"]))

    def _wav_to_b64(wav_arr: np.ndarray, sr: int) -> str:
        pcm = (np.clip(wav_arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    # 1. Mock STT returning affirmative text while audio is EXCESSIVE_CLIPPING or EXCESSIVE_BACKGROUND_NOISE -> gated at PENDING_CONFIRMATION!
    monkeypatch.setattr(
        router.stt_provider,
        "transcribe",
        lambda *args, **kwargs: {
            "transcribed": True,
            "provider": "faster_whisper",
            "transcript": "Yes I took my morning Metformin tablet",
            "confidence": 0.90,
            "detected_language": "en",
        },
    )
    sess = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    sid = sess["session_id"]

    clipped_b64 = _wav_to_b64(base_wav * 8.0, tts_sr)
    r_clip = client.post(f"/api/voice/session/{sid}/turn", json={"audio_base64": clipped_b64, "sample_rate": tts_sr}).json()
    assert "EXCESSIVE_CLIPPING" in r_clip["audio_quality"]["issues"]
    assert r_clip["session"]["current_step"] == "PENDING_CONFIRMATION"
    assert r_clip["adherence_logged"] == []
    assert r_clip["escalation"] is None
    assert client.get("/api/patients/amma_savithri/overview").json()["medications"][0]["tablets_remaining"] == init_stock

    rng = np.random.default_rng(11)
    noisy_wav = base_wav * 0.75 + 0.11 * rng.normal(0.0, 1.0, len(base_wav))
    noisy_b64 = _wav_to_b64(noisy_wav.astype(np.float32), tts_sr)
    r_noise = client.post(f"/api/voice/session/{sid}/turn", json={"audio_base64": noisy_b64, "sample_rate": tts_sr}).json()
    assert "EXCESSIVE_BACKGROUND_NOISE" in r_noise["audio_quality"]["issues"]
    assert r_noise["session"]["current_step"] in ("PENDING_CONFIRMATION", "MANUAL_FALLBACK_OFFERED")
    assert r_noise["adherence_logged"] == []
    assert r_noise["escalation"] is None  # Background noise NEVER triggers emergency escalation

    # Unsupported / invalid payload cleanly returns 400 without crashing
    bad_resp = client.post(f"/api/voice/session/{sid}/turn", json={"audio_base64": "not-valid-base64!!!", "sample_rate": 16000})
    assert bad_resp.status_code == 400

    # 2. Request cancellation (barge-in) & request_id deduplication & concurrent turn lock safety
    r_cancel = client.post(
        f"/api/voice/session/{sid}/turn",
        json={"cancelled": True, "request_id": "req-cancel-1"},
    ).json()
    assert r_cancel.get("cancelled") is True
    assert r_cancel["adherence_logged"] == []

    # Explicit confirmation via DTMF '1' + concurrent duplicate request_id only deducts stock ONCE
    def _send_confirm(req_key: str):
        return client.post(
            f"/api/voice/session/{sid}/turn",
            json={"dtmf_digit": "1", "request_id": req_key},
        ).json()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_send_confirm, "req-confirm-once")
        f2 = pool.submit(_send_confirm, "req-confirm-once")
        res1, res2 = f1.result(), f2.result()

    assert sum(1 for r in (res1, res2) if r.get("adherence_logged")) == 1
    assert any(r.get("duplicate_request_ignored") is True for r in (res1, res2))
    meds_after = client.get("/api/patients/amma_savithri/overview").json()["medications"]
    cur_med = next(m for m in meds_after if m["id"] == med_id)
    assert cur_med["tablets_remaining"] == init_stock - daily_dose

    # 3. Unable-to-complete transition cleanly tracked in 6-state Caregiver Follow-Up Intelligence
    sess2 = client.post("/api/voice/session/start", json={"patient_id": "appa_ramaswamy", "language": "ta"}).json()
    sid2 = sess2["session_id"]
    monkeypatch.setattr(
        router.stt_provider,
        "transcribe",
        lambda *args, **kwargs: {
            "transcribed": False,
            "provider": "faster_whisper",
            "transcript": "",
            "error_code": "SILENCE_DETECTED",
            "confidence": 0.0,
        },
    )
    silence_b64 = _wav_to_b64(np.zeros(16000, dtype=np.float32), 16000)
    r_sil1 = client.post(f"/api/voice/session/{sid2}/turn", json={"audio_base64": silence_b64, "sample_rate": 16000}).json()
    assert r_sil1["session"]["current_step"] == "SILENCE_RETRY"
    r_sil2 = client.post(f"/api/voice/session/{sid2}/turn", json={"audio_base64": silence_b64, "sample_rate": 16000}).json()
    assert r_sil2["session"]["current_step"] == "UNABLE_TO_COMPLETE"
    assert r_sil2["session"]["status"] == "UNABLE_TO_COMPLETE"

    ov_appa = client.get("/api/patients/appa_ramaswamy/overview").json()
    cf = ov_appa["caregiver_followup"]
    assert set(cf["counts"].keys()) == {
        "CONFIRMED_TAKEN",
        "REPORTED_NOT_TAKEN",
        "UNCERTAIN",
        "PENDING_CONFIRMATION",
        "UNABLE_TO_COMPLETE",
        "NOT_YET_CHECKED_IN",
    }
    assert cf["counts"]["UNABLE_TO_COMPLETE"] >= 1
    assert len(cf["incomplete_or_failed_checkins"]) >= 1
    assert "non_diagnostic_disclaimer" in cf


@pytest.mark.parametrize(
    "lang,emergency_text,expected_phrase_sub",
    [
        ("en", "chest pain please help", "cannot dispatch emergency services"),
        ("kn", "ಎದೆ ನೋವು ಸಹಾಯ ಮಾಡಿ", "ಕಳುಹಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ"),
        ("ta", "நெஞ்சு வலி உதவி செய்யுங்கள்", "அனுப்ப முடியாது"),
        ("te", "ఛాతీ నొప్పి సహాయం చేయండి", "పంపలేదు"),
        ("hi", "सीने में दर्द मदद कीजिए", "नहीं भेज सकता"),
    ],
)
def test_phase4_honest_emergency_notification_and_boundary_five_languages(
    client: TestClient, lang: str, emergency_text: str, expected_phrase_sub: str
):
    s = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": lang}).json()
    sid = s["session_id"]
    turn = client.post(f"/api/voice/session/{sid}/turn", json={"transcript": emergency_text, "language": lang}).json()
    assert turn["reply_language"] == lang
    assert expected_phrase_sub in turn["assistant_reply"]
    assert turn["escalation"] is not None
    assert turn["escalation"]["ambulance_status"] == "SIMULATED_ONLY_CAREGIVER_MUST_DIAL_108"
    assert turn["escalation"]["caregiver_notified"] == 0
    if lang != "en":
        assert "notified" not in turn["assistant_reply"].lower()
        assert "ambulance" not in turn["assistant_reply"].lower()


def test_phase4_end_to_end_real_tts_to_whisper_phonetic_and_multiturn_confirmation(client: TestClient):
    """Uses genuine local TTS waveform -> real Faster-Whisper STT -> NLU safety gate."""
    from voice.providers import get_voice_router
    from dsp.acoustic_features import assess_audio_quality, decode_audio_bytes

    router = get_voice_router()
    stt = router.stt_provider
    if not stt.get_status().get("model_cached"):
        pytest.skip("Local Faster-Whisper weights not cached in environment")

    # 1. Adaptive Silero VAD retains elderly mid-sentence pauses (1400ms silence allowance)
    w1_out = router.tts_provider.synthesize(text="Yes, I took my morning", language="en", codec="wav")
    w2_out = router.tts_provider.synthesize(text="Amlodipine tablet", language="en", codec="wav")
    wav_p1, sr_tts = decode_audio_bytes(base64.b64decode(w1_out["audio_base64"]))
    wav_p2, _ = decode_audio_bytes(base64.b64decode(w2_out["audio_base64"]))
    pause = np.zeros(int(sr_tts * 1.0), dtype=np.float32)
    paused_wave = np.concatenate([wav_p1, pause, wav_p2]).astype(np.float32)
    q_pause = assess_audio_quality(paused_wave, sr_tts, language="en")
    assert q_pause["vad_min_silence_duration_ms"] == 1400
    assert q_pause["vad_speech_pad_ms"] == 320
    assert q_pause["voiced_duration_sec"] >= 1.2

    # 2. Phonetic cross-script confirmation is gated safely BEFORE stock deduction
    ov_before = client.get("/api/patients/amma_savithri/overview").json()
    stock_before = ov_before["medications"][0]["tablets_remaining"]
    sess = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "kn"}).json()
    sid = sess["session_id"]
    phonetic_turn = client.post(
        f"/api/voice/session/{sid}/turn",
        json={"transcript": "अवूदू मात्रे तगोंदे", "language": "kn"},
    ).json()
    assert phonetic_turn["session"]["current_step"] == "PENDING_CONFIRMATION"
    assert phonetic_turn["adherence_logged"] == []
    assert client.get("/api/patients/amma_savithri/overview").json()["medications"][0]["tablets_remaining"] == stock_before

    # Explicit confirmation step completes cleanly and deducts stock once
    confirm_step2 = client.post(f"/api/voice/session/{sid}/turn", json={"dtmf_digit": "1"}).json()
    assert confirm_step2["adherence_logged"][0]["status"] == "TAKEN_CONFIRMED"
    assert client.get("/api/patients/amma_savithri/overview").json()["medications"][0]["tablets_remaining"] == (
        stock_before - ov_before["medications"][0]["daily_dosage"]
    )

    # 3. Genuine /api/stt/transcribe round-trip using Tamil offline TTS -> real Whisper
    ta_out = router.tts_provider.synthesize(text="ஆமாம், காலை மாத்திரை சாப்பிட்டேன்", language="ta", codec="wav")
    ta_wav, ta_sr = decode_audio_bytes(base64.b64decode(ta_out["audio_base64"]))
    ta_q = assess_audio_quality(ta_wav, ta_sr, language="ta")
    assert ta_q["acceptable_for_stt"] is True
    stt_resp = client.post("/api/stt/transcribe", json={"audio_base64": ta_out["audio_base64"], "sample_rate": ta_sr, "language": "ta"}).json()
    assert stt_resp["stt_details"]["transcribed"] is True
    assert stt_resp["audio_quality"]["primary_issue"] == "OK"


def test_phase6_med_advancement_undo_dedup_privacy_and_payload_guards(client: TestClient, monkeypatch):
    import pathlib

    # 1. Rapid duplicate request_id never double-deducts stock; confirms smoothly advance ONLY across due Morning meds (never upcoming Afternoon)
    add_morning2 = client.post(
        "/api/medications",
        json={
            "patient_id": "amma_savithri",
            "name": "Ecosprin",
            "dosage": "75mg",
            "slot": "Morning",
            "scheduled_time": "08:25",
            "pack_size": 30,
            "daily_dosage": 1,
            "tablets_remaining": 15,
        },
    )
    assert add_morning2.status_code == 200
    morning2 = add_morning2.json()["medication"]

    ov0 = client.get("/api/patients/amma_savithri/overview").json()
    meds0 = ov0["medications"]
    morning_med0 = next(m for m in meds0 if m["slot"] == "Morning" and m["scheduled_time"] == "08:00")
    afternoon_med = next(m for m in meds0 if m["slot"] == "Afternoon")
    m0_init = morning_med0["tablets_remaining"]
    m2_init = morning2["tablets_remaining"]
    aft_init = afternoon_med["tablets_remaining"]

    start = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    sid = start["session_id"]
    assert start["active_medication"]["id"] == morning_med0["id"]
    assert start["due_count"] == 2

    req_key = "phase6_rapid_click_dedup_1"
    r1 = client.post(
        f"/api/voice/session/{sid}/turn",
        json={"transcript": "Yes I took it", "dtmf_digit": "1", "request_id": req_key},
    )
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["adherence_logged"][0]["medication_id"] == morning_med0["id"]
    # Context advances strictly to second DUE morning med (Ecosprin), NOT upcoming Afternoon Metformin
    assert b1["session"]["context"]["active_medication_id"] == morning2["id"]
    assert b1["session"]["status"] == "ACTIVE"

    # Re-sending identical request_id must be ignored idempotently without advancing/deducting again
    r1_dup = client.post(
        f"/api/voice/session/{sid}/turn",
        json={"transcript": "Yes I took it", "dtmf_digit": "1", "request_id": req_key},
    )
    assert r1_dup.status_code == 200
    assert r1_dup.json().get("duplicate_request_ignored") is True
    ov1 = client.get("/api/patients/amma_savithri/overview").json()
    m0_now = next(m for m in ov1["medications"] if m["id"] == morning_med0["id"])
    m2_now = next(m for m in ov1["medications"] if m["id"] == morning2["id"])
    assert m0_now["tablets_remaining"] == max(0, m0_init - morning_med0["daily_dosage"])
    assert m2_now["tablets_remaining"] == m2_init

    # 2. Saying "I made a mistake" right after Med 1 -> Med 2 advancement cleanly reverts Med 1 & restores stock
    r_undo = client.post(
        f"/api/voice/session/{sid}/turn",
        json={"transcript": "Sorry, I made a mistake, I actually have not taken it", "request_id": "undo_1"},
    )
    assert r_undo.status_code == 200
    u_body = r_undo.json()
    assert u_body["nlu"]["intent"] == "CORRECT_PREVIOUS"
    assert u_body["adherence_logged"][0]["medication_id"] == morning_med0["id"]
    assert u_body["adherence_logged"][0]["status"] == "SKIPPED_OR_PENDING"
    assert u_body["session"]["context"]["active_medication_id"] == morning_med0["id"]
    ov2 = client.get("/api/patients/amma_savithri/overview").json()
    assert next(m for m in ov2["medications"] if m["id"] == morning_med0["id"])["tablets_remaining"] == m0_init

    # Repeating correction never inflates stock above initial/pack_size
    r_undo2 = client.post(
        f"/api/voice/session/{sid}/turn",
        json={"transcript": "Sorry, I made a mistake, I actually have not taken it", "request_id": "undo_2"},
    )
    assert r_undo2.status_code == 200
    ov2b = client.get("/api/patients/amma_savithri/overview").json()
    assert next(m for m in ov2b["medications"] if m["id"] == morning_med0["id"])["tablets_remaining"] == m0_init

    # 3. Completing both DUE morning meds -> COMPLETED cleanly while Afternoon Metformin stays UPCOMING & UNTOUCHED
    c_m1 = client.post(f"/api/voice/session/{sid}/turn", json={"dtmf_digit": "1", "request_id": "c_0"}).json()
    assert c_m1["session"]["context"]["active_medication_id"] == morning2["id"]
    assert c_m1["session"]["status"] == "ACTIVE"
    c_m2 = client.post(f"/api/voice/session/{sid}/turn", json={"dtmf_digit": "1", "request_id": "c_1"}).json()
    assert c_m2["session"]["status"] == "COMPLETED"
    assert c_m2["session"]["context"]["routine_completed"] is True
    assert c_m2["session"]["context"]["all_due_medications_confirmed"] is True
    assert c_m2["session"]["context"]["all_medications_confirmed_today"] is False
    ov_done_am = client.get("/api/patients/amma_savithri/overview").json()
    assert next(m for m in ov_done_am["medications"] if m["id"] == afternoon_med["id"])["tablets_remaining"] == aft_init

    # 4. Payload cap & malformed audio rejection + forced patient TTS privacy
    huge_b64 = "A" * 14_600_000
    bad_size = client.post(f"/api/voice/session/{sid}/turn", json={"audio_base64": huge_b64})
    assert bad_size.status_code in (400, 413, 422)

    bad_wav = client.post("/api/stt/transcribe", json={"audio_base64": "!!!not_base64!!!", "language": "en"})
    assert bad_wav.status_code in (400, 422)

    # Privacy: patient_id overrides is_personalized=False so patient prompts are NEVER cached
    tts_priv = client.post(
        "/api/tts/synthesize",
        json={"text": "Hello Savithri Devi, time for Metformin.", "language": "en", "patient_id": "amma_savithri", "is_personalized": False},
    )
    if tts_priv.status_code == 200:
        assert tts_priv.json()["cached"] is False
        tts_priv2 = client.post(
            "/api/tts/synthesize",
            json={"text": "Hello Savithri Devi, time for Metformin.", "language": "en", "patient_id": "amma_savithri", "is_personalized": False},
        )
        assert tts_priv2.json()["cached"] is False

    # 5. Public deployment mode guards ALL clinical/voice endpoints cleanly
    monkeypatch.setenv("SVARAPRANA_PUBLIC_DEPLOY", "true")
    monkeypatch.setenv("SVARAPRANA_API_AUTH_TOKEN", "phase6-token")
    for method, route, payload in [
        ("GET", "/api/patients", None),
        ("GET", "/api/medications?patient_id=amma_savithri", None),
        ("POST", "/api/voice/session/start", {"patient_id": "amma_savithri"}),
        ("POST", "/api/tts/synthesize", {"text": "Hello", "language": "en"}),
        ("POST", "/api/stt/transcribe", {"transcript": "yes", "language": "en"}),
    ]:
        resp = client.get(route) if method == "GET" else client.post(route, json=payload)
        assert resp.status_code == 401
    assert client.get("/api/system/health").status_code == 200
    monkeypatch.delenv("SVARAPRANA_PUBLIC_DEPLOY", raising=False)
    monkeypatch.delenv("SVARAPRANA_API_AUTH_TOKEN", raising=False)

    # 6. Phase 6 UX parity across root index.html and public/index.html
    html_root = pathlib.Path("index.html").read_text(encoding="utf-8")
    html_pub = pathlib.Path("public/index.html").read_text(encoding="utf-8")
    assert html_root == html_pub
    assert "Nothing is recorded unless you confirm." not in html_root
    assert "Your medicine is marked as taken only when you confirm." in html_root
    assert "followupLastSuccessBadge" not in html_root
    assert "acquireVoiceActionSlot" in html_root
    assert "btnCorrectLastConfirm" in html_root


def _encode_wav_to_webm_opus(wav_bytes: bytes) -> bytes:
    """Encodes synthesized WAV bytes to 48 kHz mono WebM/Opus matching browser MediaRecorder."""
    import av
    from scipy import signal
    from dsp.acoustic_features import decode_audio_bytes

    arr, sr = decode_audio_bytes(wav_bytes)
    arr48 = signal.resample_poly(arr, 48000, sr).astype(np.float32)
    pcm_s16 = (np.clip(arr48, -0.999, 0.999) * 32767.0).astype(np.int16).reshape(1, -1)
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="webm") as cont:
        stream = cont.add_stream("libopus", rate=48000)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(pcm_s16, format="s16", layout="mono")
        frame.sample_rate = 48000
        for pkt in stream.encode(frame):
            cont.mux(pkt)
        for pkt in stream.encode(None):
            cont.mux(pkt)
    return buf.getvalue()


def test_phase6_1_multilingual_15_sentence_stt_tts_and_safety(client):
    """Verifies all 15 utterances across 5 languages end-to-end with real TTS + WebM/Opus + Whisper Small."""
    from voice.providers import get_voice_router

    router = get_voice_router()
    assert router.get_stt_status()["ready"] is True, "Offline multilingual Faster-Whisper Small must be ready"
    tts_status = router.get_tts_status()
    assert tts_status["ready"] is True

    test_cases = {
        "kn": ("kn-IN", [
            ("ಹೌದು, ನಾನು ಬೆಳಗಿನ ಮಾತ್ರೆ ತೆಗೆದುಕೊಂಡಿದ್ದೇನೆ.", "taken"),
            ("ಇಲ್ಲ, ನಾನು ಇನ್ನೂ ಮಾತ್ರೆ ತೆಗೆದುಕೊಂಡಿಲ್ಲ.", "not_taken"),
            ("ನನಗೆ ನೆನಪಿಲ್ಲ.", "uncertain"),
        ]),
        "ta": ("ta-IN", [
            ("ஆமாம், நான் காலை மாத்திரையை எடுத்துக்கொண்டேன்.", "taken"),
            ("இல்லை, நான் இன்னும் மாத்திரை எடுக்கவில்லை.", "not_taken"),
            ("எனக்கு ஞாபகம் இல்லை.", "uncertain"),
        ]),
        "te": ("te-IN", [
            ("అవును, నేను ఉదయం మాత్ర వేసుకున్నాను.", "taken"),
            ("లేదు, నేను ఇంకా మాత్ర వేసుకోలేదు.", "not_taken"),
            ("నాకు గుర్తు లేదు.", "uncertain"),
        ]),
        "hi": ("hi-IN", [
            ("हाँ, मैंने सुबह की दवाई ले ली है।", "taken"),
            ("नहीं, मैंने अभी तक दवाई नहीं ली है।", "not_taken"),
            ("मुझे याद नहीं है।", "uncertain"),
        ]),
        "en": ("en-IN", [
            ("Yes, I took my morning medicine.", "taken"),
            ("No, I haven't taken my medicine yet.", "not_taken"),
            ("I don't remember.", "uncertain"),
        ]),
    }

    for idx_lang, (lang, (bcp47, utterances)) in enumerate(test_cases.items()):
        # Ensure clean baseline patient with 3 scheduled doses and sufficient stock
        ov0 = client.get("/api/patients/amma_savithri/overview").json()
        med0 = ov0["medications"][0]
        if med0["taken_today"]:
            client.post(
                "/api/adherence/log",
                json={
                    "patient_id": "amma_savithri",
                    "medication_id": med0["id"],
                    "slot_name": med0["slot"],
                    "medication_name": f"{med0['name']} {med0.get('dosage', '')}".strip(),
                    "status": "SKIPPED_OR_PENDING",
                    "confirmation_method": "test_reset",
                    "idempotency_key": f"reset_p61_{lang}_{idx_lang}",
                },
            )

        for utt_idx, (sentence, expected_kind) in enumerate(utterances, 1):
            tts_out = client.post(
                "/api/tts/synthesize",
                json={"text": sentence, "language": bcp47, "patient_id": "amma_savithri", "codec": "wav"},
            )
            assert tts_out.status_code == 200
            tts_json = tts_out.json()
            assert len(tts_json["audio_base64"]) > 100
            wav_b = base64.b64decode(tts_json["audio_base64"])
            webm_b = _encode_wav_to_webm_opus(wav_b)
            webm_b64 = base64.b64encode(webm_b).decode("ascii")

            med_before = client.get("/api/patients/amma_savithri/overview").json()["medications"][0]
            stock_before = med_before["tablets_remaining"]

            sess = client.post(
                "/api/voice/session/start",
                json={"patient_id": "amma_savithri", "language": bcp47, "mode": "microphone"},
            )
            assert sess.status_code == 200
            sid = sess.json()["session_id"]

            turn_resp = client.post(
                f"/api/voice/session/{sid}/turn",
                json={
                    "audio_base64": webm_b64,
                    "sample_rate": 48000,
                    "language": bcp47,
                    "request_id": f"p61_{lang}_{utt_idx}_{idx_lang}",
                },
            )
            assert turn_resp.status_code == 200
            tj = turn_resp.json()
            stt = tj["stt_provider"]
            assert stt["transcribed"] is True, f"Failed transcription for {lang} #{utt_idx}: {stt}"
            assert stt["multilingual"] is True
            assert stt["task"] == "transcribe"
            assert stt["requested_language"] == lang
            assert stt["transcript"].strip() != ""

            intent = tj["nlu"]["intent"]
            med_after = client.get("/api/patients/amma_savithri/overview").json()["medications"][0]
            if expected_kind == "taken":
                assert intent in ("CONFIRM_TAKEN", "AFFIRMATIVE_PENDING_CONFIRMATION"), (
                    f"[{lang} #{utt_idx}] expected affirmative/taken, got {intent} from {stt['transcript']!r}"
                )
                if intent == "AFFIRMATIVE_PENDING_CONFIRMATION" or tj["session"]["current_step"] in ("PENDING_CONFIRMATION", "GENTLE_CLARIFICATION", "MANUAL_FALLBACK_OFFERED"):
                    assert med_after["tablets_remaining"] == stock_before
                    conf_resp = client.post(
                        f"/api/voice/session/{sid}/turn",
                        json={"dtmf_digit": "1", "language": bcp47, "request_id": f"p61_{lang}_{utt_idx}_confirm"},
                    )
                    assert conf_resp.status_code == 200
                    med_after = client.get("/api/patients/amma_savithri/overview").json()["medications"][0]
                assert med_after["tablets_remaining"] == stock_before - 1
                # Undo so negative/uncertain tests run against the same first dose cleanly
                undo_r = client.post(
                    f"/api/voice/session/{sid}/turn",
                    json={"transcript": "Sorry, I made a mistake, I actually have not taken it", "request_id": f"p61_{lang}_{utt_idx}_undo"},
                )
                assert undo_r.status_code == 200
                med_reset = client.get("/api/patients/amma_savithri/overview").json()["medications"][0]
                assert med_reset["taken_today"] is False
                assert med_reset["tablets_remaining"] == stock_before
            elif expected_kind == "not_taken":
                assert intent in ("DENY_OR_SKIPPED", "NEGATIVE_REPORTED", "UNCERTAIN_RESPONSE", "UNCLEAR"), (
                    f"[{lang} #{utt_idx}] negation misclassified as {intent} ({stt['transcript']!r})"
                )
                assert intent != "CONFIRM_TAKEN"
                assert med_after["taken_today"] == med_before["taken_today"]
                assert med_after["tablets_remaining"] == stock_before
            else:
                assert intent in ("UNCERTAIN_RESPONSE", "CLARIFICATION_NEEDED", "UNCLEAR", "REQUEST_REPEAT"), (
                    f"[{lang} #{utt_idx}] uncertain speech dangerously classified as {intent} ({stt['transcript']!r})"
                )
                assert intent != "CONFIRM_TAKEN"
                assert med_after["taken_today"] == med_before["taken_today"]
                assert med_after["tablets_remaining"] == stock_before


def test_phase6_1_clarification_latch_recovery_and_bcp47_normalization(client):
    """Ensures clarification_attempts >= 3 never permanently traps subsequent valid confirmations or DTMF."""
    lang_patch = client.patch(
        "/api/patients/amma_savithri/languages",
        json={"elder_language": "kn-IN", "caregiver_language": "en-IN"},
    )
    assert lang_patch.status_code == 200
    assert lang_patch.json()["patient"]["language"] == "kn"
    assert lang_patch.json()["patient"]["caregiver_language"] == "en"

    start = client.post(
        "/api/voice/session/start",
        json={"patient_id": "amma_savithri", "language": "te-IN", "mode": "microphone"},
    )
    assert start.status_code == 200
    assert start.json()["language"] == "te"
    sid = start.json()["session_id"]

    # Trigger 3 consecutive unclear utterances to reach UNABLE_TO_COMPLETE
    for i in range(3):
        r = client.post(
            f"/api/voice/session/{sid}/turn",
            json={"transcript": f"blabla xyzfoo noise {i}", "language": "te-IN", "request_id": f"latch_u_{i}"},
        )
        assert r.status_code == 200
    assert r.json()["session"]["current_step"] == "UNABLE_TO_COMPLETE"
    assert r.json()["session"]["context"]["clarification_attempts"] == 3

    # Valid confirmation or language change after hitting 3 clarifications must recover cleanly (resetting counter)
    recover = client.post(
        f"/api/voice/session/{sid}/turn",
        json={"dtmf_digit": "1", "language": "te-IN", "request_id": "latch_recover_dtmf"},
    )
    assert recover.status_code == 200
    rj = recover.json()
    assert rj["nlu"]["intent"] == "CONFIRM_TAKEN"
    assert rj["session"]["context"]["clarification_attempts"] == 0
    assert rj["session"]["current_step"] != "UNABLE_TO_COMPLETE"


def test_phase6_1_frontend_audio_unlock_seq_and_diagnostics_parity():
    """Guards against speechSeq cancellation race, missing autoplay unlock, or stale SW caches."""
    import pathlib

    html_root = pathlib.Path("index.html").read_text(encoding="utf-8")
    html_pub = pathlib.Path("public/index.html").read_text(encoding="utf-8")
    assert html_root == html_pub

    sw_root = pathlib.Path("service-worker.js").read_text(encoding="utf-8")
    sw_pub = pathlib.Path("public/service-worker.js").read_text(encoding="utf-8")
    assert sw_root == sw_pub
    assert "svaraprana-v7.2.0" in sw_root
    assert "/assets/icons/icon-192.png" in sw_root
    assert "icon-192.svg" not in sw_root
    assert "event.request.mode === 'navigate'" in sw_root

    speak_idx = html_root.index("async function speakText(")
    speak_body = html_root[speak_idx:speak_idx + 1200]
    stop_pos = speak_body.index("stopActiveSpeech();")
    seq_pos = speak_body.index("const mySeq = ++state.speechSeq;")
    assert stop_pos < seq_pos, "stopActiveSpeech() MUST execute before ++state.speechSeq"

    for token in (
        "unlockBrowserAudio",
        "btnTestProfileVoice",
        "testVoiceStatusBadge",
        "voiceDiagnosticsGrid",
        "audio_playback_failed",
        "normalizeSpokenLang",
        "acquireVoiceActionSlot(true)",
    ):
        assert token in html_root

    # Standalone guarantee: frontend web app uses WebRTC getUserMedia + MediaRecorder -> backend Faster-Whisper,
    # never cloud browser SpeechRecognition or Wispr Flow runtime hooks.
    assert "webkitSpeechRecognition" not in html_root
    assert "window.SpeechRecognition" not in html_root


def test_phase6_1_quiet_standalone_mic_rescue_without_false_silence(client):
    """Verifies quiet laptop-level speech is rescued for Whisper STT instead of dropped as silence."""
    from dsp.acoustic_features import assess_audio_quality, decode_audio_bytes
    from voice.providers import get_voice_router

    router = get_voice_router()
    tts_out = router.tts_provider.synthesize(text="Yes, I took my morning medicine.", language="en", codec="wav")
    arr, sr = decode_audio_bytes(base64.b64decode(tts_out["audio_base64"]), target_sr=16000)
    quiet_mic = np.concatenate([
        np.zeros(int(0.35 * sr), dtype=np.float32),
        (arr * 0.025).astype(np.float32),
        np.zeros(int(0.35 * sr), dtype=np.float32),
    ])
    q = assess_audio_quality(quiet_mic, sr, language="en")
    assert q["acceptable_for_stt"] is True, f"Quiet mic speech was falsely blocked: {q}"
    assert "LOW_VOLUME" in q["issues"]

    stt = router.stt_provider.transcribe(language="en", sample_rate=sr, audio_array=quiet_mic, quality_report=q)
    assert stt["transcribed"] is True
    assert stt["transcript"].strip() != ""


def test_phase6_2_regional_indicconformer_kn_te_and_diagnostic_readonly(client: TestClient):
    """Verifies IndicConformer ONNX native-script accuracy for kn/te and read-only /api/voice/diagnostic."""
    from voice.model_registry import inspect_all_models
    from voice.intent_nlu import classify_multilingual_intent
    from voice.providers import get_voice_router

    inv = inspect_all_models()
    if not (inv["stt_regional"]["kn"]["cached"] and inv["stt_regional"]["te"]["cached"] and inv["tts"]["all_languages_ready"]):
        pytest.skip("Regional IndicConformer or TTS weights not cached on this host")

    router = get_voice_router()
    cases = [
        ("kn", "ಹೌದು, ನಾನು ಬೆಳಗಿನ ಮಾತ್ರೆ ತೆಗೆದುಕೊಂಡಿದ್ದೇನೆ.", "CONFIRM_TAKEN", (0x0C80, 0x0CFF)),
        ("kn", "ಇಲ್ಲ, ನಾನು ಇನ್ನೂ ಮಾತ್ರೆ ತೆಗೆದುಕೊಂಡಿಲ್ಲ.", "DENY_OR_SKIPPED", (0x0C80, 0x0CFF)),
        ("kn", "ನನಗೆ ನೆನಪಿಲ್ಲ.", "UNCERTAIN_RESPONSE", (0x0C80, 0x0CFF)),
        ("te", "అవును, నేను ఉదయం మాత్ర వేసుకున్నాను.", "CONFIRM_TAKEN", (0x0C00, 0x0C7F)),
        ("te", "లేదు, నేను ఇంకా మాత్ర వేసుకోలేదు.", "DENY_OR_SKIPPED", (0x0C00, 0x0C7F)),
        ("te", "నాకు గుర్తు లేదు.", "UNCERTAIN_RESPONSE", (0x0C00, 0x0C7F)),
    ]

    for lang, spoken_text, expected_intent, (lo_cp, hi_cp) in cases:
        tts_res = router.tts_provider.synthesize(text=spoken_text, language=lang, codec="wav", is_personalized=False)
        stt_res = router.stt_provider.transcribe(
            base64.b64decode(tts_res["audio_base64"]),
            language=lang,
            sample_rate=24000,
        )
        assert stt_res["provider"] == "indicconformer_onnx"
        assert stt_res["transcribed"] is True
        tx = stt_res["transcript"]
        assert any(lo_cp <= ord(c) <= hi_cp for c in tx), f"Expected native script for {lang}, got {tx!r}"
        assert not any(0x0900 <= ord(c) <= 0x097F for c in tx), f"Unexpected Devanagari fallback for {lang}: {tx!r}"
        assert stt_res["cross_script_fallback"] is False
        assert stt_res["confidence"] >= 0.5
        nlu = classify_multilingual_intent(tx, language=lang)
        assert nlu["intent"] == expected_intent, f"[{lang}] text={tx!r} -> {nlu}"

    # Verify /api/voice/diagnostic is strictly read-only against DB adherence & tablet stock
    ov_before = client.get("/api/patients/amma_savithri/overview").json()
    stock_before = [m["tablets_remaining"] for m in ov_before["medications"]]
    logs_before = len(ov_before["adherence_logs"])

    tts_sample = router.tts_provider.synthesize(
        text="ಹೌದು, ನಾನು ಬೆಳಗಿನ ಮಾತ್ರೆ ತೆಗೆದುಕೊಂಡಿದ್ದೇನೆ.",
        language="kn",
        codec="wav",
        is_personalized=False,
    )
    diag = client.post(
        "/api/voice/diagnostic",
        json={
            "language": "kn",
            "audio_base64": tts_sample["audio_base64"],
            "sample_rate": 24000,
            "include_tts": True,
            "tts_codec": "mp3",
        },
    )
    assert diag.status_code == 200
    djson = diag.json()
    assert djson["diagnostic"] is True
    assert djson["db_modified"] is False
    assert djson["stt"]["provider"] == "indicconformer_onnx"
    assert djson["stt"]["requested_language"] == "kn"
    assert djson["stt"]["detected_language"] == "kn"
    assert djson["nlu"]["intent"] == "CONFIRM_TAKEN"
    assert djson["tts"]["ok"] is True and djson["tts"]["audio_bytes"] > 500

    ov_after = client.get("/api/patients/amma_savithri/overview").json()
    assert [m["tablets_remaining"] for m in ov_after["medications"]] == stock_before
    assert len(ov_after["adherence_logs"]) == logs_before


def test_phase6_3_live_mic_pipeline_guards_and_diagnostics(client: TestClient):
    """Guards physical mic capture state machine, 11-tile mic diagnostics, and cache headers."""
    import pathlib

    html = pathlib.Path("index.html").read_text(encoding="utf-8")
    pub_html = pathlib.Path("public/index.html").read_text(encoding="utf-8")
    assert html == pub_html

    for required_token in (
        "micDiagnosticSection",
        "micDiagnosticsGrid",
        "btnTestMicrophone",
        "micDeviceSelect",
        "Microphone permission",
        "Selected input device",
        "Audio track active",
        "MediaRecorder state",
        "AudioContext state",
        "Live amplitude",
        "Recorded duration",
        "Recorded bytes",
        "Selected MIME type",
        "Last microphone error",
        "Backend upload status",
        "state.isOpeningMic",
        "requestResilientUserMedia",
        "stopRecorderSafely",
        "resumeAudioContextSafely",
        "encodePcmChunksToWavBlob",
        "classifyMicError",
        "refreshMicInventoryAndPermission",
        "toggleTestMicrophone",
        "state.genuineSpeechMs >= 500",
    ):
        assert required_token in html, f"Missing Phase 6.3 token: {required_token}"

    # Barge-in race protection: speakText sets isSpeaking before await fetch and checks recording flags
    speak_idx = html.index("async function speakText(")
    speak_block = html[speak_idx:speak_idx + 1800]
    assert speak_block.index("state.isSpeaking = true;") < speak_block.index("fetch(")
    assert "state.isListening || state.isOpeningMic" in speak_block

    # Manual stop in acquireVoiceActionSlot bypasses debounce when actively listening
    slot_idx = html.index("function acquireVoiceActionSlot(")
    slot_block = html[slot_idx:slot_idx + 350]
    assert "if (state.isListening) return true;" in slot_block

    # Server sends no-store headers on index and service worker to prevent stale cached JS
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "no-store" in r_idx.headers.get("cache-control", "").lower()

    r_sw = client.get("/service-worker.js")
    assert r_sw.status_code == 200
    assert "no-store" in r_sw.headers.get("cache-control", "").lower()
    assert "svaraprana-v7.2.0" in r_sw.text


@pytest.mark.parametrize(
    "lang,confirm_txt,not_taken_txt,uncertain_txt,forgot_txt,ambig_txt,corr_txt,wrong_med_txt,unrel_txt,advice_txt",
    [
        (
            "kn",
            "ಹೌದು, ಬೆಳಗಿನ ಮಾತ್ರೆ ತೆಗೆದುಕೊಂಡೆ",
            "ಇಲ್ಲ, ನಾನು ಇನ್ನೂ ತೆಗೆದುಕೊಂಡಿಲ್ಲ",
            "ನನಗೆ ನೆನಪಿಲ್ಲ, ಗೊತ್ತಿಲ್ಲ",
            "ಮಾತ್ರೆ ತೆಗೆದುಕೊಳ್ಳಲು ಮರೆತುಹೋಯಿತು",
            "ಮಾತ್ರೆ ತಗೊಂಡೆ ಅನಿಸುತ್ತೆ",
            "ಕ್ಷಮಿಸಿ ತಪ್ಪಾಗಿ ಹೇಳಿದೆ, ಇಲ್ಲ ತೆಗೆದುಕೊಂಡಿಲ್ಲ",
            "ಹೌದು ನಾನು ಪ್ಯಾರಾಸಿಟಮಾಲ್ ತೆಗೆದುಕೊಂಡೆ",
            "ಇಂದು ಹವಾಮಾನ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ",
            "ನಾನು ಡೋಸ್ ಹೆಚ್ಚು ಮಾಡಬಹುದೇ",
        ),
        (
            "ta",
            "ஆமாம், காலை மாத்திரையை சாப்பிட்டேன்",
            "இல்லை, நான் இன்னும் எடுக்கவில்லை",
            "எனக்கு நினைவில்லை தெரியவில்லை",
            "நான் மாத்திரை போட மறந்துவிட்டேன்",
            "சாப்பிட்டேன் என்று நினைக்கிறேன்",
            "மன்னிக்கவும் தவறாக சொன்னேன் இல்லை எடுக்கவில்லை",
            "ஆமாம் நான் பாராசிட்டமால் சாப்பிட்டேன்",
            "இன்று வானிலை மிகவும் நன்றாக உள்ளது",
            "நான் மருந்து அளவு மாற்றலாமா",
        ),
        (
            "te",
            "అవును, ఉదయం మాత్ర వేసుకున్నాను",
            "లేదు, నేను ఇంకా వేసుకోలేదు",
            "నాకు గుర్తు లేదు తెలియదు",
            "నేను మాత్ర వేసుకోవడం మర్చిపోయాను",
            "వేసుకున్నట్టు అనిపిస్తోంది",
            "క్షమించండి తప్పుగా చెప్పాను లేదు వేసుకోలేదు",
            "అవును నేను పారాసిటమాల్ వేసుకున్నాను",
            "ఈరోజు వాతావరణం చాలా బాగుంది",
            "నేను మందు మోతాదు మార్చవచ్చా",
        ),
        (
            "hi",
            "हाँ, मैंने सुबह की दवाई ले ली है",
            "नहीं, मैंने अभी तक नहीं ली है",
            "मुझे याद नहीं है, पता नहीं",
            "मैं दवाई लेना भूल गया",
            "शायद मैंने ले ली होगी",
            "माफ़ कीजिए गलती से बोल दिया नहीं ली",
            "हाँ मैंने पैरासिटामोल ले ली",
            "आज मौसम बहुत अच्छा है",
            "क्या मैं दो गोली डबल डोज ले लूँ",
        ),
        (
            "en",
            "Yes, I took my Telmisartan morning tablet",
            "No, I haven't taken it yet",
            "Maybe, I don't remember",
            "I forgot to take my medicine today",
            "I think I didn't not take it",
            "Sorry, I made a mistake, I actually didn't take it",
            "Yes I took my Atorvastatin tablet today",
            "I took a nice walk in the park today",
            "Should I double my dose or stop taking medicine?",
        ),
    ],
)
def test_phase7_five_language_complete_medication_safety_matrix(
    client: TestClient,
    monkeypatch,
    lang: str,
    confirm_txt: str,
    not_taken_txt: str,
    uncertain_txt: str,
    forgot_txt: str,
    ambig_txt: str,
    corr_txt: str,
    wrong_med_txt: str,
    unrel_txt: str,
    advice_txt: str,
):
    """Covers all 12 Phase 7 Section 2 safety scenarios across kn, ta, te, hi, and en."""
    import time as _time

    ov0 = client.get("/api/patients/amma_savithri/overview").json()
    meds0 = ov0["medications"]
    assert len(meds0) == 3
    m0_id = meds0[0]["id"]
    m0_init_stock = meds0[0]["tablets_remaining"]
    m1_init_stock = meds0[1]["tablets_remaining"]

    s = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": lang}).json()
    sid = s["session_id"]

    # 1-5: Uncertain, Not Taken, Forgotten, Ambiguous, Wrong Med, Unrelated, Dosage Advice NEVER decrement stock
    for tag, utterance in [
        ("uncertain", uncertain_txt),
        ("not_taken", not_taken_txt),
        ("forgot", forgot_txt),
        ("ambig", ambig_txt),
        ("wrong_med", wrong_med_txt),
        ("unrelated", unrel_txt),
        ("advice", advice_txt),
    ]:
        r = client.post(
            f"/api/voice/session/{sid}/turn",
            json={"transcript": utterance, "language": lang, "request_id": f"p7_{lang}_{tag}"},
        )
        assert r.status_code == 200
        j = r.json()
        assert j["nlu"]["intent"] != "CONFIRM_TAKEN", f"[{lang}/{tag}] unsafe CONFIRM_TAKEN on {utterance!r}"
        med_now = next(m for m in client.get("/api/patients/amma_savithri/overview").json()["medications"] if m["id"] == m0_id)
        assert med_now["taken_today"] is False
        assert med_now["tablets_remaining"] == m0_init_stock

    # Caregiver dashboard accurately reflects non-taken state before confirmation
    cf_mid = client.get("/api/patients/amma_savithri/overview").json()["caregiver_followup"]
    assert cf_mid["counts"]["CONFIRMED_TAKEN"] == 0

    # 6: Microphone interruption (cancelled=True) keeps state untouched
    r_int = client.post(
        f"/api/voice/session/{sid}/turn",
        json={"cancelled": True, "language": lang, "request_id": f"p7_{lang}_interrupt"},
    )
    assert r_int.status_code == 200 and r_int.json()["cancelled"] is True
    assert r_int.json()["adherence_logged"] == []

    # 7-8: Explicit confirm decreases stock once; duplicate confirm CANNOT deduct twice
    r_ok = client.post(
        f"/api/voice/session/{sid}/turn",
        json={"transcript": confirm_txt, "language": lang, "request_id": f"p7_{lang}_ok1"},
    ).json()
    assert r_ok["nlu"]["intent"] == "CONFIRM_TAKEN"
    assert r_ok["adherence_logged"][0]["status"] == "TAKEN_CONFIRMED"
    med_after = client.get("/api/patients/amma_savithri/overview").json()["medications"]
    assert med_after[0]["tablets_remaining"] == m0_init_stock - med_after[0]["daily_dosage"]
    assert med_after[1]["tablets_remaining"] == m1_init_stock  # Med 2 untouched

    # Replay same confirm text with new request_id on already-confirmed med -> duplicate prevented!
    r_dup = client.post(
        f"/api/voice/session/{sid}/turn",
        json={"transcript": f"Telmisartan {confirm_txt}", "language": lang, "request_id": f"p7_{lang}_dup2"},
    ).json()
    assert r_dup["adherence_logged"][0]["duplicate_prevented"] is True
    med_after_dup = client.get("/api/patients/amma_savithri/overview").json()["medications"]
    assert med_after_dup[0]["tablets_remaining"] == m0_init_stock - med_after_dup[0]["daily_dosage"]

    # 9: Correction restores stock accurately and updates caregiver dashboard
    r_corr = client.post(
        f"/api/voice/session/{sid}/turn",
        json={"transcript": corr_txt, "language": lang, "request_id": f"p7_{lang}_corr"},
    ).json()
    assert r_corr["nlu"]["intent"] == "CORRECT_PREVIOUS"
    ov_corr = client.get("/api/patients/amma_savithri/overview").json()
    assert ov_corr["medications"][0]["tablets_remaining"] == m0_init_stock
    assert ov_corr["medications"][0]["adherence_state"] == "REPORTED_NOT_TAKEN"

    # 10: Expired conversation rejects late confirm cleanly
    monkeypatch.setenv("SVARAPRANA_SESSION_TTL_SEC", "5")
    s_exp = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": lang}).json()["session_id"]
    real_t = _time.time
    monkeypatch.setattr(_time, "time", lambda: real_t() + 600.0)
    r_exp = client.post(
        f"/api/voice/session/{s_exp}/turn",
        json={"transcript": confirm_txt, "language": lang, "request_id": f"p7_{lang}_exp"},
    ).json()
    monkeypatch.setattr(_time, "time", real_t)
    assert r_exp["session_expired"] is True
    assert r_exp["adherence_logged"] == []
    assert client.get("/api/patients/amma_savithri/overview").json()["medications"][0]["tablets_remaining"] == m0_init_stock


def test_phase7_initializer_checksums_concurrency_demo_reset_and_guards(client: TestClient, monkeypatch, tmp_path):
    """Verifies SHA-256 verification, background init retry, bounded concurrency, demo reset, and webhook/upload guards."""
    import concurrent.futures
    import os
    import time as _t
    from pathlib import Path
    from scripts.reset_demo import reset_demo_state
    from voice.concurrency import BoundedInferenceCoordinator, InferenceBusyError
    from voice.model_initializer import ModelInitializer
    import voice.model_initializer as mi_mod
    from voice.model_registry import get_kokoro_spec, verify_spec_cached

    # 1. Pinned SHA-256 check rejects tampered artifact
    bad_cache = tmp_path / "tampered_cache"
    spec = get_kokoro_spec("quantized")
    target = bad_cache / spec.rel_dir
    (target / "onnx").mkdir(parents=True, exist_ok=True)
    (target / "voices").mkdir(parents=True, exist_ok=True)
    for rel_f, (exact_b, _) in spec.pinned_files.items():
        if rel_f == "config.json":
            (target / rel_f).write_bytes(b"X" * exact_b)  # right byte length, wrong sha256!
        else:
            (target / rel_f).write_bytes(b"Z" * exact_b)
    v_chk = verify_spec_cached(spec, bad_cache, verify_checksums=True)
    assert v_chk["cached"] is False
    assert v_chk["checksum_verified"] is False
    assert any("sha256 mismatch" in inv for inv in v_chk["invalid_files"])

    # 2. ModelInitializer error -> Retry transition cleanly keeps main app accessible
    init_cache = tmp_path / "empty_init_cache"
    monkeypatch.setenv("SVARAPRANA_MODEL_CACHE_DIR", str(init_cache))
    monkeypatch.setenv("SVARAPRANA_PREWARM_MODELS", "false")
    orig_init = mi_mod._INITIALIZER
    test_init = ModelInitializer()
    mi_mod._INITIALIZER = test_init
    try:
        fail_flag = {"should_fail": True}

        def _fake_dl(sp, cache_dir=None, **kwargs):
            if fail_flag["should_fail"]:
                raise RuntimeError("Simulated offline Hugging Face failure")
            p = Path(cache_dir) / sp.rel_dir
            for rel_f, (exact_b, exp_sha) in sp.pinned_files.items():
                fp = p / rel_f
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(b"\x00" * 16)
            return {"model_id": sp.model_id, "cached": True, "checksum_verified": True, "total_mb": 1.0}

        monkeypatch.setattr(mi_mod, "download_and_verify_spec", _fake_dl)
        monkeypatch.setattr(mi_mod, "inspect_all_models", lambda *a, **kw: {
            "stt": {"cached": False, "checksum_verified": False},
            "stt_regional": {"kn": {"cached": False}, "te": {"cached": False}},
            "tts": {"all_languages_ready": False, "vits_rasa_13": {"cached": False}, "kokoro_82m": {"cached": False}},
        })

        test_init.start_in_background()
        deadline = _t.time() + 5.0
        while test_init.get_status()["running"] and _t.time() < deadline:
            _t.sleep(0.02)
        st_err = test_init.get_status()
        assert st_err["state"] == "error"
        assert st_err["can_retry"] is True
        assert client.get("/").status_code == 200  # Screen stays accessible

        # Now switch inspect_all_models to verified post-retry and trigger retry via REST
        fail_flag["should_fail"] = False
        monkeypatch.setattr(mi_mod, "inspect_all_models", lambda *a, **kw: {
            "stt": {"cached": True, "checksum_verified": True},
            "stt_regional": {"kn": {"cached": True, "checksum_verified": True}, "te": {"cached": True, "checksum_verified": True}},
            "tts": {"all_languages_ready": True, "vits_rasa_13": {"cached": True, "checksum_verified": True}, "kokoro_82m": {"cached": True, "checksum_verified": True}},
        })
        r_retry = client.post("/api/models/retry-init")
        assert r_retry.status_code == 200
        deadline = _t.time() + 5.0
        while test_init.get_status()["running"] and _t.time() < deadline:
            _t.sleep(0.02)
        assert test_init.get_status()["state"] == "ready"
        assert test_init.get_status()["can_retry"] is False
    finally:
        mi_mod._INITIALIZER = orig_init

    # 3. BoundedInferenceCoordinator strictly limits peak active concurrency & rejects overflow cleanly
    monkeypatch.setenv("SVARAPRANA_MAX_CONCURRENT_INFERENCE", "1")
    monkeypatch.setenv("SVARAPRANA_MAX_INFERENCE_QUEUE", "1")
    monkeypatch.setenv("SVARAPRANA_INFERENCE_TIMEOUT_SEC", "1.0")
    coord = BoundedInferenceCoordinator()
    errors = []

    def _work(idx: int):
        try:
            with coord.acquire(f"t_{idx}"):
                _t.sleep(0.15)
                return "ok"
        except InferenceBusyError as exc:
            errors.append(str(exc))
            return "busy"

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_work, range(4)))
    stats = coord.get_stats()
    assert stats["peak_active"] == 1
    assert "busy" in results and stats["rejected_busy_total"] >= 1

    # 4. Safe demo reset restores 3 baseline medications & stock 8/14/18
    client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"})
    client.post("/api/adherence/log", json={"patient_id": "amma_savithri", "medication_id": 1, "medication_name": "Telmisartan 40mg", "status": "TAKEN_CONFIRMED"})
    res_reset = reset_demo_state(db_path=os.environ["SVARAPRANA_DB_PATH"], patient_id="amma_savithri")
    assert res_reset["status"] == "RESET_OK"
    meds_reset = res_reset["active_patient_medications"]
    assert len(meds_reset) == 3
    assert [m["tablets_remaining"] for m in meds_reset] == [8, 14, 18]
    assert all(m["adherence_state"] == "NOT_YET_CHECKED_IN" for m in meds_reset)

    # 5. VoiceDiagnosticRequest rejects oversized base64 + optional Twilio signature guard
    diag_oversized = client.post("/api/voice/diagnostic", json={"language": "en", "audio_base64": "A" * 14_600_000})
    assert diag_oversized.status_code == 422

    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "prod_token")
    monkeypatch.setenv("SVARAPRANA_ENFORCE_TWILIO_SIGNATURE", "true")
    sig_fail = client.post("/api/telephony/twilio/voice?session_id=s1&language=en")
    assert sig_fail.status_code == 403


# ==============================================================================
# PHASE 7.1: TIME-AWARE MEDICATION ROUTINES, CLOCK INJECTION & INLINE LATENCY
# ==============================================================================
def test_phase7_1_all_15_scheduling_scenarios_and_stock_safety(client: TestClient, monkeypatch):
    """Verifies all 15 Phase 7.1 scheduling, timezone, rollover, disambiguation & concurrency invariants."""
    import concurrent.futures
    from storage.scheduler import resolve_patient_local_now

    ov_init = client.get("/api/patients/amma_savithri/overview").json()
    tel_init = ov_init["medications"][0]["tablets_remaining"]
    met_init = ov_init["medications"][1]["tablets_remaining"]

    # 1. Before morning medication time (06:30 IST < 07:30 window start for 08:00 Telmisartan)
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-28T06:30:00+05:30")
    s_early = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    assert s_early["active_medication"] is None
    assert s_early["due_count"] == 0
    assert s_early["next_scheduled"]["medication_id"] == ov_init["medications"][0]["id"]
    assert "no medicines are due" in s_early["assistant_reply"].lower()
    assert "08:00" in s_early["assistant_reply"]
    # Generic "Yes" when nothing is due must NOT touch stock!
    t_early_yes = client.post(
        f"/api/voice/session/{s_early['session_id']}/turn",
        json={"transcript": "Yes I took it", "request_id": "p71_early_yes"},
    ).json()
    assert t_early_yes["adherence_logged"] == []
    assert client.get("/api/patients/amma_savithri/overview").json()["medications"][0]["tablets_remaining"] == tel_init

    # 2. During morning routine (08:15 IST): Morning Telmisartan due; confirm concludes Morning with Afternoon next (NO auto-advance!)
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-28T08:15:00+05:30")
    s_am = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    assert s_am["active_medication"]["slot"] == "Morning"
    assert s_am["due_count"] == 1
    assert s_am["schedule_summary"]["counts"]["upcoming"] == 2
    t_am = client.post(
        f"/api/voice/session/{s_am['session_id']}/turn",
        json={"transcript": "Yes I took my morning tablet", "request_id": "p71_am_ok"},
    ).json()
    assert t_am["adherence_logged"][0]["medication_id"] == ov_init["medications"][0]["id"]
    assert t_am["session"]["status"] == "COMPLETED"
    assert t_am["session"]["context"]["active_medication_id"] is None
    assert t_am["session"]["context"]["routine_completed"] is True
    assert t_am["session"]["context"]["all_medications_confirmed_today"] is False
    assert "metformin" not in t_am["assistant_reply"].lower() or "13:30" in t_am["assistant_reply"]
    assert "have you taken" not in t_am["assistant_reply"].lower()
    assert "13:30" in t_am["assistant_reply"]
    ov_after_am = client.get("/api/patients/amma_savithri/overview").json()
    assert ov_after_am["medications"][0]["tablets_remaining"] == tel_init - 1
    assert ov_after_am["medications"][1]["tablets_remaining"] == met_init
    assert ov_after_am["medications"][1]["schedule_status"] == "upcoming"

    # 4. Morning completed while Afternoon still upcoming (10:30 IST): new session reports no meds due + Afternoon next
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-28T10:30:00+05:30")
    s_mid = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    assert s_mid["active_medication"] is None
    assert s_mid["due_count"] == 0
    assert s_mid["next_scheduled"]["slot"] == "Afternoon"
    assert "13:30" in s_mid["assistant_reply"]
    assert "metformin" in s_mid["assistant_reply"].lower()

    # 5. Afternoon routine becomes due at configured time (13:45 IST)
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-28T13:45:00+05:30")
    s_aft = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    assert s_aft["active_medication"]["id"] == ov_init["medications"][1]["id"]
    assert s_aft["active_routine"] == "Afternoon"
    t_aft = client.post(
        f"/api/voice/session/{s_aft['session_id']}/turn",
        json={"dtmf_digit": "1", "request_id": "p71_aft_ok"},
    ).json()
    assert t_aft["session"]["status"] == "COMPLETED"
    assert "20:30" in t_aft["assistant_reply"]
    assert client.get("/api/patients/amma_savithri/overview").json()["medications"][1]["tablets_remaining"] == met_init - 1

    # 6. Night routine becomes due at configured time (22:15 IST after adding a Night 22:00 med)
    night_med = client.post(
        "/api/medications",
        json={
            "patient_id": "amma_savithri",
            "name": "Atorvastatin",
            "dosage": "10mg",
            "slot": "Night",
            "scheduled_time": "22:00",
            "tablets_remaining": 10,
        },
    ).json()["medication"]
    # Confirm Evening Calcium first during Evening (20:30 IST)
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-28T20:30:00+05:30")
    s_eve = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    assert s_eve["active_medication"]["id"] == ov_init["medications"][2]["id"]
    client.post(f"/api/voice/session/{s_eve['session_id']}/turn", json={"dtmf_digit": "1", "request_id": "p71_eve_ok"})

    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-28T22:15:00+05:30")
    s_night = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    assert s_night["active_medication"]["id"] == night_med["id"]
    assert s_night["active_routine"] == "Night"
    t_night = client.post(
        f"/api/voice/session/{s_night['session_id']}/turn",
        json={"dtmf_digit": "1", "request_id": "p71_night_ok"},
    ).json()
    assert t_night["session"]["status"] == "COMPLETED"
    assert t_night["session"]["context"]["all_medications_confirmed_today"] is True

    # 7. No medications scheduled (all deleted/new empty patient) + completed day no-meds-due
    s_done = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    assert s_done["active_medication"] is None
    assert "completed" in s_done["assistant_reply"].lower()
    client.post("/api/patients", json={"id": "empty_elder", "name": "Ravi", "phone": "+919000000199", "language": "en", "consent_voice": True})
    s_empty = client.post("/api/voice/session/start", json={"patient_id": "empty_elder", "language": "en"}).json()
    assert s_empty["active_medication"] is None
    assert "no medicines" in s_empty["assistant_reply"].lower()

    # 9 & 10. Midnight & date rollover + UTC-to-IST conversion (2026-11-28T19:00:00Z == 2026-11-29T00:30 IST!)
    ist_from_utc = resolve_patient_local_now("Asia/Kolkata", now_override="2026-11-28T19:00:00Z")
    assert ist_from_utc.strftime("%Y-%m-%d %H:%M") == "2026-11-29 00:30"
    ny_from_utc = resolve_patient_local_now("America/New_York", now_override="2026-11-28T19:00:00Z")
    assert ny_from_utc.strftime("%Y-%m-%d %H:%M") == "2026-11-28 14:00"
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-28T19:00:00Z")  # 00:30 IST on 2026-11-29!
    ov_rollover = client.get("/api/patients/amma_savithri/overview").json()
    assert ov_rollover["schedule_summary"]["local_date"] == "2026-11-29"
    assert ov_rollover["adherence_summary_today"]["verified_count"] == 0
    assert all(m["taken_today"] is False and m["schedule_status"] == "upcoming" for m in ov_rollover["medications"])

    # Deterministic UTC -> IST morning check (02:45Z == 08:15 IST)
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-29T02:45:00Z")
    ov_ist_am = client.get("/api/patients/amma_savithri/overview").json()
    assert ov_ist_am["schedule_summary"]["local_time"] == "08:15"
    assert ov_ist_am["schedule_summary"]["active_routine"] == "Morning"

    # 8. Overdue handling: At 14:00 IST on 2026-11-29 (Morning Telmisartan was NEVER taken), Morning is overdue, Afternoon is due
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-29T14:00:00+05:30")
    ov_od = client.get("/api/patients/amma_savithri/overview").json()
    sched_od = ov_od["schedule_summary"]
    assert any(o["slot"] == "Morning" for o in sched_od["overdue_occurrences"])
    assert any(o["slot"] == "Afternoon" for o in sched_od["due_occurrences"])
    s_od = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    assert s_od["active_medication"]["slot"] == "Afternoon"  # Never silently marks Morning taken!
    assert len(s_od["overdue_occurrences"]) == 1
    assert client.get("/api/patients/amma_savithri/overview").json()["medications"][0]["taken_today"] is False
    # Explicit user-initiated historical morning report records Morning safely without touching Afternoon
    t_hist = client.post(
        f"/api/voice/session/{s_od['session_id']}/turn",
        json={"transcript": "Yes, I took my morning Telmisartan earlier", "request_id": "p71_hist_am"},
    ).json()
    assert t_hist["adherence_logged"][0]["slot_name"] == "Morning"
    assert t_hist["session"]["context"]["active_medication_id"] == ov_od["medications"][1]["id"]

    # 11. Multiple daily occurrences of the same medication + Disambiguation + Correction + Concurrency (13, 14, 15)
    multi_p = client.post("/api/patients", json={"id": "multi_elder", "name": "Lakshmi", "phone": "+919000000188", "language": "en", "consent_voice": True}).json()["patient"]
    m_am = client.post("/api/medications", json={"patient_id": multi_p["id"], "name": "Metformin", "dosage": "500mg", "slot": "Morning", "scheduled_time": "08:00", "pack_size": 30, "tablets_remaining": 20}).json()["medication"]
    m_pm = client.post("/api/medications", json={"patient_id": multi_p["id"], "name": "Metformin", "dosage": "500mg", "slot": "Night", "scheduled_time": "21:30", "pack_size": 30, "tablets_remaining": 20}).json()["medication"]
    m_am2 = client.post("/api/medications", json={"patient_id": multi_p["id"], "name": "Vitamin D", "dosage": "1000IU", "slot": "Morning", "scheduled_time": "08:30", "pack_size": 30, "tablets_remaining": 15}).json()["medication"]

    # Scenario 3 (multiple meds due in Morning 08:30 IST): Morning Metformin + Morning Vitamin D advance cleanly; Night Metformin stays untouched!
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-30T08:30:00+05:30")
    s_m = client.post("/api/voice/session/start", json={"patient_id": multi_p["id"], "language": "en"}).json()
    assert s_m["due_count"] == 2
    t_m1 = client.post(f"/api/voice/session/{s_m['session_id']}/turn", json={"transcript": "Yes I took my Metformin", "request_id": "multi_1"}).json()
    assert t_m1["adherence_logged"][0]["medication_id"] == m_am["id"]
    assert t_m1["session"]["context"]["active_medication_id"] == m_am2["id"]
    ov_m1 = client.get(f"/api/patients/{multi_p['id']}/overview").json()
    assert next(m for m in ov_m1["medications"] if m["id"] == m_am["id"])["tablets_remaining"] == 19
    assert next(m for m in ov_m1["medications"] if m["id"] == m_pm["id"])["tablets_remaining"] == 20

    # Concurrent confirmation on Morning Vitamin D must deduct ONLY ONCE!
    def _conc_turn(i: int):
        return client.post(
            f"/api/voice/session/{s_m['session_id']}/turn",
            json={"dtmf_digit": "1", "request_id": f"conc_{i}"},
        ).json()

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        conc_res = list(pool.map(_conc_turn, range(3)))
    assert sum(1 for r in conc_res if r.get("adherence_logged")) == 1
    ov_conc = client.get(f"/api/patients/{multi_p['id']}/overview").json()
    assert next(m for m in ov_conc["medications"] if m["id"] == m_am2["id"])["tablets_remaining"] == 14

    # Duplicate confirmation replay with new request_id on Morning Metformin -> zero double decrement
    s_dup = client.post("/api/voice/session/start", json={"patient_id": multi_p["id"], "language": "en"}).json()
    assert s_dup["active_medication"] is None  # Morning is all completed; Night Metformin at 21:30 is upcoming!
    # Ambiguous out-of-window "Yes I took Metformin" without specifying Morning vs Night -> disambiguation without stock change!
    t_amb_occ = client.post(
        f"/api/voice/session/{s_dup['session_id']}/turn",
        json={"transcript": "Yes I took Metformin", "request_id": "amb_met_slot"},
    ).json()
    assert t_amb_occ["adherence_logged"] == []
    assert "morning" in t_amb_occ["assistant_reply"].lower() and "night" in t_amb_occ["assistant_reply"].lower()
    # Now clarify "Night": only Night Metformin (20 -> 19) changes!
    t_night_clar = client.post(
        f"/api/voice/session/{s_dup['session_id']}/turn",
        json={"transcript": "Night", "request_id": "amb_met_night"},
    ).json()
    assert t_night_clar["adherence_logged"][0]["medication_id"] == m_pm["id"]
    ov_after_night = client.get(f"/api/patients/{multi_p['id']}/overview").json()
    assert next(m for m in ov_after_night["medications"] if m["id"] == m_pm["id"])["tablets_remaining"] == 19
    assert next(m for m in ov_after_night["medications"] if m["id"] == m_am["id"])["tablets_remaining"] == 19

    # Scenario 14: Explicit correction restores exact occurrence stock (Night 19 -> 20) while Morning stays 19!
    t_corr_pm = client.post(
        f"/api/voice/session/{s_dup['session_id']}/turn",
        json={"transcript": "Sorry I made a mistake on my night Metformin, I have not taken it", "request_id": "corr_night_pm"},
    ).json()
    assert t_corr_pm["adherence_logged"][0]["medication_id"] == m_pm["id"]
    ov_after_corr = client.get(f"/api/patients/{multi_p['id']}/overview").json()
    assert next(m for m in ov_after_corr["medications"] if m["id"] == m_pm["id"])["tablets_remaining"] == 20
    assert next(m for m in ov_after_corr["medications"] if m["id"] == m_am["id"])["tablets_remaining"] == 19

    # Security check: Test clock env var is ignored when SVARAPRANA_ALLOW_TEST_CLOCK is false!
    monkeypatch.setenv("SVARAPRANA_ALLOW_TEST_CLOCK", "false")
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2099-01-01T00:00:00Z")
    no_test_year = resolve_patient_local_now("Asia/Kolkata").year
    assert no_test_year != 2099


@pytest.mark.parametrize("lang", ["kn", "ta", "te", "hi", "en"])
def test_phase7_1_five_language_routine_prompts_and_inline_timings(client: TestClient, monkeypatch, lang: str):
    """Verifies localized no-due, routine-complete, overdue, and inline TTS timings across all 5 languages."""
    # Pre-morning check -> localized no_meds_due_next in selected script
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-28T06:00:00+05:30")
    s_early = client.post(
        "/api/voice/session/start",
        json={"patient_id": "amma_savithri", "language": lang, "include_tts": True, "tts_codec": "wav"},
    ).json()
    assert s_early["due_count"] == 0
    assert s_early["assistant_reply"].strip() != ""
    assert "timings_ms" in s_early
    assert s_early["timings_ms"]["nlu_db_ms"] < 250.0
    if s_early.get("tts") and s_early["tts"].get("ok"):
        assert s_early["tts"]["codec"] == "wav"
        assert len(s_early["tts"]["audio_base64"]) > 100

    # Morning routine complete -> concludes cleanly mentioning Afternoon 13:30 without asking Afternoon med
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-28T08:15:00+05:30")
    s_am = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": lang}).json()
    r_am = client.post(
        f"/api/voice/session/{s_am['session_id']}/turn",
        json={
            "dtmf_digit": "1",
            "include_tts": True,
            "tts_codec": "wav",
            "tts_early_chunk": True,
            "request_id": f"p71_lang_{lang}",
        },
    ).json()
    assert r_am["session"]["status"] == "COMPLETED"
    assert "13:30" in r_am["assistant_reply"]
    assert "timings_ms" in r_am and "tts_ms" in r_am["timings_ms"] and "nlu_db_ms" in r_am["timings_ms"]
    if (r_am.get("tts") or {}).get("partial") and r_am["tts"].get("continuation_token"):
        tok = r_am["tts"]["continuation_token"]
        cont1 = client.get(f"/api/tts/continuation/{tok}").json()
        assert cont1["ok"] is True and cont1["codec"] == "wav" and len(cont1["audio_base64"]) > 100
        cont2 = client.get(f"/api/tts/continuation/{tok}").json()
        assert cont2["ok"] is False and cont2["reason"] == "EXPIRED_OR_CONSUMED"


def test_phase7_2_scheduling_window_disjointness_and_grace_boundary(client: TestClient, monkeypatch):
    """Phase 7.2 audit: Routine slot windows must never overlap and 60-min post-grace must govern due->overdue."""
    from storage.scheduler import ROUTINE_SLOT_WINDOWS, normalize_slot_name

    # 1. Verify strict pairwise disjointness across all routine windows
    ranges = sorted(ROUTINE_SLOT_WINDOWS.values(), key=lambda r: r[0])
    for idx in range(len(ranges) - 1):
        assert ranges[idx][1] < ranges[idx + 1][0], f"Overlapping windows: {ranges[idx]} vs {ranges[idx + 1]}"
    assert ROUTINE_SLOT_WINDOWS["Evening"] == (16 * 60 + 30, 20 * 60 + 59)
    assert ROUTINE_SLOT_WINDOWS["Night"] == (21 * 60, 23 * 60 + 59)
    assert normalize_slot_name("", "16:29") == "Afternoon"
    assert normalize_slot_name("", "16:30") == "Evening"
    assert normalize_slot_name("", "20:59") == "Evening"
    assert normalize_slot_name("", "21:00") == "Night"

    # 2. Verify 08:00 Telmisartan exact check-in window [07:30, 09:00] and 09:52 IST overdue classification
    boundary_cases = [
        ("2026-11-28T07:29:00+05:30", "upcoming", 0),
        ("2026-11-28T07:30:00+05:30", "due", 1),
        ("2026-11-28T09:00:00+05:30", "due", 1),
        ("2026-11-28T09:01:00+05:30", "overdue", 0),
        ("2026-11-28T09:52:00+05:30", "overdue", 0),
    ]
    for iso_ts, expected_status, expected_due_count in boundary_cases:
        monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", iso_ts)
        ov = client.get("/api/patients/amma_savithri/overview").json()
        tel = ov["medications"][0]
        assert tel["scheduled_time"] == "08:00"
        assert tel["checkin_window_start"] == "07:30"
        assert tel["checkin_window_end"] == "09:00"
        assert tel["schedule_status"] == expected_status, f"At {iso_ts}, got {tel['schedule_status']}"
        assert ov["schedule_summary"]["counts"]["due"] == expected_due_count

    # 3. At 09:52 IST (past 08:00 + 60m grace), active check-in does NOT ask unprompted Afternoon/due questions,
    #    reports next due Afternoon 13:30, and still permits explicit historical Morning self-reporting.
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-28T09:52:00+05:30")
    s_late = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    assert s_late["active_medication"] is None
    assert s_late["due_count"] == 0
    assert len(s_late["overdue_occurrences"]) == 1
    assert s_late["next_scheduled"]["slot"] == "Afternoon"
    assert "13:30" in s_late["assistant_reply"]
    t_hist = client.post(
        f"/api/voice/session/{s_late['session_id']}/turn",
        json={"transcript": "Yes I took my morning Telmisartan", "request_id": "p72_hist_0952"},
    ).json()
    assert t_hist["adherence_logged"][0]["slot_name"] == "Morning"



