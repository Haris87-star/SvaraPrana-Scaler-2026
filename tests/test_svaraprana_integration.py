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
    """Creates an isolated temporary SQLite database per test function."""
    db_file = tmp_path / "test_svaraprana.db"
    monkeypatch.setenv("SVARAPRANA_DB_PATH", str(db_file))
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
    ):
        monkeypatch.delenv(key, raising=False)
    db_mod._default_db = None
    yield TestClient(app)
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
    resp = client.get("/api/system/health")
    assert resp.status_code == 200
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
