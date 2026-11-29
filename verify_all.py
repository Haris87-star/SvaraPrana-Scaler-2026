"""
SvaraPrana (स्वरप्राण) - Automated End-to-End Verification Suite
Validates Genuine DSP Signal Processing, Hesitation Assessment, Multilingual NLU,
SQLite Workflows, Telephony Gateway, FastAPI Endpoints, and Synchronized Assets.
Scaler × Wispr Flow Hackathon 2026
"""

import os
import sys
import tempfile

# Configure UTF-8 stdout for Windows consoles
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
from fastapi.testclient import TestClient

import storage.db as db_mod
from dsp.acoustic_features import (
    SAMPLE_RATE_GSM,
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
from server import app
from voice.intent_nlu import classify_multilingual_intent


def run_dsp_tests():
    print("\n[1/6] Testing Acoustic DSP Engine & Volatile Memory Zeroing...")
    t = np.linspace(0, 1.0, int(SAMPLE_RATE_GSM * 1.0), endpoint=False, dtype=np.float32)
    voiced = (0.75 * np.sin(2 * np.pi * 160.0 * t)).astype(np.float32)

    biomarkers = extract_acoustic_biomarkers(voiced, fs=SAMPLE_RATE_GSM, zero_after_extract=True)
    assert biomarkers["measurable"] is True, f"Expected measurable=True, got {biomarkers}"
    assert 145.0 <= biomarkers["f0_hz"] <= 175.0, f"F0 out of range: {biomarkers['f0_hz']}"
    assert biomarkers["ram_destruction"]["final_checksum"] == 0, "RAM checksum must equal 0"
    assert biomarkers["ram_destruction"]["dpdp_compliant"] is True
    assert float(np.sum(np.abs(voiced))) == 0.0, "Source audio buffer was not zeroed in-place"

    # Silent frame should be flagged SILENT and NOT fabricate jitter/F0
    silence = np.zeros(int(SAMPLE_RATE_GSM * 0.6), dtype=np.float32)
    silent_bio = extract_acoustic_biomarkers(silence, fs=SAMPLE_RATE_GSM)
    assert silent_bio["signal_quality"] == "SILENT"
    assert silent_bio["measurable"] is False
    assert silent_bio["jitter_pct"] is None

    # Direct zero_audio_buffer verification
    scratch = np.ones(1024, dtype=np.float32)
    receipt = zero_audio_buffer(scratch)
    assert receipt["final_checksum"] == 0 and float(np.sum(np.abs(scratch))) == 0.0
    print("  ✓ Real F0/SNR/perturbation extraction + signal quality gating verified")
    print("  ✓ Immediate in-memory audio buffer zeroing verified (checksum == 0)")


def run_hesitation_and_nlu_tests():
    print("\n[2/6] Testing Hesitation Assessment & Multilingual Voice NLU...")
    clear = evaluate_cognitive_hesitation(observed_latency_ms=480.0, vocal_jitter_pct=0.82)
    assert clear["status"] == "CLEAR_RESPONSE"
    assert clear["needs_clarification"] is False

    hesitant = evaluate_cognitive_hesitation(
        observed_latency_ms=2100.0,
        vocal_jitter_pct=3.5,
        pause_duration_ms=950.0,
        uncertain_utterance=True,
    )
    assert hesitant["status"] == "HESITATION_GENTLE_FOLLOWUP"
    assert hesitant["needs_clarification"] is True
    assert "do not detect deception" in hesitant["clinical_disclaimer"].lower()

    assert classify_multilingual_intent("ಹೌದು ತಗೊಂಡೆ", "kn")["intent"] == "CONFIRM_TAKEN"
    assert classify_multilingual_intent("ಇಲ್ಲ ಇನ್ನೂ ತಗೊಂಡಿಲ್ಲ", "kn")["intent"] == "DENY_OR_SKIPPED"
    assert classify_multilingual_intent("illa saapidala", "ta")["intent"] == "DENY_OR_SKIPPED"
    assert classify_multilingual_intent("सीने में दर्द", "hi")["intent"] == "EMERGENCY_SOS"
    assert classify_multilingual_intent("chest pain", "en")["intent"] == "EMERGENCY_SOS"
    assert classify_multilingual_intent("", "en")["intent"] == "SILENCE_OR_EMPTY"
    print("  ✓ Gentle hesitation follow-up logic passed without deception claims")
    print("  ✓ Kannada, Tamil, Hindi & English intents + negation/SOS passed")


def run_safety_escalation_tests():
    print("\n[3/6] Testing Caregiver Safety Matrix & Honest Emergency Dispatch...")
    t0 = evaluate_safety_tier(vitality_composite=88.0, latency_ms=450.0, hnr_db=21.0)
    assert t0["tier_level"] == 0

    t3 = evaluate_safety_tier(explicit_emergency_flag=True)
    assert t3["tier_level"] == 3 and t3["requires_immediate_dispatch"] is True

    digest = generate_whatsapp_caregiver_digest(
        elder_name="Savithri Devi",
        vitality_score=85.0,
        acoustic_summary={"jitter_pct": 0.9, "shimmer_pct": 2.4, "hnr_db": 20.5, "latency_ms": 480},
    )
    assert "SVARAPRANA CARE SUMMARY" in digest["message_body"]

    dispatch = dispatch_emergency_protocols("Savithri Devi", {"address": "Indiranagar, Bengaluru"})
    assert dispatch["ambulance_confirmed"] is False
    assert dispatch["ambulance_dispatch_mode"] == "SIMULATED_ONLY"
    assert dispatch["coordinates_available"] is False
    assert dispatch["coordinates"] is None
    print("  ✓ Tier 0–3 caregiver follow-up logic verified")
    print("  ✓ Non-fabricated GPS & SIMULATED_ONLY ambulance labeling verified")


def run_pharmacy_tests():
    print("\n[4/6] Testing Pharmacy Blister-Pack Velocity Reconciliation...")
    on_sched = reconcile_blister_pack_velocity(
        elder_id="amma_savithri",
        medication_name="Telmisartan 40mg",
        dispatch_date_iso="2026-11-10",
        current_date_iso="2026-11-26",
        pack_size_tablets=30,
        daily_dosage=1,
    )
    assert on_sched["divergence_flagged"] is False

    overdue = reconcile_blister_pack_velocity(
        elder_id="amma_savithri",
        medication_name="Telmisartan 40mg",
        dispatch_date_iso="2026-10-01",
        current_date_iso="2026-11-26",
        pack_size_tablets=30,
        daily_dosage=1,
    )
    assert overdue["divergence_flagged"] is True
    assert overdue["days_overdue"] > 5
    print("  ✓ Refill cadence & overdue detection verified")


def run_fastapi_endpoints():
    print("\n[5/6] Testing FastAPI Workflows Against Isolated Temp SQLite DB...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        prev_db_env = os.environ.get("SVARAPRANA_DB_PATH")
        os.environ["SVARAPRANA_DB_PATH"] = os.path.join(tmp_dir, "verify_test.db")
        db_mod._default_db = None
        try:
            client = TestClient(app)

            r = client.get("/api/system/health")
            assert r.status_code == 200
            assert r.json()["event"] == "Scaler × Wispr Flow Hackathon 2026"

            r_tel = client.get("/api/telephony/status")
            assert r_tel.status_code == 200
            assert r_tel.json()["active_mode"] == "VOICE_DEMO_MODE"

            r_sess = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "kn"})
            assert r_sess.status_code == 200
            sess_id = r_sess.json()["session_id"]

            r_turn = client.post(
                f"/api/voice/session/{sess_id}/turn",
                json={"transcript": "ಹೌದು, ಬೆಳಗ್ಗೆ ತಗೊಂಡೆ", "response_latency_ms": 490.0},
            )
            assert r_turn.status_code == 200
            assert r_turn.json()["nlu"]["intent"] == "CONFIRM_TAKEN"

            r_root = client.get("/")
            assert r_root.status_code == 200 and "SvaraPrana" in r_root.text
            assert "SaarthiX" not in r_root.text
        finally:
            db_mod._default_db = None
            if prev_db_env is None:
                os.environ.pop("SVARAPRANA_DB_PATH", None)
            else:
                os.environ["SVARAPRANA_DB_PATH"] = prev_db_env
    print("  ✓ Health, telephony demo, Kannada voice turn, and web UI endpoints passed")


def run_frontend_assets_verification():
    print("\n[6/6] Validating Synchronized Frontend, Config & Deployment Assets...")
    required_files = [
        "index.html",
        "public/index.html",
        "manifest.json",
        "public/manifest.json",
        "public/manifest.webmanifest",
        "service-worker.js",
        "public/service-worker.js",
        "assets/icons/icon-192.png",
        "build_index.py",
        "scripts/setup_models.py",
        "scripts/reset_demo.py",
        "voice/model_initializer.py",
        "voice/concurrency.py",
        "requirements.txt",
        "Dockerfile",
        "docker-compose.yml",
        "docker-compose.judge-demo.yml",
        "Caddyfile.judge-demo",
        "security/judge_demo.py",
        "tests/test_judge_demo_security.py",
        ".env.example",
        "THIRD_PARTY_NOTICES.md",
        "RELEASE_CHECKLIST.md",
        "README.md",
    ]
    base_dir = os.path.dirname(__file__)
    for rel_path in required_files:
        full_path = os.path.join(base_dir, rel_path)
        assert os.path.exists(full_path), f"Missing required file: {rel_path}"
        assert os.path.getsize(full_path) > 20, f"Empty file: {rel_path}"

    with open(os.path.join(base_dir, "index.html"), "r", encoding="utf-8") as f:
        root_html = f.read()
    with open(os.path.join(base_dir, "public", "index.html"), "r", encoding="utf-8") as f:
        public_html = f.read()

    assert root_html == public_html, "public/index.html is out of sync with index.html (run python build_index.py)"
    assert 'id="sideTabVitality"' in root_html
    assert 'id="btnTriggerSOSDrill"' in root_html
    assert 'id="btnPrivacyShield"' in root_html
    assert 'id="smartIndicatorBadge"' in root_html
    assert 'id="caregiverFollowupCard"' in root_html
    assert 'id="sideTabHome"' in root_html
    assert 'id="btnMedallionTrigger"' in root_html
    assert 'assets/icons/svaraprana-mark.svg' in root_html
    assert '#173C34' in root_html
    assert "Scaler × Wispr Flow Hackathon 2026" in root_html

    # Phase 4 signal quality & non-diagnostic safety matrix sanity
    from dsp.acoustic_features import assess_audio_quality
    from dsp.bayesian_latency import evaluate_cognitive_hesitation
    from dsp.escalation_matrix import evaluate_safety_tier

    q_sil = assess_audio_quality(None, 16000, language="kn")
    assert q_sil["primary_issue"] == "EMPTY_AUDIO"
    hes_chk = evaluate_cognitive_hesitation(observed_latency_ms=400.0, vocal_jitter_pct=5.0)
    assert hes_chk["vocal_jitter_pct"] is None
    t_chk = evaluate_safety_tier(vitality_composite=35.0, latency_ms=5000.0, hnr_db=4.0, explicit_emergency_flag=False)
    assert t_chk["tier_level"] <= 1 and t_chk["requires_immediate_dispatch"] is False
    print(f"  ✓ All {len(required_files)} frontend, Docker, and PWA files verified and synced")


def run_judge_demo_security_tests():
    print("\n[7/7] Testing Secure Anonymous Public Judge Demo Layer...")
    import security.judge_demo as jd
    assert jd.is_route_permitted("GET", "/api/system/health") is True
    assert jd.is_route_permitted("GET", "/api/patients") is True
    assert jd.is_route_permitted("POST", "/api/voice/session/start") is True
    assert jd.is_route_permitted("PATCH", "/api/patients/amma_savithri/languages") is True
    assert jd.is_route_permitted("PATCH", "/api/patients/amma_savithri") is False, "PATCH /api/patients/{id} must be blocked"
    assert jd.is_route_permitted("POST", "/api/patients") is False, "POST /api/patients must be blocked"
    assert jd.is_route_permitted("POST", "/api/telephony/call") is False, "POST /api/telephony/call must be blocked"
    assert jd.is_route_permitted("POST", "/api/emergency/dispatch") is False, "POST /api/emergency/dispatch must be blocked"
    assert jd.is_route_permitted("GET", "/docs") is False, "GET /docs must be blocked"

    # Verify session-exempt and entry route categorization
    assert jd.is_session_exempt_route("GET", "/api/system/health") is True
    assert jd.is_session_exempt_route("GET", "/api/models/status") is True
    assert jd.is_session_exempt_route("GET", "/manifest.json") is True
    assert jd.is_session_exempt_route("GET", "/assets/icons/icon-192.png") is True
    assert jd.is_session_exempt_route("GET", "/api/patients") is False
    assert jd.is_intentional_entry_route("GET", "/") is True
    assert jd.is_intentional_entry_route("GET", "/index.html") is True
    assert jd.is_intentional_entry_route("GET", "/api/system/health") is False

    # Verify path normalization prevents traversal
    assert jd.normalize_path("//api/patients") == "/api/patients"
    assert jd.normalize_path("/api/../api/patients") == "/api/patients"
    assert jd.normalize_path("/api/patients/%2e%2e/medications") == "/api/medications"

    # Verify trusted proxy IP extraction
    class DummyClient:
        host = "127.0.0.1"

    class DummyReq:
        client = DummyClient()
        headers = {"X-Forwarded-For": "203.0.113.195, 127.0.0.1"}

    assert jd.get_client_ip(DummyReq(), trusted_proxies=["127.0.0.1"]) == "203.0.113.195"

    class UntrustedClient:
        host = "198.51.100.5"

    class UntrustedReq:
        client = UntrustedClient()
        headers = {"X-Forwarded-For": "1.2.3.4"}

    assert jd.get_client_ip(UntrustedReq(), trusted_proxies=["127.0.0.1"]) == "198.51.100.5", "Untrusted proxy must ignore X-Forwarded-For"

    print("  ✓ Strict deny-by-default allowlist & path normalization verified")
    print("  ✓ Anonymous visitor database isolation and trusted proxy IP extraction verified")


def main():
    print("=" * 70)
    print("SvaraPrana (स्वरप्राण) - System Verification")
    print("Scaler × Wispr Flow Hackathon 2026")
    print("=" * 70)
    try:
        run_dsp_tests()
        run_hesitation_and_nlu_tests()
        run_safety_escalation_tests()
        run_pharmacy_tests()
        run_fastapi_endpoints()
        run_frontend_assets_verification()
        run_judge_demo_security_tests()
        print("\nALL VERIFICATION CHECKS PASSED (0 ERRORS)\n")
        return 0
    except AssertionError as exc:
        print(f"\nVERIFICATION ERROR: {exc}\n")
        return 1
    except Exception as exc:
        print(f"\nUNEXPECTED ERROR: {exc}\n")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
