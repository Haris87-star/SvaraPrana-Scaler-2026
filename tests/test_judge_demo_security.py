"""
Comprehensive QA & Security Test Suite: Phase 9.6 Secure Anonymous Public Judge Demo
Scaler × Wispr Flow Hackathon 2026

Empirically verifies:
1. Normal application behavior unchanged when demo mode is disabled.
2. Anonymous demo visitor can load the main screen and receives server-issued cookies.
3. Two independent browser sessions receive isolated patient state and separate SQLite DBs.
4. Visitor A cannot access visitor B's voice sessions or TTS continuations.
5. Medication confirmation by visitor A does not change visitor B's medication stock.
6. Administrative endpoints are strictly blocked (patient/med creation, editing, deletion, consent, audit, docs).
7. Telephony and emergency endpoints are strictly blocked (outbound calls, webhooks, emergency dispatch, WhatsApp, refills).
8. Oversized requests (>4 MiB) are rejected before parsing with HTTP 413.
9. Excessive standalone TTS text (>500 chars) is safely rejected.
10. Rate limits cannot be bypassed by creating new visitor cookies.
11. Forged forwarded IP headers from untrusted connections cannot bypass rate limits.
12. Expired sessions are rejected and safely cleaned up without deleting in-use databases.
13. Personalized API responses are never cached (Cache-Control: no-store).
14. Cross-origin state-changing requests are rejected with HTTP 403.
15. All five language voice workflows (kn, ta, te, hi, en) remain fully functional.
16. Existing private deployment authentication remains strictly enforced when demo mode is disabled.
17. Fail-closed behavior on incompatible configuration settings.
18. Byte-for-byte frontend file parity is maintained between index.html and public/index.html.
"""

from __future__ import annotations

import os
import time
import uuid

import pytest
from fastapi.testclient import TestClient

import security.judge_demo as demo_sec
import storage.db as db_mod
from server import app


@pytest.fixture()
def demo_env(tmp_path, monkeypatch):
    """Sets up an isolated demo environment with a fresh demo db directory."""
    demo_dir = tmp_path / "demo_visitors"
    demo_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SVARAPRANA_JUDGE_DEMO", "true")
    monkeypatch.setenv("SVARAPRANA_DEMO_DB_DIR", str(demo_dir))
    monkeypatch.setenv("SVARAPRANA_TRUSTED_PROXIES", "127.0.0.1,::1,testclient")
    monkeypatch.setenv("SVARAPRANA_ALLOWED_ORIGINS", "https://svaraprana-demo.duckdns.org,http://localhost:8012,http://127.0.0.1:8012,http://testserver")
    monkeypatch.delenv("SVARAPRANA_PUBLIC_DEPLOY", raising=False)
    monkeypatch.delenv("SVARAPRANA_API_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("SVARAPRANA_SARVAM_ENABLED", raising=False)
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    monkeypatch.delenv("EXOTEL_SID", raising=False)

    # Reset in-memory session manager and rate limiters
    mgr = demo_sec.get_demo_session_manager()
    mgr.clear_all()
    demo_sec._IP_LIMITERS.clear()
    with demo_sec._GLOBAL_INFERENCE_LIMITER.lock:
        demo_sec._GLOBAL_INFERENCE_LIMITER.timestamps.clear()

    yield client_factory
    mgr.clear_all()


def client_factory():
    return TestClient(app, base_url="http://testserver")


# -----------------------------------------------------------------------------
# Test 1: Normal application behavior unchanged when demo mode is disabled
# -----------------------------------------------------------------------------
def test_normal_application_behavior_unchanged_when_demo_disabled(tmp_path, monkeypatch):
    db_file = tmp_path / "normal_svaraprana.db"
    monkeypatch.setenv("SVARAPRANA_DB_PATH", str(db_file))
    monkeypatch.setenv("SVARAPRANA_JUDGE_DEMO", "false")
    monkeypatch.delenv("SVARAPRANA_PUBLIC_DEPLOY", raising=False)
    monkeypatch.delenv("SVARAPRANA_API_AUTH_TOKEN", raising=False)

    if db_mod._default_db is not None:
        db_mod._default_db.close()
    db_mod._default_db = None

    client = TestClient(app, base_url="http://testserver")
    # Health check reflects demo mode is off
    h_res = client.get("/api/system/health")
    assert h_res.status_code == 200
    assert h_res.json()["security_posture"]["judge_demo_mode"] is False

    # In normal mode, patient creation is allowed
    p_res = client.post(
        "/api/patients",
        json={
            "id": "new_patient_test",
            "name": "Normal Test Elder",
            "phone": "+919876543210",
            "language": "kn",
        },
    )
    assert p_res.status_code == 200
    assert p_res.json()["status"] == "SAVED"

    # Patient list shows the newly created patient
    list_res = client.get("/api/patients")
    assert list_res.status_code == 200
    ids = [p["id"] for p in list_res.json()["patients"]]
    assert "new_patient_test" in ids


# -----------------------------------------------------------------------------
# Test 2: Fail-closed on incompatible configuration settings
# -----------------------------------------------------------------------------
def test_demo_mode_fail_closed_on_conflicting_settings(monkeypatch):
    monkeypatch.setenv("SVARAPRANA_JUDGE_DEMO", "true")

    # Incompatible: SVARAPRANA_PUBLIC_DEPLOY=true
    monkeypatch.setenv("SVARAPRANA_PUBLIC_DEPLOY", "true")
    with pytest.raises(RuntimeError, match="FAIL CLOSED.*SVARAPRANA_PUBLIC_DEPLOY"):
        demo_sec.validate_judge_demo_config()
    monkeypatch.delenv("SVARAPRANA_PUBLIC_DEPLOY")

    # Incompatible: SVARAPRANA_API_AUTH_TOKEN configured
    monkeypatch.setenv("SVARAPRANA_API_AUTH_TOKEN", "bearer_token_123")
    with pytest.raises(RuntimeError, match="FAIL CLOSED.*SVARAPRANA_API_AUTH_TOKEN"):
        demo_sec.validate_judge_demo_config()
    monkeypatch.delenv("SVARAPRANA_API_AUTH_TOKEN")

    # Incompatible: Paid Sarvam API enabled
    monkeypatch.setenv("SVARAPRANA_SARVAM_ENABLED", "true")
    with pytest.raises(RuntimeError, match="FAIL CLOSED.*SVARAPRANA_SARVAM_ENABLED"):
        demo_sec.validate_judge_demo_config()
    monkeypatch.delenv("SVARAPRANA_SARVAM_ENABLED")

    # Incompatible: Paid Sarvam API key
    monkeypatch.setenv("SARVAM_API_KEY", "sk-12345")
    with pytest.raises(RuntimeError, match="FAIL CLOSED.*SARVAM_API_KEY"):
        demo_sec.validate_judge_demo_config()
    monkeypatch.delenv("SARVAM_API_KEY")

    # Incompatible: Telephony credentials active in demo
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC1234567890")
    with pytest.raises(RuntimeError, match="FAIL CLOSED.*telephony credentials"):
        demo_sec.validate_judge_demo_config()
    monkeypatch.delenv("TWILIO_ACCOUNT_SID")


# -----------------------------------------------------------------------------
# Test 3: Anonymous demo visitor can load main screen and receives server-issued cookie
# -----------------------------------------------------------------------------
def test_demo_visitor_loads_main_screen_and_receives_cookie(demo_env):
    client = demo_env()
    res = client.get("/")
    assert res.status_code == 200
    assert "SvaraPrana" in res.text

    # Cookie is issued by server
    assert demo_sec.DEMO_COOKIE_NAME in client.cookies
    cookie = client.cookies[demo_sec.DEMO_COOKIE_NAME]
    assert len(cookie) > 20

    # System health endpoint reflects judge demo mode is active
    h_res = client.get("/api/system/health")
    assert h_res.status_code == 200
    data = h_res.json()
    assert data["security_posture"]["judge_demo_mode"] is True
    assert data["security_posture"]["demo_isolation"] == "PER_VISITOR_EPHEMERAL_SQLITE"
    assert "Interactive demonstration using fictional patient data" in data["dpdp_privacy"]["demo_notice"]


# -----------------------------------------------------------------------------
# Test 4: Two independent browser sessions receive isolated patient state
# -----------------------------------------------------------------------------
def test_two_independent_sessions_receive_isolated_patient_state(demo_env):
    client_a = demo_env()
    client_b = demo_env()

    # Visitor A visits and gets session
    res_a = client_a.get("/api/patients")
    assert res_a.status_code == 200
    token_a = client_a.cookies.get(demo_sec.DEMO_COOKIE_NAME)
    assert token_a is not None

    # Visitor B visits and gets session
    res_b = client_b.get("/api/patients")
    assert res_b.status_code == 200
    token_b = client_b.cookies.get(demo_sec.DEMO_COOKIE_NAME)
    assert token_b is not None

    # The tokens must be completely distinct
    assert token_a != token_b

    # The underlying SQLite databases must be completely separate files
    mgr = demo_sec.get_demo_session_manager()
    sess_a = mgr.get_session(token_a)
    sess_b = mgr.get_session(token_b)
    assert sess_a is not None and sess_b is not None
    assert sess_a.visitor_id != sess_b.visitor_id
    assert sess_a.db_path != sess_b.db_path
    assert os.path.exists(sess_a.db_path)
    assert os.path.exists(sess_b.db_path)


# -----------------------------------------------------------------------------
# Test 5: Visitor A cannot access visitor B's voice sessions or TTS continuations
# -----------------------------------------------------------------------------
def test_cross_visitor_voice_session_and_tts_continuation_access_blocked(demo_env):
    client_a = demo_env()
    client_b = demo_env()

    # Visitor A starts a voice session
    start_res = client_a.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "kn"})
    assert start_res.status_code == 200
    sess_id_a = start_res.json()["session_id"]

    # Visitor A can interact with their own session
    turn_a = client_a.post(
        f"/api/voice/session/{sess_id_a}/turn",
        json={"transcript": "ಹೌದು ಮಾತ್ರೆ ತಗೊಂಡೆ", "language": "kn"},
    )
    assert turn_a.status_code == 200

    # Visitor B attempts to access or submit a turn to Visitor A's voice session
    turn_b = client_b.post(
        f"/api/voice/session/{sess_id_a}/turn",
        json={"transcript": "ಇಲ್ಲ ತಗೊಂಡಿಲ್ಲ", "language": "kn"},
    )
    # Must be rejected because sess_id_a does not exist in Visitor B's isolated database
    assert turn_b.status_code == 404
    assert "Voice session not found" in turn_b.json()["detail"]

    # TTS Continuation scoping:
    # Inject a continuation entry owned by Visitor A
    mgr = demo_sec.get_demo_session_manager()
    token_a = client_a.cookies.get(demo_sec.DEMO_COOKIE_NAME)
    sess_a = mgr.get_session(token_a)

    import server as srv
    cont_token = f"ttsc_test_{uuid.uuid4().hex[:8]}"
    ev = demo_sec.threading.Event()
    ev.set()
    with srv._TTS_CONT_LOCK:
        srv._TTS_CONTINUATIONS[cont_token] = {
            "event": ev,
            "expires_at": time.monotonic() + 45.0,
            "payload": {"ok": True, "audio_bytes": 1024, "audio_base64": "fake_audio"},
            "visitor_id": sess_a.visitor_id,
        }

    # Visitor A can access their own continuation
    c_res_a = client_a.get(f"/api/tts/continuation/{cont_token}")
    assert c_res_a.status_code == 200
    # Visitor B tries to access Visitor A's continuation
    # First inject another token for B to try
    cont_token_b_try = f"ttsc_test_{uuid.uuid4().hex[:8]}"
    ev2 = demo_sec.threading.Event()
    ev2.set()
    with srv._TTS_CONT_LOCK:
        srv._TTS_CONTINUATIONS[cont_token_b_try] = {
            "event": ev2,
            "expires_at": time.monotonic() + 45.0,
            "payload": {"ok": True, "audio_bytes": 1024, "audio_base64": "fake_audio"},
            "visitor_id": sess_a.visitor_id,
        }

    c_res_b = client_b.get(f"/api/tts/continuation/{cont_token_b_try}")
    # Visitor B must be rejected with 404
    assert c_res_b.status_code == 404


# -----------------------------------------------------------------------------
# Test 6: Medication confirmation by visitor A does not change visitor B's stock
# -----------------------------------------------------------------------------
def test_medication_confirmation_by_visitor_a_does_not_change_visitor_b_stock(demo_env):
    client_a = demo_env()
    client_b = demo_env()

    # Visitor A checks initial overview (Telmisartan has 8 tablets remaining in default seed)
    ov_a_before = client_a.get("/api/patients/amma_savithri/overview").json()
    tel_a_before = next(m for m in ov_a_before["medications"] if m["name"] == "Telmisartan")
    stock_a_before = tel_a_before["tablets_remaining"]
    assert stock_a_before == 8

    # Visitor B checks initial overview
    ov_b_before = client_b.get("/api/patients/amma_savithri/overview").json()
    tel_b_before = next(m for m in ov_b_before["medications"] if m["name"] == "Telmisartan")
    assert tel_b_before["tablets_remaining"] == 8

    # Visitor A starts a voice session and confirms Telmisartan
    start_a = client_a.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    turn_a = client_a.post(
        f"/api/voice/session/{start_a['session_id']}/turn",
        json={"transcript": "Yes, I took my morning Telmisartan medicine.", "language": "en"},
    ).json()
    assert turn_a["session"]["status"] in ("COMPLETED", "ACTIVE", "FOLLOWUP_REQUIRED")

    # Visitor A's overview now shows Telmisartan decremented to 7
    ov_a_after = client_a.get("/api/patients/amma_savithri/overview").json()
    tel_a_after = next(m for m in ov_a_after["medications"] if m["name"] == "Telmisartan")
    assert tel_a_after["tablets_remaining"] == 7

    # Visitor B's overview must STILL have 8 tablets remaining! Completely isolated!
    ov_b_after = client_b.get("/api/patients/amma_savithri/overview").json()
    tel_b_after = next(m for m in ov_b_after["medications"] if m["name"] == "Telmisartan")
    assert tel_b_after["tablets_remaining"] == 8, "Visitor B stock must remain unaffected by Visitor A's actions"


# -----------------------------------------------------------------------------
# Test 7: Administrative endpoints are blocked
# -----------------------------------------------------------------------------
def test_administrative_endpoints_blocked(demo_env):
    client = demo_env()

    # Blocked: Patient create/edit/delete
    assert client.post("/api/patients", json={"name": "Hacked"}).status_code == 403
    assert client.put("/api/patients/amma_savithri", json={"name": "Hacked"}).status_code == 403
    assert client.delete("/api/patients/amma_savithri").status_code == 403
    assert client.patch("/api/patients/amma_savithri/languages", json={"elder_language": "hi"}).status_code == 403
    assert client.delete("/api/patients/amma_savithri/data").status_code == 403

    # Blocked: Medication create/delete
    assert client.post("/api/medications", json={"name": "NewMed", "dosage": "10mg"}).status_code == 403
    assert client.delete("/api/medications/1").status_code == 403

    # Blocked: Consent modification
    assert client.post("/api/patients/amma_savithri/consent", json={"consent_voice": False, "consent_telemetry": False}).status_code == 403

    # Blocked: Care-circle modification
    assert client.post("/api/care-circle", json={"name": "Attacker", "phone": "+919999999999"}).status_code == 403

    # Blocked: Model reinitialization
    assert client.post("/api/models/retry-init").status_code == 403

    # Blocked: Audit log access
    assert client.get("/api/audit").status_code == 403

    # Blocked: OpenAPI / Swagger / ReDoc
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404

    # Blocked: File downloads
    assert client.get("/download/windows-launcher").status_code == 404
    assert client.get("/download/app-release.apk").status_code == 404
    assert client.get("/SvaraPrana_Hackathon_Proposal.pdf").status_code == 404


# -----------------------------------------------------------------------------
# Test 8: Telephony and emergency endpoints are blocked
# -----------------------------------------------------------------------------
def test_telephony_and_emergency_endpoints_blocked(demo_env):
    client = demo_env()

    # Blocked: Outbound phone calls
    assert client.post("/api/telephony/call", json={"patient_id": "amma_savithri"}).status_code == 403
    assert client.post("/api/parent-enquiry/call", json={"patient_id": "amma_savithri"}).status_code == 403

    # Blocked: Telephony webhooks
    assert client.post("/api/telephony/twilio/voice").status_code == 403
    assert client.post("/api/telephony/twilio/gather").status_code == 403
    assert client.post("/voice-webhook").status_code == 403
    assert client.post("/process-response").status_code == 403

    # Blocked: Emergency dispatch & escalation resolution
    assert client.post("/api/emergency/dispatch", json={"patient_id": "amma_savithri"}).status_code == 403
    assert client.post("/api/escalations/1/resolve").status_code == 403

    # Blocked: WhatsApp digest
    assert client.post("/api/whatsapp/digest", json={"elder_name": "Test"}).status_code == 403

    # Blocked: Refill creation & approvals
    assert client.post("/api/refills/request", json={"patient_id": "amma_savithri", "items": [{"name": "A", "pack_size": 30}]}).status_code == 403
    assert client.post("/api/refills/1/approve", json={"approved_by": "Dr", "approve": True}).status_code == 403


# -----------------------------------------------------------------------------
# Test 9: Oversized requests rejected before parsing (HTTP 413)
# -----------------------------------------------------------------------------
def test_oversized_requests_rejected_before_parsing(demo_env):
    client = demo_env()

    # 1. Content-Length exceeding 4 MiB (e.g. 5 MiB)
    oversized_data = b"X" * (5 * 1024 * 1024)
    res = client.post(
        "/api/dsp/analyze",
        content=oversized_data,
        headers={"Content-Type": "application/json", "Content-Length": str(len(oversized_data))},
    )
    assert res.status_code == 413
    assert res.json()["error_code"] == "PAYLOAD_TOO_LARGE"

    # 2. Permitted size (e.g. 100 KB payload) passes body limiter
    valid_payload = '{"preset_scenario": "normal"}'
    res_valid = client.post(
        "/api/dsp/analyze",
        content=valid_payload,
        headers={"Content-Type": "application/json"},
    )
    assert res_valid.status_code == 200


# -----------------------------------------------------------------------------
# Test 10: Excessive standalone TTS text safely rejected
# -----------------------------------------------------------------------------
def test_excessive_standalone_tts_safely_rejected(demo_env):
    client = demo_env()
    # 501 characters exceeds demo 500-char limit
    long_text = "A" * 501
    res = client.post(
        "/api/tts/synthesize",
        json={"text": long_text, "language": "en"},
    )
    assert res.status_code == 400
    assert "500 characters" in res.json()["detail"]


# -----------------------------------------------------------------------------
# Test 11: Rate limits cannot be bypassed by creating new visitor cookies
# -----------------------------------------------------------------------------
def test_rate_limits_cannot_be_bypassed_by_creating_new_cookies(demo_env):
    # Same client IP creating 11 distinct sessions
    client_ip = "192.168.1.100"
    demo_sec._IP_LIMITERS.clear()

    created_count = 0
    blocked = False
    for i in range(12):
        client = demo_env()
        # Connect from same IP (via trusted proxy forwarding)
        res = client.get("/api/patients", headers={"X-Forwarded-For": client_ip})
        if res.status_code == 429:
            blocked = True
            break
        elif res.status_code == 200:
            created_count += 1

    assert blocked is True, "Creating new cookies must not bypass IP session limit"
    assert created_count <= 10


# -----------------------------------------------------------------------------
# Test 12: Forged forwarded IP headers cannot bypass rate limits
# -----------------------------------------------------------------------------
def test_forged_forwarded_ip_headers_cannot_bypass_rate_limits(demo_env, monkeypatch):
    # When connection comes from an untrusted proxy, X-Forwarded-For is ignored
    monkeypatch.setenv("SVARAPRANA_TRUSTED_PROXIES", "10.0.0.1")  # testclient is NOT in trusted proxies
    demo_sec._IP_LIMITERS.clear()

    client = demo_env()
    # Client sends fake X-Forwarded-For trying to appear as 100 different IPs
    # But because client connection is not from 10.0.0.1, get_client_ip falls back to direct IP ("testclient")
    hit_429 = False
    for i in range(65):
        res = client.get("/api/system/health", headers={"X-Forwarded-For": f"198.51.100.{i}"})
        if res.status_code == 429:
            hit_429 = True
            break

    assert hit_429 is True, "Forged X-Forwarded-For from untrusted host must be ignored and rate-limited by direct host"


# -----------------------------------------------------------------------------
# Test 13: Expired sessions are rejected and safely cleaned up
# -----------------------------------------------------------------------------
def test_expired_sessions_rejected_and_safely_cleaned_up(demo_env):
    client = demo_env()
    res = client.get("/api/patients")
    assert res.status_code == 200
    token = client.cookies.get(demo_sec.DEMO_COOKIE_NAME)
    assert token is not None

    mgr = demo_sec.get_demo_session_manager()
    sess = mgr.get_session(token)
    assert sess is not None
    db_path = sess.db_path
    assert os.path.exists(db_path)

    # Fast forward session timestamps beyond absolute lifetime (3600s)
    sess.created_at = time.monotonic() - 4000.0
    sess.last_active_at = time.monotonic() - 4000.0

    # Next access with the expired cookie should invalidate it, delete files, and issue a new session
    res2 = client.get("/api/patients")
    assert res2.status_code == 200
    new_token = client.cookies.get(demo_sec.DEMO_COOKIE_NAME)
    assert new_token != token, "Expired session token must be replaced"
    assert not os.path.exists(db_path), "Expired session SQLite database file must be removed"


# -----------------------------------------------------------------------------
# Test 14: Personalized API responses are never cached
# -----------------------------------------------------------------------------
def test_personalized_api_responses_not_cached(demo_env):
    client = demo_env()
    res = client.get("/api/patients/amma_savithri/overview")
    assert res.status_code == 200
    assert "no-store" in res.headers.get("Cache-Control", "")
    assert "no-cache" in res.headers.get("Cache-Control", "")
    assert res.headers.get("Pragma") == "no-cache"


# -----------------------------------------------------------------------------
# Test 15: Cross-origin state-changing requests are rejected
# -----------------------------------------------------------------------------
def test_cross_origin_state_changing_requests_rejected(demo_env):
    client = demo_env()

    # State-changing POST from untrusted origin
    res = client.post(
        "/api/voice/session/start",
        json={"patient_id": "amma_savithri", "language": "en"},
        headers={"Origin": "https://evil-unauthorized-site.com"},
    )
    assert res.status_code == 403
    assert res.json()["error_code"] == "CROSS_ORIGIN_STATE_CHANGE_BLOCKED"

    # State-changing POST from allowed origin succeeds
    res_ok = client.post(
        "/api/voice/session/start",
        json={"patient_id": "amma_savithri", "language": "en"},
        headers={"Origin": "https://svaraprana-demo.duckdns.org"},
    )
    assert res_ok.status_code == 200


# -----------------------------------------------------------------------------
# Test 16: All five language voice workflows remain fully functional
# -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "lang,affirmation",
    [
        ("kn", "ಹೌದು, ಮಾತ್ರೆ ತಗೊಂಡೆ"),
        ("ta", "ஆமாம், மாத்திரை சாப்பிட்டேன்"),
        ("te", "అవును, మాత్ర వేసుకున్నాను"),
        ("hi", "हाँ, मैंने दवाई ले ली"),
        ("en", "Yes, I took my morning medicine"),
    ],
)
def test_all_five_language_voice_workflows_functional(demo_env, lang, affirmation):
    client = demo_env()

    # 1. Start voice session in target language
    start = client.post(
        "/api/voice/session/start",
        json={"patient_id": "amma_savithri", "language": lang},
    ).json()
    assert bool(start["session_id"])
    assert start["language"] == lang
    assert len(start["assistant_reply"]) > 0

    # 2. Process turn with honest multilingual affirmation
    turn = client.post(
        f"/api/voice/session/{start['session_id']}/turn",
        json={"transcript": affirmation, "language": lang},
    ).json()
    assert turn["session"]["status"] in ("COMPLETED", "ACTIVE", "FOLLOWUP_REQUIRED")
    assert turn["nlu"]["intent"] == "CONFIRM_TAKEN"
    assert len(turn["assistant_reply"]) > 0

    # 3. Language switching within session
    switch_target = "en" if lang != "en" else "kn"
    switch_res = client.patch(
        f"/api/voice/session/{start['session_id']}/language",
        json={"language": switch_target},
    )
    assert switch_res.status_code == 200
    assert switch_res.json()["language"] == switch_target


# -----------------------------------------------------------------------------
# Test 17: Existing private authentication remains enforced when demo mode is disabled
# -----------------------------------------------------------------------------
def test_existing_private_authentication_enforced_when_demo_disabled(tmp_path, monkeypatch):
    db_file = tmp_path / "private_svaraprana.db"
    monkeypatch.setenv("SVARAPRANA_DB_PATH", str(db_file))
    monkeypatch.setenv("SVARAPRANA_JUDGE_DEMO", "false")
    monkeypatch.setenv("SVARAPRANA_PUBLIC_DEPLOY", "true")
    monkeypatch.setenv("SVARAPRANA_API_AUTH_TOKEN", "private-secret-token-12345")

    if db_mod._default_db is not None:
        db_mod._default_db.close()
    db_mod._default_db = None

    client = TestClient(app, base_url="http://testserver")

    # Unauthenticated access to patient endpoints is blocked with 401
    unauth = client.get("/api/patients")
    assert unauth.status_code == 401
    assert "Valid Bearer token required" in unauth.json()["detail"]

    # Invalid token is rejected with 401
    bad_token = client.get("/api/patients", headers={"Authorization": "Bearer wrong-token"})
    assert bad_token.status_code == 401

    # Valid Bearer token succeeds
    auth = client.get("/api/patients", headers={"Authorization": "Bearer private-secret-token-12345"})
    assert auth.status_code == 200


# -----------------------------------------------------------------------------
# Test 18: Frontend file parity is maintained
# -----------------------------------------------------------------------------
def test_frontend_file_parity_maintained():
    root_index = os.path.abspath("index.html")
    public_index = os.path.abspath(os.path.join("public", "index.html"))

    assert os.path.exists(root_index), "Root index.html must exist"
    assert os.path.exists(public_index), "public/index.html must exist"

    with open(root_index, "rb") as f1, open(public_index, "rb") as f2:
        content_1 = f1.read()
        content_2 = f2.read()

    assert content_1 == content_2, "index.html and public/index.html must maintain byte-for-byte parity"
    assert b"judgeDemoBanner" in content_1, "Interactive Demo Notice Banner must be present in frontend"
    assert b"Interactive demonstration using fictional patient data" in content_1


# -----------------------------------------------------------------------------
# Test 19: Protocol spoofing rejection & trusted proxy HTTPS detection
# -----------------------------------------------------------------------------
def test_untrusted_forwarded_proto_spoofing_rejected(demo_env, monkeypatch):
    # Untrusted connection: X-Forwarded-Proto is ignored, cookie is NOT Secure
    monkeypatch.setenv("SVARAPRANA_TRUSTED_PROXIES", "10.0.0.1")  # testclient is NOT trusted
    client = demo_env()
    res = client.get("/", headers={"X-Forwarded-Proto": "https"})
    cookie_header = res.headers.get("set-cookie", "")
    assert "Secure" not in cookie_header, "Untrusted connection must not be granted Secure cookie via spoofed header"

    # Trusted connection: X-Forwarded-Proto: https is accepted, cookie IS Secure
    monkeypatch.setenv("SVARAPRANA_TRUSTED_PROXIES", "127.0.0.1,::1,testclient")
    client_trusted = demo_env()
    res_trusted = client_trusted.get("/", headers={"X-Forwarded-Proto": "https"})
    cookie_header_trusted = res_trusted.headers.get("set-cookie", "")
    assert "Secure" in cookie_header_trusted, "Trusted proxy connection with X-Forwarded-Proto: https must issue Secure cookie"


# -----------------------------------------------------------------------------
# Test 20: CPU and ONNX runtime thread environment configuration
# -----------------------------------------------------------------------------
def test_thread_environment_configuration(monkeypatch):
    from voice.local_stt import _effective_stt_threads
    from voice.offline_tts import _effective_ort_threads

    monkeypatch.setenv("SVARAPRANA_STT_THREADS", "2")
    assert _effective_stt_threads() == 2

    monkeypatch.setenv("SVARAPRANA_ORT_THREADS", "2")
    assert _effective_ort_threads() == 2


# -----------------------------------------------------------------------------
# Test 21: Model cache seeding without network downloads
# -----------------------------------------------------------------------------
def test_model_cache_seeding_without_network_download(tmp_path, monkeypatch):
    from voice.model_registry import ModelArtifactSpec, download_and_verify_spec

    seed_dir = tmp_path / "seed_cache"
    dest_dir = tmp_path / "dest_cache"

    # Create dummy artifact in seed directory
    dummy_spec = ModelArtifactSpec(
        model_id="test-model",
        repo_id="test/repo",
        license_name="MIT",
        license_url="https://example.com",
        attribution="Test",
        rel_dir="test/rel",
        required_files={"weights.bin": 10},
        languages=("en",),
        pinned_files={"weights.bin": (12, "d2a84f4b8b650937ec8f73cd8be2c74add5a911ba64df27458ed8229da804a26")},
    )

    seed_file = seed_dir / "test" / "rel" / "weights.bin"
    seed_file.parent.mkdir(parents=True, exist_ok=True)
    seed_file.write_bytes(b"Hello World\n")

    monkeypatch.setenv("SVARAPRANA_MODEL_CACHE_SEED_DIR", str(seed_dir))

    # Download into dest_dir should copy from seed_dir without calling huggingface_hub
    result = download_and_verify_spec(dummy_spec, dest_dir)
    assert result["cached"] is True
    assert (dest_dir / "test" / "rel" / "weights.bin").is_file()
    assert (dest_dir / "test" / "rel" / "weights.bin").read_bytes() == b"Hello World\n"
