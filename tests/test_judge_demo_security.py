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
    assert client.patch("/api/patients/amma_savithri", json={"name": "Hacked"}).status_code == 403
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
        res = client.get("/api/patients", headers={"X-Forwarded-For": f"198.51.100.{i}"})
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


# -----------------------------------------------------------------------------
# Test 22: Cookie-free health checks at full capacity return 200 and 0 sessions
# -----------------------------------------------------------------------------
def test_cookie_free_health_requests_at_full_capacity_return_200_and_allocate_zero_sessions(demo_env):
    mgr = demo_sec.get_demo_session_manager()
    # Seed 20 visitor sessions to reach full capacity
    for i in range(20):
        mgr.get_or_create_session(token=None, client_ip=f"10.200.1.{i}")
    assert mgr.get_active_count() == 20

    client = demo_env()
    # Perform 100 cookie-free health checks
    for _ in range(100):
        res = client.get("/api/system/health")
        assert res.status_code == 200
        assert res.json()["status"] == "OPERATIONAL"
        # Must not issue a session cookie
        assert demo_sec.DEMO_COOKIE_NAME not in client.cookies

    # Capacity and active sessions must remain strictly 20
    assert mgr.get_active_count() == 20


# -----------------------------------------------------------------------------
# Test 23: Repeated cookie-free static and status requests allocate 0 sessions
# -----------------------------------------------------------------------------
def test_repeated_cookie_free_static_and_status_requests_allocate_zero_sessions(demo_env):
    mgr = demo_sec.get_demo_session_manager()
    assert mgr.get_active_count() == 0

    client = demo_env()
    exempt_paths = [
        "/api/system/health",
        "/api/models/status",
        "/api/tts/status",
        "/api/telephony/status",
        "/manifest.json",
        "/favicon.png",
        "/service-worker.js",
    ]

    for path in exempt_paths:
        for _ in range(3):
            res = client.get(path)
            assert res.status_code in (200, 304), f"Failed for path {path}: {res.status_code}"
            assert demo_sec.DEMO_COOKIE_NAME not in client.cookies

    # Must allocate zero sessions and zero databases
    assert mgr.get_active_count() == 0
    db_dir = demo_sec.get_demo_db_dir()
    if os.path.exists(db_dir):
        db_files = [f for f in os.listdir(db_dir) if f.startswith("demo_") and f.endswith(".db")]
        assert len(db_files) == 0


# -----------------------------------------------------------------------------
# Test 24: 20 independent visitors work and 21st rejected with HTML or JSON
# -----------------------------------------------------------------------------
def test_20_independent_visitors_work_and_21st_rejected_with_html_or_json(demo_env, monkeypatch):
    monkeypatch.setenv("SVARAPRANA_DEMO_MAX_ACTIVE_VISITORS", "20")
    mgr = demo_sec.get_demo_session_manager()
    assert mgr.get_active_count() == 0

    # 20 distinct clients from different IPs
    for i in range(20):
        client = demo_env()
        ip = f"198.51.100.{i+1}"
        res = client.get("/api/patients", headers={"X-Forwarded-For": ip})
        assert res.status_code == 200
        token = client.cookies.get(demo_sec.DEMO_COOKIE_NAME)
        assert token is not None

    assert mgr.get_active_count() == 20

    # 21st visitor - browser navigation (Accept: text/html)
    client_21_browser = demo_env()
    ip_21 = "198.51.100.21"
    res_browser = client_21_browser.get("/", headers={"X-Forwarded-For": ip_21, "Accept": "text/html,application/xhtml+xml"})
    assert res_browser.status_code == 429
    assert res_browser.headers.get("Retry-After") == "15"
    assert "text/html" in res_browser.headers.get("content-type", "")
    assert "Public Demo is Currently Full" in res_browser.text
    assert "हिंदी" in res_browser.text
    assert "ಕನ್ನಡ" in res_browser.text
    assert "தமிழ்" in res_browser.text
    assert "తెలుగు" in res_browser.text

    # 21st visitor - API request (Accept: application/json)
    client_21_api = demo_env()
    ip_22 = "198.51.100.22"
    res_api = client_21_api.get("/api/patients", headers={"X-Forwarded-For": ip_22, "Accept": "application/json"})
    assert res_api.status_code == 429
    assert res_api.headers.get("Retry-After") == "15"
    data = res_api.json()
    assert data["status"] == "RATE_LIMITED"
    assert data["error_code"] == "DEMO_SESSION_LIMIT_EXCEEDED"


# -----------------------------------------------------------------------------
# Test 25: Same visitor refresh does not allocate another session
# -----------------------------------------------------------------------------
def test_same_visitor_refresh_does_not_allocate_another_session(demo_env):
    client = demo_env()
    res1 = client.get("/", headers={"X-Forwarded-For": "192.168.10.50"})
    assert res1.status_code == 200
    token1 = client.cookies.get(demo_sec.DEMO_COOKIE_NAME)
    assert token1 is not None

    mgr = demo_sec.get_demo_session_manager()
    assert mgr.get_active_count() == 1

    # Refresh 10 times
    for _ in range(10):
        res = client.get("/", headers={"X-Forwarded-For": "192.168.10.50"})
        assert res.status_code == 200
        assert client.cookies.get(demo_sec.DEMO_COOKIE_NAME) == token1

    # Call API with same cookie
    res_api = client.get("/api/patients", headers={"X-Forwarded-For": "192.168.10.50"})
    assert res_api.status_code == 200
    assert mgr.get_active_count() == 1

    # Verify only 1 database file exists
    db_dir = demo_sec.get_demo_db_dir()
    db_files = [f for f in os.listdir(db_dir) if f.startswith("demo_") and f.endswith(".db")]
    assert len(db_files) == 1


# -----------------------------------------------------------------------------
# Test 26: Independent browsers on the same IP receive distinct sessions & isolated records
# -----------------------------------------------------------------------------
def test_two_independent_browsers_on_same_ip_receive_distinct_sessions_and_isolated_records(demo_env):
    shared_public_ip = "203.0.113.88"
    mgr = demo_sec.get_demo_session_manager()

    # Browser 1 visits from shared IP
    browser_1 = demo_env()
    res1 = browser_1.get("/", headers={"X-Forwarded-For": shared_public_ip})
    assert res1.status_code == 200
    token_1 = browser_1.cookies.get(demo_sec.DEMO_COOKIE_NAME)
    assert token_1 is not None

    # Browser 2 visits from the EXACT SAME shared IP (e.g. office Wi-Fi / NAT router)
    browser_2 = demo_env()
    res2 = browser_2.get("/", headers={"X-Forwarded-For": shared_public_ip})
    assert res2.status_code == 200
    token_2 = browser_2.cookies.get(demo_sec.DEMO_COOKIE_NAME)
    assert token_2 is not None

    # MUST receive distinct tokens and distinct sessions!
    assert token_1 != token_2, "Two independent browsers on the same IP must never share a session token"

    sess_1 = mgr.get_session(token_1)
    sess_2 = mgr.get_session(token_2)
    assert sess_1 is not None and sess_2 is not None
    assert sess_1.visitor_id != sess_2.visitor_id
    assert sess_1.db_path != sess_2.db_path, "Independent visitors must have separate isolated SQLite databases"

    # Browser 1 starts session and confirms medication
    pat_res1 = browser_1.get("/api/patients", headers={"X-Forwarded-For": shared_public_ip})
    pid_1 = pat_res1.json()["patients"][0]["id"]
    st_1 = browser_1.post("/api/voice/session/start", json={"patient_id": pid_1, "language": "en"}, headers={"X-Forwarded-For": shared_public_ip})
    s_id_1 = st_1.json()["session_id"]
    turn_1 = browser_1.post(
        f"/api/voice/session/{s_id_1}/turn",
        json={"transcript": "Yes I took my morning medicine", "language": "en"},
        headers={"X-Forwarded-For": shared_public_ip},
    )
    assert turn_1.status_code == 200

    # Verify Browser 1's overview has confirmed medicine
    ov_1 = browser_1.get(f"/api/patients/{pid_1}/overview", headers={"X-Forwarded-For": shared_public_ip})
    b1_confirmed = [m for m in ov_1.json()["medications"] if m.get("adherence_state") == "CONFIRMED_TAKEN"]
    assert len(b1_confirmed) >= 1

    # Browser 2 checks overview on the same IP: must remain completely unmodified (0 confirmed)
    pat_res2 = browser_2.get("/api/patients", headers={"X-Forwarded-For": shared_public_ip})
    pid_2 = pat_res2.json()["patients"][0]["id"]
    ov_2 = browser_2.get(f"/api/patients/{pid_2}/overview", headers={"X-Forwarded-For": shared_public_ip})
    b2_confirmed = [m for m in ov_2.json()["medications"] if m.get("adherence_state") == "CONFIRMED_TAKEN"]
    assert len(b2_confirmed) == 0, "Browser 2 must never observe Browser 1's medication records even on the same IP"


# -----------------------------------------------------------------------------
# Test 27: Expired visitor session releases capacity safely and cleans up files
# -----------------------------------------------------------------------------
def test_expired_visitor_session_releases_capacity_safely(demo_env, monkeypatch):
    monkeypatch.setenv("SVARAPRANA_DEMO_MAX_ACTIVE_VISITORS", "20")
    mgr = demo_sec.get_demo_session_manager()

    # Seed 20 sessions
    sessions = []
    for i in range(20):
        s, _ = mgr.get_or_create_session(token=None, client_ip=f"192.168.20.{i}")
        sessions.append(s)
    assert mgr.get_active_count() == 20

    # Simulate expiration on 5 sessions by backdating timestamps
    for s in sessions[:5]:
        s.last_active_at = time.monotonic() - 3600.0  # Expired
        s.created_at = time.monotonic() - 7200.0

    # 21st visitor now arrives - should trigger cleanup and succeed
    client_new = demo_env()
    res = client_new.get("/api/patients", headers={"X-Forwarded-For": "192.168.20.99"})
    assert res.status_code == 200
    assert client_new.cookies.get(demo_sec.DEMO_COOKIE_NAME) is not None

    # Active count should be 15 + 1 = 16
    assert mgr.get_active_count() == 16

    # Verify that the 5 expired DB files were removed
    db_dir = demo_sec.get_demo_db_dir()
    db_files = [f for f in os.listdir(db_dir) if f.startswith("demo_") and f.endswith(".db")]
    assert len(db_files) == 16


# -----------------------------------------------------------------------------
# Test 28: Favicon ICO and PNG routes accessible without session or 404
# -----------------------------------------------------------------------------
def test_favicon_ico_and_png_routes_accessible_without_session_or_404(demo_env):
    mgr = demo_sec.get_demo_session_manager()
    client = demo_env()

    # /favicon.ico must return 200, not 404
    res_ico = client.get("/favicon.ico")
    assert res_ico.status_code == 200
    assert "image/" in res_ico.headers.get("content-type", "")
    assert demo_sec.DEMO_COOKIE_NAME not in client.cookies

    # /favicon.png must return 200
    res_png = client.get("/favicon.png")
    assert res_png.status_code == 200
    assert "image/png" in res_png.headers.get("content-type", "")
    assert demo_sec.DEMO_COOKIE_NAME not in client.cookies

    # Zero sessions allocated
    assert mgr.get_active_count() == 0


# -----------------------------------------------------------------------------
# Test 29: Overview synchronization isolation between distinct visitors
# -----------------------------------------------------------------------------
def test_overview_polling_isolation_between_visitors_without_leakage(demo_env):
    client_a = demo_env()
    client_b = demo_env()

    # Visitor A and B get sessions
    res_a = client_a.get("/api/patients", headers={"X-Forwarded-For": "192.168.1.1"})
    assert res_a.status_code == 200
    pid_a = res_a.json()["patients"][0]["id"]

    res_b = client_b.get("/api/patients", headers={"X-Forwarded-For": "192.168.1.2"})
    assert res_b.status_code == 200
    pid_b = res_b.json()["patients"][0]["id"]

    # Initial overview for B has all meds pending
    ov_b0 = client_b.get(f"/api/patients/{pid_b}/overview", headers={"X-Forwarded-For": "192.168.1.2"})
    assert ov_b0.status_code == 200
    assert "no-store" in ov_b0.headers.get("cache-control", "")
    b0_meds = ov_b0.json()["medications"]
    b0_confirmed = [m for m in b0_meds if m.get("adherence_state") == "CONFIRMED_TAKEN"]
    assert len(b0_confirmed) == 0

    # Visitor A starts session and confirms medication
    st_a = client_a.post("/api/voice/session/start", json={"patient_id": pid_a, "language": "en"}, headers={"X-Forwarded-For": "192.168.1.1"})
    assert st_a.status_code == 200
    sess_id_a = st_a.json()["session_id"]
    turn_a = client_a.post(
        f"/api/voice/session/{sess_id_a}/turn",
        json={"transcript": "Yes I took my morning medicine", "language": "en"},
        headers={"X-Forwarded-For": "192.168.1.1"},
    )
    assert turn_a.status_code == 200

    # Visitor A's overview reflects confirmed dose
    ov_a = client_a.get(f"/api/patients/{pid_a}/overview", headers={"X-Forwarded-For": "192.168.1.1"})
    assert ov_a.status_code == 200
    a_confirmed = [m for m in ov_a.json()["medications"] if m.get("adherence_state") == "CONFIRMED_TAKEN"]
    assert len(a_confirmed) >= 1

    # Visitor B polls overview: must remain completely unmodified
    ov_b1 = client_b.get(f"/api/patients/{pid_b}/overview", headers={"X-Forwarded-For": "192.168.1.2"})
    assert ov_b1.status_code == 200
    b1_confirmed = [m for m in ov_b1.json()["medications"] if m.get("adherence_state") == "CONFIRMED_TAKEN"]
    assert len(b1_confirmed) == 0, "Visitor B's overview must never leak Visitor A's confirmed medication"


# -----------------------------------------------------------------------------
# Test 30: Public demo language switching across all five languages and isolation
# -----------------------------------------------------------------------------
def test_public_demo_language_switching_across_all_five_languages_and_isolation(demo_env):
    """Verify:
    1. PATCH /api/patients/{id}/languages is permitted in demo mode for kn, ta, te, hi, en.
    2. Invalid language returns HTTP 400.
    3. Language changes are strictly isolated to the visitor's ephemeral database.
    4. Administrative PATCH /api/patients/{id} remains strictly blocked with HTTP 403.
    5. PATCH /api/voice/session/{session_id}/language succeeds and updates voice session.
    """
    client_a = demo_env()
    client_b = demo_env()

    # Visitor A establishes session
    res_a = client_a.get("/api/patients", headers={"X-Forwarded-For": "192.168.1.10"})
    assert res_a.status_code == 200
    pid_a = res_a.json()["patients"][0]["id"]

    # 1. Test all 5 supported Indian languages for elder_language
    for lang in ["kn", "ta", "te", "hi", "en"]:
        patch_res = client_a.patch(
            f"/api/patients/{pid_a}/languages",
            json={"elder_language": lang, "caregiver_language": "en"},
            headers={"X-Forwarded-For": "192.168.1.10"},
        )
        assert patch_res.status_code == 200, f"Failed for language {lang}: {patch_res.text}"
        data = patch_res.json()
        assert data.get("status") == "LANGUAGES_UPDATED"
        assert data["patient"]["language"] == lang

    # 2. Reject unsupported/invalid language with HTTP 400
    bad_res = client_a.patch(
        f"/api/patients/{pid_a}/languages",
        json={"elder_language": "fr"},
        headers={"X-Forwarded-For": "192.168.1.10"},
    )
    assert bad_res.status_code == 400
    assert "Unsupported elder_language" in bad_res.json().get("detail", "")

    # 3. Verify visitor isolation: Visitor A set elder_language='en' (last iteration above).
    # Visitor B gets their own patient record, which must still have the default 'kn'.
    res_b = client_b.get("/api/patients", headers={"X-Forwarded-For": "192.168.1.20"})
    assert res_b.status_code == 200
    pid_b = res_b.json()["patients"][0]["id"]
    pat_b = res_b.json()["patients"][0]
    assert pat_b["language"] == "kn", (
        f"Visitor B's patient language was mutated by Visitor A! Expected 'kn', got '{pat_b['language']}'"
    )

    # 4. Strict deny-by-default: Administrative PATCH /api/patients/{id} MUST be blocked with 403
    admin_patch = client_a.patch(
        f"/api/patients/{pid_a}",
        json={"name": "Hacked Name"},
        headers={"X-Forwarded-For": "192.168.1.10"},
    )
    assert admin_patch.status_code == 403
    assert admin_patch.json().get("error_code") == "DEMO_ROUTE_BLOCKED"

    # 5. Voice session language update succeeds in demo mode
    start_res = client_a.post(
        "/api/voice/session/start",
        json={"patient_id": pid_a, "language": "kn"},
        headers={"X-Forwarded-For": "192.168.1.10"},
    )
    assert start_res.status_code == 200
    sess_id = start_res.json()["session_id"]

    v_lang_res = client_a.patch(
        f"/api/voice/session/{sess_id}/language",
        json={"language": "hi"},
        headers={"X-Forwarded-For": "192.168.1.10"},
    )
    assert v_lang_res.status_code == 200
    v_data = v_lang_res.json()
    assert v_data["language"] == "hi"
    assert "assistant_reply" in v_data


# -----------------------------------------------------------------------------
# Test 31: No-dose-due silence recovery and no future dose confirmation
# -----------------------------------------------------------------------------
def test_no_dose_due_silence_recovery_and_no_future_dose_confirmation(demo_env, monkeypatch):
    """TASK D regression:
    1. At midnight / pre-morning, session starts with due_count == 0 and announces schedule.
    2. First silence repeats the no-meds-due announcement and does NOT prompt for future blood pressure med.
    3. Second silence concludes gracefully with goodbye without caregiver alarm or UNABLE_TO_COMPLETE.
    4. Bare affirmative does not confirm future doses or decrement stock.
    """
    client = demo_env()
    monkeypatch.setenv("SVARAPRANA_TEST_NOW_ISO", "2026-11-28T02:00:00+05:30")

    # Start session at 02:00 AM (no medication due)
    s_res = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "en"}).json()
    assert s_res["due_count"] == 0
    assert "no medicines are due right now" in s_res["assistant_reply"].lower()
    sess_id = s_res["session_id"]

    # 1st Silence turn: must repeat schedule summary, NOT ask if patient took blood pressure medication
    turn1 = client.post(
        f"/api/voice/session/{sess_id}/turn",
        json={"transcript": "", "language": "en", "audio_quality": {"primary_issue": "SILENCE"}},
    ).json()
    assert turn1["session"]["status"] == "ACTIVE"
    reply1 = turn1["assistant_reply"].lower()
    assert "blood pressure" not in reply1
    assert "have you taken your" not in reply1
    assert "no medicines are due right now" in reply1 or "next:" in reply1

    # 2nd Silence turn: concludes check-in gracefully with goodbye
    turn2 = client.post(
        f"/api/voice/session/{sess_id}/turn",
        json={"transcript": "", "language": "en", "audio_quality": {"primary_issue": "SILENCE"}},
    ).json()
    assert turn2["session"]["status"] == "COMPLETED"
    reply2 = turn2["assistant_reply"].lower()
    assert "take care" in reply2 or "thank you" in reply2
    assert turn2["followup_action"] == "NONE"
    assert turn2["escalation"] is None
    assert len(turn2["adherence_logged"]) == 0

    # Verify no stock was decremented and no UNABLE_TO_COMPLETE record was logged
    ov = client.get("/api/patients/amma_savithri/overview").json()
    tel = next(m for m in ov["medications"] if m["name"] == "Telmisartan")
    assert tel["tablets_remaining"] == 8
    unables = [m for m in ov["medications"] if m.get("adherence_state") == "UNABLE_TO_COMPLETE"]
    assert len(unables) == 0


# -----------------------------------------------------------------------------
# Test 32: Unknown session handling and recovery without stale requests
# -----------------------------------------------------------------------------
def test_unknown_session_handling_and_recovery_without_stale_requests(demo_env):
    """TASK B regression:
    1. Request to invalid/unknown session returns HTTP 404 with standard detail.
    2. Repeated calls to invalid session continue returning 404 without crashing.
    3. Fresh session creation succeeds with isolated patient state.
    """
    client = demo_env()
    bogus_id = "unknown_sess_deadbeef1234"

    # Turn submission to unknown session returns 404
    t_res = client.post(f"/api/voice/session/{bogus_id}/turn", json={"transcript": "hello", "language": "en"})
    assert t_res.status_code == 404
    assert "Voice session not found" in t_res.json().get("detail", "")

    # Language patch to unknown session returns 404
    l_res = client.patch(f"/api/voice/session/{bogus_id}/language", json={"language": "ta"})
    assert l_res.status_code == 404
    assert "Unknown session_id" in l_res.json().get("detail", "")

    # Fresh session starts cleanly
    fresh = client.post("/api/voice/session/start", json={"patient_id": "amma_savithri", "language": "ta"}).json()
    assert fresh["session_id"] != bogus_id
    assert fresh["session_id"].startswith("vs_")


# -----------------------------------------------------------------------------
# Test 33: Language switch consistency and Stop Speech audio lifecycle
# -----------------------------------------------------------------------------
def test_language_switch_consistency_and_stop_speech_lifecycle(demo_env):
    """TASK B & C regression:
    1. Language switches across kn, ta, te, hi, en update patient preference authoritatively.
    2. Session language updates stay synchronized with patient preference.
    3. Stop speech (cancellation turn) transitions session cleanly to BARGE_IN_READY without disabling future audio.
    4. Subsequent turn after stop speech processes normally.
    """
    client = demo_env()
    res = client.get("/api/patients")
    pid = res.json()["patients"][0]["id"]

    for lang in ["ta", "te", "hi", "en", "kn"]:
        p_res = client.patch(f"/api/patients/{pid}/languages", json={"elder_language": lang})
        assert p_res.status_code == 200
        assert p_res.json()["patient"]["language"] == lang

    # Start session in Kannada
    s_res = client.post("/api/voice/session/start", json={"patient_id": pid, "language": "kn"}).json()
    sess_id = s_res["session_id"]

    # Stop Speech (cancelled: True)
    cancel_res = client.post(
        f"/api/voice/session/{sess_id}/turn",
        json={"cancelled": True, "request_id": "cancel_test_1", "language": "kn"},
    ).json()
    assert cancel_res["cancelled"] is True
    assert cancel_res["session"]["current_step"] == "BARGE_IN_READY"

    # Audio synthesis after stop speech works cleanly
    tts_res = client.post(
        "/api/tts/synthesize",
        json={"text": "ನಮಸ್ಕಾರ", "language": "kn", "session_id": sess_id, "patient_id": pid},
    )
    assert tts_res.status_code == 200
    assert len(tts_res.json()["audio_base64"]) > 50
