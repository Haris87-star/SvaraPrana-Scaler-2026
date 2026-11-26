"""
SvaraPrana (स्वरप्राण) - Modular Telephony Gateway Architecture
Scaler × Wispr Flow Hackathon 2026

Design principles:
- Explicitly separates real PSTN telephony (Twilio / Exotel when credentials exist)
  from interactive microphone-based Voice Demo Mode when credentials are absent.
- Never fabricates call connections, carrier bridges, or DTMF confirmations.
- Documents Android ACTION_CALL/ACTION_DIAL platform restrictions honestly:
  Android third-party apps cannot access bidirectional uplink/downlink cellular
  audio; automated voice calls require a cloud telephony provider calling the phone.
"""

from __future__ import annotations

import hmac
import hashlib
import base64
import os
from html import escape
from typing import Any, Dict, Optional

import httpx

from storage.db import sanitize_phone
from voice.intent_nlu import SUPPORTED_LANGUAGES


class TelephonyGateway:
    """Modular adapter supporting Twilio Voice, Exotel Voice, and live mic demo fallback."""

    def __init__(self) -> None:
        self.twilio_sid = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
        self.twilio_token = os.environ.get("TWILIO_AUTH_TOKEN", "").strip()
        self.twilio_from = os.environ.get("TWILIO_FROM_NUMBER", "").strip()

        self.exotel_sid = os.environ.get("EXOTEL_SID", "").strip()
        self.exotel_key = os.environ.get("EXOTEL_API_KEY", "").strip()
        self.exotel_token = os.environ.get("EXOTEL_API_TOKEN", "").strip()
        self.exotel_from = os.environ.get("EXOTEL_FROM_NUMBER", "").strip()

        self.public_base_url = os.environ.get("PUBLIC_BASE_URL", "").strip().rstrip("/")

    def get_capabilities(self) -> Dict[str, Any]:
        twilio_missing = [
            name
            for name, val in (
                ("TWILIO_ACCOUNT_SID", self.twilio_sid),
                ("TWILIO_AUTH_TOKEN", self.twilio_token),
                ("TWILIO_FROM_NUMBER", self.twilio_from),
                ("PUBLIC_BASE_URL", self.public_base_url),
            )
            if not val
        ]
        exotel_missing = [
            name
            for name, val in (
                ("EXOTEL_SID", self.exotel_sid),
                ("EXOTEL_API_KEY", self.exotel_key),
                ("EXOTEL_API_TOKEN", self.exotel_token),
                ("EXOTEL_FROM_NUMBER", self.exotel_from),
                ("PUBLIC_BASE_URL", self.public_base_url),
            )
            if not val
        ]
        twilio_ready = len(twilio_missing) == 0
        exotel_ready = len(exotel_missing) == 0

        if twilio_ready:
            active_mode = "LIVE_TELEPHONY_TWILIO"
        elif exotel_ready:
            active_mode = "LIVE_TELEPHONY_EXOTEL"
        else:
            active_mode = "VOICE_DEMO_MODE"

        return {
            "active_mode": active_mode,
            "live_telephony_available": twilio_ready or exotel_ready,
            "providers": {
                "twilio": {"configured": twilio_ready, "missing_env": twilio_missing},
                "exotel": {"configured": exotel_ready, "missing_env": exotel_missing},
            },
            "demo_mode": {
                "enabled": True,
                "transport": "device_microphone_and_speech_api",
                "description": "Processes genuine user microphone speech and produces live spoken TTS responses without prerecorded scripted turn outcomes.",
            },
            "android_platform_note": (
                "Android Intent.ACTION_CALL/ACTION_DIAL opens the carrier phone dialer for manual human calls; "
                "Android restricts third-party apps from capturing or injecting bidirectional cellular call audio. "
                "Automated AI telephony calls require Twilio or Exotel credentials."
            ),
        }

    def initiate_outbound_call(
        self,
        to_phone: str,
        session_id: str,
        language: str = "kn",
        preferred_provider: str = "auto",
    ) -> Dict[str, Any]:
        clean_to = sanitize_phone(to_phone)
        if not clean_to:
            raise ValueError("Invalid destination phone number")

        caps = self.get_capabilities()
        use_twilio = (preferred_provider in ("auto", "twilio")) and caps["providers"]["twilio"]["configured"]
        use_exotel = (preferred_provider in ("auto", "exotel")) and caps["providers"]["exotel"]["configured"]

        if use_twilio:
            voice_url = f"{self.public_base_url}/api/telephony/twilio/voice?session_id={session_id}&language={language}"
            endpoint = f"https://api.twilio.com/2010-04-01/Accounts/{self.twilio_sid}/Calls.json"
            try:
                with httpx.Client(timeout=15.0) as client:
                    resp = client.post(
                        endpoint,
                        auth=(self.twilio_sid, self.twilio_token),
                        data={"To": clean_to, "From": self.twilio_from, "Url": voice_url, "Method": "POST"},
                    )
                if 200 <= resp.status_code < 300:
                    payload = resp.json()
                    return {
                        "call_mode": "LIVE_TELEPHONY_TWILIO",
                        "is_live_cellular_call": True,
                        "provider": "twilio",
                        "provider_call_sid": payload.get("sid"),
                        "to_phone": clean_to,
                        "status": payload.get("status", "queued"),
                        "session_id": session_id,
                    }
                return {
                    "call_mode": "VOICE_DEMO_MODE",
                    "is_live_cellular_call": False,
                    "provider": "twilio_error_fallback",
                    "error": f"Twilio returned HTTP {resp.status_code}",
                    "to_phone": clean_to,
                    "status": "FALLBACK_TO_VOICE_DEMO",
                    "session_id": session_id,
                }
            except Exception as exc:
                return {
                    "call_mode": "VOICE_DEMO_MODE",
                    "is_live_cellular_call": False,
                    "provider": "twilio_error_fallback",
                    "error": str(exc),
                    "to_phone": clean_to,
                    "status": "FALLBACK_TO_VOICE_DEMO",
                    "session_id": session_id,
                }

        if use_exotel:
            voice_url = f"{self.public_base_url}/api/telephony/exotel/voice?session_id={session_id}&language={language}"
            endpoint = f"https://api.exotel.com/v1/Accounts/{self.exotel_sid}/Calls/connect.json"
            try:
                with httpx.Client(timeout=15.0) as client:
                    resp = client.post(
                        endpoint,
                        auth=(self.exotel_key, self.exotel_token),
                        data={"From": self.exotel_from, "To": clean_to, "CallerId": self.exotel_from, "Url": voice_url},
                    )
                if 200 <= resp.status_code < 300:
                    payload = resp.json()
                    return {
                        "call_mode": "LIVE_TELEPHONY_EXOTEL",
                        "is_live_cellular_call": True,
                        "provider": "exotel",
                        "provider_call_sid": (payload.get("Call") or {}).get("Sid"),
                        "to_phone": clean_to,
                        "status": "initiated",
                        "session_id": session_id,
                    }
                return {
                    "call_mode": "VOICE_DEMO_MODE",
                    "is_live_cellular_call": False,
                    "provider": "exotel_error_fallback",
                    "error": f"Exotel returned HTTP {resp.status_code}",
                    "to_phone": clean_to,
                    "status": "FALLBACK_TO_VOICE_DEMO",
                    "session_id": session_id,
                }
            except Exception as exc:
                return {
                    "call_mode": "VOICE_DEMO_MODE",
                    "is_live_cellular_call": False,
                    "provider": "exotel_error_fallback",
                    "error": str(exc),
                    "to_phone": clean_to,
                    "status": "FALLBACK_TO_VOICE_DEMO",
                    "session_id": session_id,
                }

        return {
            "call_mode": "VOICE_DEMO_MODE",
            "is_live_cellular_call": False,
            "provider": "local_voice_demo",
            "to_phone": clean_to,
            "status": "DEMO_SESSION_READY",
            "session_id": session_id,
            "message": (
                "Telephony provider credentials (Twilio/Exotel) are not configured. "
                "Running live microphone Voice Demo Mode instead of placing a simulated carrier call."
            ),
        }

    def build_twiml_gather(
        self,
        prompt_text: str,
        language: str,
        action_url: str,
        hangup_after: bool = False,
    ) -> str:
        lang_cfg = SUPPORTED_LANGUAGES.get(language, SUPPORTED_LANGUAGES["en"])
        bcp47 = lang_cfg["twilio_lang"]
        safe_prompt = escape(prompt_text)
        safe_action = escape(action_url)
        if hangup_after:
            return (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                "<Response>\n"
                f'  <Say language="{bcp47}">{safe_prompt}</Say>\n'
                "  <Hangup/>\n"
                "</Response>"
            )
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<Response>\n"
            f'  <Gather input="speech dtmf" numDigits="1" speechTimeout="auto" timeout="7" language="{bcp47}" action="{safe_action}" method="POST">\n'
            f'    <Say language="{bcp47}">{safe_prompt}</Say>\n'
            "  </Gather>\n"
            f'  <Redirect method="POST">{safe_action}</Redirect>\n'
            "</Response>"
        )

    def validate_twilio_signature(self, url: str, params: Dict[str, Any], signature: Optional[str]) -> bool:
        """Validates X-Twilio-Signature when TWILIO_AUTH_TOKEN is configured."""
        if not self.twilio_token or not signature:
            return False
        s = url + "".join(f"{k}{params[k]}" for k in sorted(params.keys()))
        digest = hmac.new(self.twilio_token.encode("utf-8"), s.encode("utf-8"), hashlib.sha1).digest()
        expected = base64.b64encode(digest).decode("utf-8")
        return hmac.compare_digest(expected, signature)


def get_telephony_gateway() -> TelephonyGateway:
    return TelephonyGateway()
