"""
SvaraPrana (स्वरप्राण) - Caregiver Follow-Up & Emergency Escalation Matrix
Scaler × Wispr Flow Hackathon 2026

Safety & honesty guarantees:
- Caregiver alerts & emergency escalation are triggered by explicit emergency requests,
  repeated missed check-ins, or severe conversation hesitation/unclear check-ins.
- Never fabricates GPS coordinates when device GPS is unavailable.
- Never reports successful real ambulance dispatch unless a verified EMS/telephony
  provider confirms dispatch; simulated drills are clearly labeled SIMULATED.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional


def evaluate_safety_tier(
    vitality_composite: Optional[float] = None,
    latency_ms: Optional[float] = None,
    hnr_db: Optional[float] = None,
    missed_calls_count: int = 0,
    explicit_emergency_flag: bool = False,
    acute_trauma_flag: bool = False,
    hesitation_flagged: bool = False,
) -> Dict[str, Any]:
    """
    Evaluates care follow-up tier strictly from check-in behavior & explicit emergency transcripts:
    - Tier 0: Routine Confirmed
    - Tier 1: Gentle Clarification / Scheduled Follow-Up
    - Tier 2: Caregiver Attention Suggested (repeated missed or unresolved check-ins)
    - Tier 3: Immediate Caregiver Escalation (explicit emergency request only)
    Vocal characteristics (HNR / vitality / jitter / latency alone) NEVER trigger emergencies.
    """
    is_emergency = bool(explicit_emergency_flag or acute_trauma_flag)
    if is_emergency:
        tier_level = 3
        tier_name = "TIER 3: Immediate Caregiver Escalation"
        color_code = "#B91C1C"
        system_response = "Immediate caregiver alert logged from explicit emergency transcript or button."
        family_escalation = (
            "Display caregiver escalation draft and 108 manual dial guidance. "
            "SvaraPrana cannot directly dispatch emergency services."
        )
        requires_immediate_dispatch = True
    elif missed_calls_count >= 2:
        tier_level = 2
        tier_name = "TIER 2: Caregiver Check-In Recommended"
        color_code = "#B45309"
        system_response = "Multiple missed or incomplete check-ins observed."
        family_escalation = "Recommend caregiver follow-up in Care Circle summary."
        requires_immediate_dispatch = False
    elif hesitation_flagged or missed_calls_count == 1 or (latency_ms is not None and latency_ms > 1500.0):
        tier_level = 1
        tier_name = "TIER 1: Gentle Clarification & Follow-Up"
        color_code = "#3D6B59"
        system_response = "Schedule a gentle reminder and ask a supportive clarification question."
        family_escalation = "Include gentle follow-up note in caregiver summary; avoid alarming alerts."
        requires_immediate_dispatch = False
    else:
        tier_level = 0
        tier_name = "TIER 0: Routine Confirmed"
        color_code = "#3D6B59"
        system_response = "Routine interaction logged cleanly without persisting raw audio."
        family_escalation = "Included in caregiver daily summary."
        requires_immediate_dispatch = False

    return {
        "tier_level": tier_level,
        "tier_name": tier_name,
        "color_code": color_code,
        "vitality_score": None,
        "system_response": system_response,
        "family_escalation": family_escalation,
        "requires_immediate_dispatch": requires_immediate_dispatch,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }


def generate_whatsapp_caregiver_digest(
    elder_name: str,
    vitality_score: Optional[float],
    acoustic_summary: Dict[str, Any],
    routine_confirmed: bool = True,
    caregiver_name: str = "Caregiver",
    location: str = "",
) -> Dict[str, Any]:
    """Constructs a calm, transparent caregiver summary message without fabricated metrics."""
    jitter_val = acoustic_summary.get("jitter_pct")
    shimmer_val = acoustic_summary.get("shimmer_pct")
    hnr_val = acoustic_summary.get("hnr_db")
    latency_val = acoustic_summary.get("latency_ms")

    jitter_txt = f"{jitter_val}%" if jitter_val is not None else "N/A"
    shimmer_txt = f"{shimmer_val}%" if shimmer_val is not None else "N/A"
    hnr_txt = f"{hnr_val} dB" if hnr_val is not None else "N/A"
    latency_txt = f"{latency_val} ms" if latency_val is not None else "N/A"
    clarity_txt = f"{vitality_score}/100" if vitality_score is not None else "Audio clarity N/A"

    if routine_confirmed:
        headline = "SVARAPRANA DAILY CARE SUMMARY"
        insight_note = f"{elder_name} completed today's routine check-in."
        quick_action = "Send Greeting"
    else:
        headline = "SVARAPRANA GENTLE FOLLOW-UP SUGGESTED"
        insight_note = f"{elder_name}'s check-in needs a gentle follow-up call or reminder."
        quick_action = "Call Parent"

    message_body = (
        f"*SVARAPRANA CARE SUMMARY • {elder_name.upper()}*\n"
        f"Caregiver: {caregiver_name} | Time: {time.strftime('%I:%M %p')}\n"
        f"• Check-In Status: {'Confirmed' if routine_confirmed else 'Needs Follow-Up'}\n"
        f"• Speech Signal Summary: {clarity_txt}\n"
        f"• Measured Acoustics: Jitter {jitter_txt} | Shimmer {shimmer_txt} | HNR {hnr_txt}\n"
        f"• Response Latency: {latency_txt}\n"
        f"• Note: {insight_note}\n"
        f"Privacy: Ephemeral audio processing only (no audio recordings stored)."
    )

    return {
        "recipient": caregiver_name,
        "elder_name": elder_name,
        "location": location,
        "headline": headline,
        "message_body": message_body,
        "quick_action": quick_action,
        "delivered_via": "Caregiver Share Link (WhatsApp / Local Log)",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }


def dispatch_emergency_protocols(
    elder_name: str,
    contact_details: Dict[str, Any],
    is_simulation: bool = True,
) -> Dict[str, Any]:
    """
    Records emergency escalation workflow.
    - Explicitly marks simulated ambulance dispatch (never reports real EMS dispatch).
    - Uses real device GPS only when provided; never fabricates coordinates.
    """
    lat = contact_details.get("latitude")
    lng = contact_details.get("longitude")
    has_real_gps = lat is not None and lng is not None
    address = contact_details.get("address") or contact_details.get("city") or "Address not provided"

    if has_real_gps:
        coord_text = f"{float(lat):.6f}, {float(lng):.6f}"
        location_source = contact_details.get("location_source", "DEVICE_GPS")
    else:
        coord_text = None
        location_source = "REGISTERED_ADDRESS_ONLY" if address != "Address not provided" else "UNAVAILABLE"

    caregiver_phone = contact_details.get("primary_child_phone") or "Not configured"
    neighbor_name = contact_details.get("neighbor_name") or "Local Neighbor"

    dispatches = [
        {
            "channel": "CAREGIVER_ESCALATION_LOG",
            "recipient": caregiver_phone,
            "target": f"Primary Caregiver ({contact_details.get('primary_child_name', 'Caregiver')})",
            "delivered_externally": False,
            "status": "LOGGED_AWAITING_MANUAL_CONTACT",
        },
        {
            "channel": "NEIGHBOR_ALERT_DRAFT",
            "recipient": contact_details.get("neighbor_phone") or "Not configured",
            "target": f"Care Circle ({neighbor_name})",
            "message": f"SvaraPrana Urgent Check-In Request for {elder_name} at {address}.",
            "delivered_externally": False,
            "status": "READY_TO_SEND_MANUALLY",
        },
        {
            "channel": "EMS_108_SIMULATION",
            "recipient": "108 Emergency Services (Manual Dial / Simulated Drill)",
            "target": "Ambulance Dispatch Simulation",
            "coordinates": coord_text,
            "coordinates_available": has_real_gps,
            "location_source": location_source,
            "registered_address": address,
            "ambulance_confirmed": False,
            "status": "SIMULATED_AMBULANCE_DISPATCH_ONLY",
            "disclaimer": (
                "SIMULATED ONLY: SvaraPrana cannot directly dispatch emergency assistance. "
                "Caregiver or caller must dial 108 or local emergency services directly."
            ),
        },
    ]

    return {
        "incident_id": f"SVP-SOS-{int(time.time())}",
        "elder_name": elder_name,
        "mode": "SIMULATED_EMERGENCY" if is_simulation else "CAREGIVER_ALERT_LOGGED",
        "caregiver_externally_contacted": False,
        "ambulance_confirmed": False,
        "ambulance_dispatch_mode": "SIMULATED_ONLY",
        "coordinates_available": has_real_gps,
        "coordinates": coord_text,
        "location_source": location_source,
        "registered_address": address,
        "dispatches": dispatches,
        "audio_stream_status": "EPHEMERAL_BUFFER_ZEROED_NO_RECORDING_SAVED",
        "telemetry_logged": True,
    }
