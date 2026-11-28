"""
SvaraPrana (स्वरप्राण) - Authoritative Time-Aware Medication Scheduling Policy
Provides a single source of truth shared across conversation engine, overview API,
caregiver follow-up intelligence, web portal, and Android companion.

Guarantees:
1. Evaluates all medication schedules strictly in the patient's configured timezone
   (default: Asia/Kolkata) rather than UTC or host server local assumptions.
2. Evaluates daily occurrences strictly from configured scheduled_time + routine slot,
   never blindly iterating by database id or advancing from a completed routine into
   future routines.
3. Distinguishes upcoming, due, completed, uncertain, not_taken, and overdue states.
4. Supports deterministic test clock injection (programmatic callable/override or
   SVARAPRANA_ALLOW_TEST_CLOCK=true + SVARAPRANA_TEST_NOW_ISO) without modifying the
   host system clock or exposing an unrestricted production time-override endpoint.
"""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import local as _thread_local
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_PATIENT_TIMEZONE = "Asia/Kolkata"
DEFAULT_EARLY_CHECKIN_MINUTES = 30
DEFAULT_POST_GRACE_MINUTES = 60

# Documented configurable routine check-in windows (minutes since local 00:00).
# These windows govern ONLY automated voice check-in questioning — they never alter
# prescribed medication times or suggest dosage adjustments.
ROUTINE_SLOT_WINDOWS: Dict[str, Tuple[int, int]] = {
    "Morning": (5 * 60, 11 * 60 + 59),        # 05:00 - 11:59
    "Afternoon": (12 * 60, 16 * 60 + 29),     # 12:00 - 16:29
    "Evening": (16 * 60 + 30, 20 * 60 + 59),  # 16:30 - 20:59
    "Night": (21 * 60, 23 * 60 + 59),         # 21:00 - 23:59
}

SLOT_DEFAULT_TIME: Dict[str, str] = {
    "Morning": "08:00",
    "Afternoon": "13:30",
    "Evening": "20:00",
    "Night": "22:00",
}

SLOT_ORDER: Dict[str, int] = {
    "Morning": 1,
    "Afternoon": 2,
    "Evening": 3,
    "Night": 4,
}

SCHEDULE_STATUS_LABELS: Dict[str, str] = {
    "due": "Due now",
    "upcoming": "Upcoming",
    "completed": "Completed",
    "uncertain": "Uncertain",
    "not_taken": "Not taken",
    "overdue": "Overdue",
}

_THREAD_CLOCK_STATE = _thread_local()


def validate_timezone_name(tz_name: Optional[str]) -> str:
    candidate = (tz_name or "").strip() or DEFAULT_PATIENT_TIMEZONE
    try:
        ZoneInfo(candidate)
        return candidate
    except (ZoneInfoNotFoundError, Exception):
        return DEFAULT_PATIENT_TIMEZONE


def get_zoneinfo(tz_name: Optional[str]) -> ZoneInfo:
    return ZoneInfo(validate_timezone_name(tz_name))


def normalize_slot_name(slot: Optional[str], scheduled_time: Optional[str] = None) -> str:
    key = (slot or "").strip().lower()
    if key in ("morning", "am"):
        return "Morning"
    if key in ("afternoon", "noon"):
        return "Afternoon"
    if key in ("evening",):
        return "Evening"
    if key in ("night", "bedtime"):
        return "Night"
    if scheduled_time:
        hh, mm = parse_scheduled_hhmm(scheduled_time, fallback_slot="Morning")
        mins = hh * 60 + mm
        if mins < 12 * 60:
            return "Morning"
        if mins < 16 * 60 + 30:
            return "Afternoon"
        if mins < 21 * 60:
            return "Evening"
        return "Night"
    return "Morning"


def parse_scheduled_hhmm(raw_time: Optional[str], fallback_slot: str = "Morning") -> Tuple[int, int]:
    """Parses '08:00', '08:00 AM', '1:30 pm', '20:30' cleanly into 24-hour (hh, mm)."""
    text = (raw_time or "").strip().upper()
    m = re.search(r"(\d{1,2})\s*:\s*(\d{2})(?:\s*(AM|PM))?", text)
    if m:
        hh = int(m.group(1))
        mm = int(m.group(2))
        ampm = m.group(3)
        if ampm == "PM" and hh < 12:
            hh += 12
        elif ampm == "AM" and hh == 12:
            hh = 0
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return hh, mm
    fallback = SLOT_DEFAULT_TIME.get(fallback_slot, "08:00")
    fh, fm = fallback.split(":")
    return int(fh), int(fm)


def format_hhmm(hh: int, mm: int) -> str:
    return f"{hh:02d}:{mm:02d}"


def build_occurrence_key(local_date: str, medication_id: int, slot: str, scheduled_time: str) -> str:
    norm_slot = normalize_slot_name(slot, scheduled_time)
    hh, mm = parse_scheduled_hhmm(scheduled_time, norm_slot)
    return f"{local_date}:{int(medication_id)}:{norm_slot}:{hh:02d}:{mm:02d}"


def _early_checkin_minutes() -> int:
    try:
        val = int(os.environ.get("SVARAPRANA_CHECKIN_EARLY_MINUTES", str(DEFAULT_EARLY_CHECKIN_MINUTES)))
        return max(0, min(120, val))
    except ValueError:
        return DEFAULT_EARLY_CHECKIN_MINUTES


def _post_grace_minutes() -> int:
    try:
        val = int(os.environ.get("SVARAPRANA_CHECKIN_POST_GRACE_MINUTES", str(DEFAULT_POST_GRACE_MINUTES)))
        return max(15, min(180, val))
    except ValueError:
        return DEFAULT_POST_GRACE_MINUTES


def resolve_now_utc(
    clock: Optional[Callable[[], datetime]] = None,
    now_override: Optional[datetime | str] = None,
) -> datetime:
    """
    Resolves current UTC datetime safely.
    Test clock injection requires either an explicit callable/argument (in unit tests)
    or SVARAPRANA_ALLOW_TEST_CLOCK=true alongside SVARAPRANA_TEST_NOW_ISO.
    """
    dt: Optional[datetime] = None

    if now_override is not None:
        if isinstance(now_override, datetime):
            dt = now_override
        else:
            dt = datetime.fromisoformat(str(now_override).replace("Z", "+00:00"))
    elif clock is not None:
        dt = clock()
    else:
        ctx_clock = getattr(_THREAD_CLOCK_STATE, "now_override", None)
        if ctx_clock is not None:
            dt = ctx_clock() if callable(ctx_clock) else ctx_clock
        elif os.environ.get("SVARAPRANA_ALLOW_TEST_CLOCK", "").strip().lower() in ("1", "true", "yes"):
            raw_iso = os.environ.get("SVARAPRANA_TEST_NOW_ISO", "").strip()
            if raw_iso:
                dt = datetime.fromisoformat(raw_iso.replace("Z", "+00:00"))

    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=get_zoneinfo(DEFAULT_PATIENT_TIMEZONE)).astimezone(timezone.utc)
    return dt.astimezone(timezone.utc)


def resolve_patient_local_now(
    patient_tz: Optional[str] = None,
    clock: Optional[Callable[[], datetime]] = None,
    now_override: Optional[datetime | str] = None,
) -> datetime:
    tz = get_zoneinfo(patient_tz)
    return resolve_now_utc(clock=clock, now_override=now_override).astimezone(tz)


@contextmanager
def deterministic_test_clock(now_dt: datetime | str | Callable[[], datetime]) -> Iterator[None]:
    """Thread-local deterministic clock helper strictly for automated tests."""
    prev = getattr(_THREAD_CLOCK_STATE, "now_override", None)
    if isinstance(now_dt, str):
        parsed = datetime.fromisoformat(now_dt.replace("Z", "+00:00"))
        _THREAD_CLOCK_STATE.now_override = parsed
    else:
        _THREAD_CLOCK_STATE.now_override = now_dt
    try:
        yield
    finally:
        _THREAD_CLOCK_STATE.now_override = prev


def compute_checkin_window_minutes(slot: str, sched_mins: int) -> Tuple[int, int]:
    """Compute bounded [sched - early, sched + post_grace] check-in window."""
    normalize_slot_name(slot)
    early = _early_checkin_minutes()
    post_grace = _post_grace_minutes()
    win_start = max(0, sched_mins - early)
    win_end = min(23 * 60 + 59, sched_mins + post_grace)
    if win_end < win_start:
        win_end = win_start
    return win_start, win_end


def evaluate_daily_schedule(
    patient: Dict[str, Any],
    medications: List[Dict[str, Any]],
    logs_for_date: List[Dict[str, Any]],
    *,
    pending_confirmation_med_id: Optional[int] = None,
    pending_confirmation_reason: str = "",
    unable_med_id: Optional[int] = None,
    latest_session_failed_reason: str = "",
    clock: Optional[Callable[[], datetime]] = None,
    now_override: Optional[datetime | str] = None,
) -> Dict[str, Any]:
    """
    Evaluates all active medications for the patient's current local calendar date,
    producing time-aware occurrence statuses, due routine, overdue items, upcoming items,
    and next scheduled medication without modifying stock or prescribed timings.
    """
    tz_name = validate_timezone_name(patient.get("timezone"))
    local_now = resolve_patient_local_now(tz_name, clock=clock, now_override=now_override)
    local_date = local_now.strftime("%Y-%m-%d")
    local_time = local_now.strftime("%H:%M")
    now_mins = local_now.hour * 60 + local_now.minute

    logs_by_occ: Dict[str, Dict[str, Any]] = {}
    logs_by_med: Dict[int, Dict[str, Any]] = {}
    for lg in logs_for_date:
        if lg.get("log_date") != local_date:
            continue
        occ_k = (lg.get("occurrence_key") or "").strip()
        if occ_k and occ_k not in logs_by_occ:
            logs_by_occ[occ_k] = lg
        mid = lg.get("medication_id")
        if mid is not None and int(mid) not in logs_by_med:
            logs_by_med[int(mid)] = lg

    early_mins = _early_checkin_minutes()
    post_grace = _post_grace_minutes()

    occurrences: List[Dict[str, Any]] = []
    for med in medications:
        mid = int(med["id"])
        raw_slot = med.get("slot") or "Morning"
        sched_raw = med.get("scheduled_time") or SLOT_DEFAULT_TIME.get(raw_slot, "08:00")
        slot = normalize_slot_name(raw_slot, sched_raw)
        hh, mm = parse_scheduled_hhmm(sched_raw, slot)
        sched_hhmm = format_hhmm(hh, mm)
        sched_mins = hh * 60 + mm
        win_start, win_end = compute_checkin_window_minutes(slot, sched_mins)
        occ_key = build_occurrence_key(local_date, mid, slot, sched_hhmm)

        tlog = logs_by_occ.get(occ_key) or logs_by_med.get(mid)
        log_status = (tlog or {}).get("status")
        has_pending_conf = pending_confirmation_med_id is not None and int(pending_confirmation_med_id) == mid

        past_window = now_mins > win_end
        in_window = win_start <= now_mins <= win_end

        if log_status == "TAKEN_CONFIRMED":
            sched_status = "completed"
        elif log_status == "UNCERTAIN_NEEDS_FOLLOWUP":
            sched_status = "uncertain"
        elif log_status == "SKIPPED_OR_PENDING":
            sched_status = "not_taken"
        elif now_mins < win_start:
            sched_status = "upcoming"
        elif in_window:
            sched_status = "due"
        else:
            sched_status = "overdue"

        reason = ""
        if tlog:
            if tlog.get("notes"):
                reason = str(tlog["notes"])
            elif tlog.get("acoustic_metrics_json"):
                try:
                    import json as _json
                    am = _json.loads(tlog["acoustic_metrics_json"] or "{}")
                    if isinstance(am, dict) and am.get("followup_reason"):
                        reason = str(am["followup_reason"])
                except Exception:
                    pass
        if not reason and has_pending_conf and pending_confirmation_reason:
            reason = pending_confirmation_reason
        elif not reason and unable_med_id == mid and latest_session_failed_reason:
            reason = latest_session_failed_reason

        med_name_full = f"{med.get('name', '')} {med.get('dosage', '')}".strip()
        occ = {
            "occurrence_key": occ_key,
            "medication_id": mid,
            "name": med.get("name", ""),
            "dosage": med.get("dosage", ""),
            "medication_name": med_name_full,
            "slot": slot,
            "slot_order": SLOT_ORDER.get(slot, 9),
            "scheduled_time": sched_hhmm,
            "scheduled_minutes": sched_mins,
            "scheduled_at_iso": local_now.replace(hour=hh, minute=mm, second=0, microsecond=0).isoformat(),
            "routine_anchor": med.get("routine_anchor", ""),
            "checkin_window_start": format_hhmm(win_start // 60, win_start % 60),
            "checkin_window_end": format_hhmm(win_end // 60, win_end % 60),
            "schedule_status": sched_status,
            "schedule_status_label": SCHEDULE_STATUS_LABELS.get(sched_status, sched_status),
            "past_window": past_window,
            "in_window": in_window,
            "taken_today": log_status == "TAKEN_CONFIRMED",
            "adherence_status": log_status,
            "has_pending_confirmation": has_pending_conf,
            "followup_reason": reason,
            "tablets_remaining": med.get("tablets_remaining"),
            "pack_size": med.get("pack_size"),
            "daily_dosage": med.get("daily_dosage", 1),
            "low_stock": bool(med.get("tablets_remaining", 0) <= 5),
        }
        occurrences.append(occ)

    occurrences.sort(key=lambda o: (o["scheduled_minutes"], o["slot_order"], o["medication_id"]))

    due_occs = [o for o in occurrences if o["schedule_status"] == "due"]
    overdue_occs = [o for o in occurrences if o["schedule_status"] == "overdue"]
    upcoming_occs = [o for o in occurrences if o["schedule_status"] == "upcoming"]
    completed_occs = [o for o in occurrences if o["schedule_status"] == "completed"]
    uncertain_occs = [o for o in occurrences if o["schedule_status"] == "uncertain"]
    not_taken_occs = [o for o in occurrences if o["schedule_status"] == "not_taken"]

    active_routine: Optional[str] = None
    if due_occs:
        active_routine = due_occs[0]["slot"]
    else:
        for slot_name, (w_s, w_e) in ROUTINE_SLOT_WINDOWS.items():
            if w_s <= now_mins <= w_e and any(o["slot"] == slot_name for o in occurrences):
                active_routine = slot_name
                break

    next_scheduled = upcoming_occs[0] if upcoming_occs else None

    return {
        "patient_id": patient.get("id"),
        "timezone": tz_name,
        "local_date": local_date,
        "local_time": local_time,
        "local_iso": local_now.replace(microsecond=0).isoformat(),
        "local_minutes": now_mins,
        "active_routine": active_routine,
        "policy": {
            "early_checkin_minutes": early_mins,
            "post_grace_minutes": post_grace,
            "windows": {
                k: f"{format_hhmm(v[0] // 60, v[0] % 60)}-{format_hhmm(v[1] // 60, v[1] % 60)}"
                for k, v in ROUTINE_SLOT_WINDOWS.items()
            },
            "controls_questioning_only": True,
            "proactive_push_reminders_enabled": False,
        },
        "occurrences": occurrences,
        "due_occurrences": due_occs,
        "overdue_occurrences": overdue_occs,
        "upcoming_occurrences": upcoming_occs,
        "completed_occurrences": completed_occs,
        "uncertain_occurrences": uncertain_occs,
        "not_taken_occurrences": not_taken_occs,
        "counts": {
            "due": len(due_occs),
            "overdue": len(overdue_occs),
            "upcoming": len(upcoming_occs),
            "completed": len(completed_occs),
            "uncertain": len(uncertain_occs),
            "not_taken": len(not_taken_occs),
            "total": len(occurrences),
        },
        "next_scheduled": next_scheduled,
    }
