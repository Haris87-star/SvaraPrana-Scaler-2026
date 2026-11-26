"""
SvaraPrana (स्वरप्राण) - Pharmacy Blister-Pack Velocity & Jan Aushadhi Reconciliation
Scaler × Wispr Flow Hackathon 2026
Calculates remaining supply and refill due dates without confrontational framing.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, Optional


def reconcile_blister_pack_velocity(
    elder_id: str,
    medication_name: str,
    dispatch_date_iso: str,
    pack_size_tablets: int = 30,
    daily_dosage: int = 1,
    current_date_iso: Optional[str] = None,
    elder_reported_compliance_pct: float = 100.0,
    local_chemist_name: str = "Jan Aushadhi Kendra / Local Pharmacy",
) -> Dict[str, Any]:
    fmt = "%Y-%m-%d"
    dispatch_dt = datetime.strptime(dispatch_date_iso, fmt)
    current_dt = datetime.strptime(current_date_iso, fmt) if current_date_iso else datetime.now()

    days_elapsed = max(0, (current_dt - dispatch_dt).days)
    safe_dosage = max(1, daily_dosage)
    expected_exhaustion_days = int(pack_size_tablets / safe_dosage)
    expected_exhaustion_dt = dispatch_dt + timedelta(days=expected_exhaustion_days)

    expected_tablets_remaining = max(0, pack_size_tablets - (days_elapsed * safe_dosage))
    actual_days_overdue = max(0, days_elapsed - expected_exhaustion_days)
    divergence_flagged = actual_days_overdue > 3 and elder_reported_compliance_pct >= 90.0

    if divergence_flagged:
        status = "REFILL_OVERDUE_FOLLOWUP"
        divergence_severity = "HIGH" if actual_days_overdue > 6 else "MODERATE"
        clinical_note = (
            f"Expected refill date ({expected_exhaustion_dt.strftime('%b %d')}) passed {actual_days_overdue} days ago. "
            f"Check supply of {medication_name} and ask caregiver to approve a refill if needed."
        )
        suggested_action = "Prompt caregiver approval for a Jan Aushadhi refill request."
    elif actual_days_overdue > 0 or expected_tablets_remaining <= 5:
        status = "REFILL_DUE"
        divergence_severity = "LOW"
        clinical_note = f"Current supply estimate: {expected_tablets_remaining} tablets remaining (due by {expected_exhaustion_dt.strftime('%b %d')})."
        suggested_action = "Prepare a Jan Aushadhi refill request for caregiver review."
    else:
        status = "ACTIVE_ON_SCHEDULE"
        divergence_severity = "NONE"
        clinical_note = f"{expected_tablets_remaining} tablets estimated remaining. Refill schedule on track."
        suggested_action = "No refill needed today."

    return {
        "elder_id": elder_id,
        "medication_name": medication_name,
        "local_chemist": local_chemist_name,
        "dispatch_date": dispatch_date_iso,
        "days_elapsed": days_elapsed,
        "pack_size": pack_size_tablets,
        "daily_dosage": safe_dosage,
        "expected_exhaustion_date": expected_exhaustion_dt.strftime(fmt),
        "days_overdue": actual_days_overdue,
        "expected_tablets_remaining": expected_tablets_remaining,
        "elder_reported_compliance_pct": elder_reported_compliance_pct,
        "divergence_flagged": divergence_flagged,
        "divergence_severity": divergence_severity,
        "status": status,
        "clinical_note": clinical_note,
        "suggested_action": suggested_action,
    }
