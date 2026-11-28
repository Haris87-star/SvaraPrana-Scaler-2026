"""
SvaraPrana (स्वरप्राण) - Deterministic Safe Demonstration Reset Utility
Resets fictional demo state in SQLite back to a predictable clean initial check-in
without fabricating adherence confirmations or deleting patient schedules.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from storage.db import DatabaseManager, local_date_str, utc_now_iso

DEMO_BASELINE_MEDICATIONS = {
    "amma_savithri": [
        ("Telmisartan", "40mg", "Morning", "08:00", "After morning coffee/tea", 30, 1, 8, "2026-11-04", 42.0, 284.0),
        ("Metformin", "500mg", "Afternoon", "13:30", "After lunch", 30, 1, 14, "2026-11-10", 19.5, 67.5),
        ("Calcium + Vitamin D3", "500mg", "Evening", "20:30", "After dinner with warm milk", 30, 1, 18, "2026-11-14", 75.0, 287.5),
    ],
    "appa_ramaswamy": [
        ("Amlodipine", "5mg", "Morning", "08:00", "After breakfast", 30, 1, 12, "2026-11-08", 24.0, 140.0),
    ],
    "dadi_shanti": [
        ("Atorvastatin", "10mg", "Evening", "21:00", "Before sleep", 30, 1, 10, "2026-11-06", 28.0, 185.0),
    ],
}


def reset_demo_state(db_path: str | None = None, patient_id: str = "amma_savithri") -> Dict[str, Any]:
    """Resets demo check-in logs, sessions, escalations, refills, and baseline stock safely."""
    db = DatabaseManager(db_path=db_path)
    targets = list(DEMO_BASELINE_MEDICATIONS.keys()) if patient_id == "all" else [patient_id]
    now = utc_now_iso()
    today = local_date_str()
    cleared: Dict[str, Any] = {}

    with db.connection() as conn:
        for pid in targets:
            row = conn.execute("SELECT id, name FROM patients WHERE id = ?", (pid,)).fetchone()
            if not row:
                continue
            deleted_logs = conn.execute("DELETE FROM adherence_logs WHERE patient_id = ?", (pid,)).rowcount
            deleted_sess = conn.execute("DELETE FROM voice_sessions WHERE patient_id = ?", (pid,)).rowcount
            deleted_esc = conn.execute("DELETE FROM escalations WHERE patient_id = ?", (pid,)).rowcount
            deleted_ref = conn.execute("DELETE FROM refill_requests WHERE patient_id = ?", (pid,)).rowcount

            conn.execute(
                "UPDATE patients SET consent_voice = 1, consent_telemetry = 1, consent_updated_at = ? WHERE id = ?",
                (now, pid),
            )
            conn.execute("UPDATE reminders SET status = 'SCHEDULED', last_triggered_at = NULL WHERE patient_id = ?", (pid,))

            # Restore baseline scheduled meds and exact initial stock counts
            baseline_meds = DEMO_BASELINE_MEDICATIONS.get(pid, [])
            for name, dosage, slot, sched, anchor, pack, daily, stock, refill_dt, ja_price, retail_mrp in baseline_meds:
                existing = conn.execute(
                    "SELECT id FROM medications WHERE patient_id = ? AND LOWER(name) = LOWER(?) AND LOWER(slot) = LOWER(?)",
                    (pid, name, slot),
                ).fetchone()
                if existing:
                    conn.execute(
                        """
                        UPDATE medications
                        SET dosage=?, scheduled_time=?, routine_anchor=?, pack_size=?, daily_dosage=?,
                            tablets_remaining=?, last_refill_date=?, jan_aushadhi_price=?, retail_mrp=?, active=1
                        WHERE id=?
                        """,
                        (dosage, sched, anchor, pack, daily, stock, refill_dt, ja_price, retail_mrp, existing["id"]),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO medications (
                            patient_id, name, dosage, slot, scheduled_time, routine_anchor,
                            pack_size, daily_dosage, tablets_remaining, last_refill_date,
                            jan_aushadhi_price, retail_mrp, active, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                        """,
                        (pid, name, dosage, slot, sched, anchor, pack, daily, stock, refill_dt, ja_price, retail_mrp, now),
                    )

            cleared[pid] = {
                "adherence_logs_deleted": deleted_logs,
                "voice_sessions_deleted": deleted_sess,
                "escalations_deleted": deleted_esc,
                "refill_requests_deleted": deleted_ref,
                "medications_restored": len(baseline_meds),
                "reset_date": today,
            }

    for pid in cleared:
        db.log_audit(pid, "DEMO_STATE_RESET", "Reset demo medication check-in state cleanly to baseline.")

    overview = db.list_medications(targets[0]) if targets and targets[0] in cleared else []
    return {
        "status": "RESET_OK",
        "db_path": db.db_path,
        "reset_summary": cleared,
        "active_patient_medications": [
            {
                "name": f"{m['name']} {m['dosage']}".strip(),
                "slot": m["slot"],
                "scheduled_time": m["scheduled_time"],
                "tablets_remaining": m["tablets_remaining"],
                "adherence_state": m["adherence_state"],
            }
            for m in overview
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safely reset SvaraPrana demonstration state in SQLite.")
    parser.add_argument("--db-path", default=None, help="Path to SQLite DB (defaults to SVARAPRANA_DB_PATH).")
    parser.add_argument("--patient", default="amma_savithri", help="Patient ID or 'all' (default: amma_savithri).")
    args = parser.parse_args(argv)
    res = reset_demo_state(db_path=args.db_path, patient_id=args.patient)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
