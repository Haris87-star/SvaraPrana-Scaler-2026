"""
SvaraPrana (स्वरप्राण) - SQLite Persistence & DPDP-Compliant Care Records
Scaler × Wispr Flow Hackathon 2026
Handles patient profiles, medication schedules, duplicate-safe adherence logs,
reminders, Jan Aushadhi refills with caregiver approval, care circle, escalations,
voice session context, and DPDP deletion/erasure controls.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from storage.scheduler import (
    DEFAULT_PATIENT_TIMEZONE,
    SLOT_DEFAULT_TIME,
    build_occurrence_key,
    evaluate_daily_schedule,
    format_hhmm,
    normalize_slot_name,
    parse_scheduled_hhmm,
    resolve_now_utc,
    resolve_patient_local_now,
    validate_timezone_name,
)


def utc_now_iso(clock: Optional[Callable[[], datetime]] = None) -> str:
    return resolve_now_utc(clock=clock).strftime("%Y-%m-%dT%H:%M:%SZ")


def local_date_str(
    patient_tz: Optional[str] = None,
    *,
    clock: Optional[Callable[[], datetime]] = None,
    now_override: Optional[datetime | str] = None,
) -> str:
    return resolve_patient_local_now(
        patient_tz or DEFAULT_PATIENT_TIMEZONE,
        clock=clock,
        now_override=now_override,
    ).strftime("%Y-%m-%d")


def sanitize_phone(raw_phone: Optional[str]) -> str:
    """Normalizes Indian or E.164 phone numbers cleanly without throwing on spaces."""
    if not raw_phone:
        return ""
    cleaned = re.sub(r"[^0-9+]", "", raw_phone.strip())
    if cleaned.startswith("00"):
        cleaned = "+" + cleaned[2:]
    digits = re.sub(r"\D", "", cleaned)
    if len(digits) == 10:
        return f"+91{digits}"
    if len(digits) == 12 and digits.startswith("91"):
        return f"+{digits}"
    if cleaned.startswith("+") and 8 <= len(digits) <= 15:
        return f"+{digits}"
    return cleaned


def clean_text(value: Optional[str], max_len: int = 240, default: str = "") -> str:
    if value is None:
        return default
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(value)).strip()
    return text[:max_len] if len(text) > max_len else text


ADHERENCE_STATE_LABELS = {
    "CONFIRMED_TAKEN": "Confirmed taken",
    "REPORTED_NOT_TAKEN": "Reported not taken",
    "UNCERTAIN": "Uncertain",
    "PENDING_CONFIRMATION": "Pending confirmation",
    "UNABLE_TO_COMPLETE": "Unable to complete check-in",
    "NOT_YET_CHECKED_IN": "Not yet checked in",
}


def map_adherence_state(status: Optional[str], has_pending_confirmation: bool = False) -> str:
    """Maps internal adherence log status to explicit caregiver dashboard states."""
    if status == "TAKEN_CONFIRMED":
        return "CONFIRMED_TAKEN"
    if status == "SKIPPED_OR_PENDING":
        return "REPORTED_NOT_TAKEN"
    if status == "UNCERTAIN_NEEDS_FOLLOWUP":
        return "UNCERTAIN"
    if status in ("UNABLE_TO_COMPLETE", "NO_RESPONSE_FOLLOWUP"):
        return "UNABLE_TO_COMPLETE"
    if status in ("CLARIFICATION_NEEDED", "TAKEN_NEEDS_FOLLOWUP") or has_pending_confirmation:
        return "PENDING_CONFIRMATION"
    return "NOT_YET_CHECKED_IN"


VALID_ADHERENCE_STATUSES = frozenset({
    "TAKEN_CONFIRMED",
    "TAKEN_NEEDS_FOLLOWUP",
    "UNCERTAIN_NEEDS_FOLLOWUP",
    "CLARIFICATION_NEEDED",
    "SKIPPED_OR_PENDING",
    "NO_RESPONSE_FOLLOWUP",
    "UNABLE_TO_COMPLETE",
})


class DatabaseManager:
    """Thread-safe SQLite manager for SvaraPrana healthcare workflows."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        default_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "svarapraana.db",
        )
        self.db_path = db_path or os.environ.get("SVARAPRANA_DB_PATH") or default_path
        parent_dir = os.path.dirname(os.path.abspath(self.db_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._conn_ino: Optional[int] = None
        self._tx_depth: int = 0
        self._clock: Optional[Callable[[], datetime]] = clock
        self.init_schema()
        self.seed_defaults_if_empty()

    def _current_db_inode(self) -> Optional[int]:
        if self.db_path == ":memory:":
            return None
        try:
            return os.stat(self.db_path).st_ino
        except OSError:
            return None

    def _ensure_connection(self) -> sqlite3.Connection:
        cur_ino = self._current_db_inode()
        if self._conn is not None:
            if cur_ino is None or self._conn_ino is None or cur_ino == self._conn_ino:
                return self._conn
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        self._conn = conn
        self._conn_ino = self._current_db_inode()
        return conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
                self._conn_ino = None
                self._tx_depth = 0

    def __del__(self) -> None:
        try:
            if getattr(self, "_conn", None) is not None:
                self._conn.close()
        except Exception:
            pass

    @contextmanager
    def connection(self):
        with self._lock:
            conn = self._ensure_connection()
            outer = self._tx_depth == 0
            self._tx_depth += 1
            try:
                yield conn
                if outer and conn.in_transaction:
                    conn.commit()
            except Exception:
                if outer and conn.in_transaction:
                    conn.rollback()
                raise
            finally:
                self._tx_depth = max(0, self._tx_depth - 1)

    def init_schema(self) -> None:
        with self.connection() as conn:
            cur = conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS patients (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    relation TEXT NOT NULL DEFAULT 'Parent',
                    age INTEGER NOT NULL DEFAULT 70,
                    phone TEXT NOT NULL,
                    language TEXT NOT NULL DEFAULT 'kn',
                    city TEXT NOT NULL DEFAULT '',
                    address TEXT NOT NULL DEFAULT '',
                    phone_type TEXT NOT NULL DEFAULT 'Feature / Keypad Phone',
                    consent_voice INTEGER NOT NULL DEFAULT 0,
                    consent_telemetry INTEGER NOT NULL DEFAULT 0,
                    consent_updated_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS medications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    dosage TEXT NOT NULL DEFAULT '',
                    slot TEXT NOT NULL DEFAULT 'Morning',
                    scheduled_time TEXT NOT NULL DEFAULT '08:00',
                    routine_anchor TEXT NOT NULL DEFAULT '',
                    pack_size INTEGER NOT NULL DEFAULT 30,
                    daily_dosage INTEGER NOT NULL DEFAULT 1,
                    tablets_remaining INTEGER NOT NULL DEFAULT 30,
                    last_refill_date TEXT,
                    jan_aushadhi_price REAL NOT NULL DEFAULT 0.0,
                    retail_mrp REAL NOT NULL DEFAULT 0.0,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS adherence_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
                    medication_id INTEGER REFERENCES medications(id) ON DELETE SET NULL,
                    elder_name TEXT NOT NULL DEFAULT '',
                    slot_name TEXT NOT NULL DEFAULT '',
                    medication TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    confirmation_method TEXT NOT NULL DEFAULT 'voice',
                    transcript TEXT NOT NULL DEFAULT '',
                    detected_language TEXT NOT NULL DEFAULT 'en',
                    intent TEXT NOT NULL DEFAULT 'UNCLEAR',
                    latency_sec REAL,
                    hesitation_flagged INTEGER NOT NULL DEFAULT 0,
                    acoustic_metrics_json TEXT NOT NULL DEFAULT '{}',
                    idempotency_key TEXT UNIQUE,
                    log_date TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
                    medication_id INTEGER REFERENCES medications(id) ON DELETE SET NULL,
                    title TEXT NOT NULL,
                    scheduled_time TEXT NOT NULL,
                    channel TEXT NOT NULL DEFAULT 'voice_demo',
                    status TEXT NOT NULL DEFAULT 'SCHEDULED',
                    last_triggered_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS refill_requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
                    pharmacy_name TEXT NOT NULL,
                    items_json TEXT NOT NULL,
                    jan_aushadhi_total REAL NOT NULL DEFAULT 0.0,
                    retail_total REAL NOT NULL DEFAULT 0.0,
                    caregiver_name TEXT NOT NULL DEFAULT '',
                    caregiver_approved INTEGER NOT NULL DEFAULT 0,
                    approved_at TEXT,
                    status TEXT NOT NULL DEFAULT 'PENDING_CAREGIVER_APPROVAL',
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS care_circle (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 2,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS escalations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
                    tier INTEGER NOT NULL,
                    trigger_reason TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'SIMULATED',
                    ambulance_status TEXT NOT NULL DEFAULT 'NOT_REQUESTED',
                    location_source TEXT NOT NULL DEFAULT 'UNAVAILABLE',
                    latitude REAL,
                    longitude REAL,
                    caregiver_notified INTEGER NOT NULL DEFAULT 0,
                    resolved INTEGER NOT NULL DEFAULT 0,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS voice_sessions (
                    id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
                    mode TEXT NOT NULL DEFAULT 'VOICE_DEMO',
                    language TEXT NOT NULL DEFAULT 'kn',
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    current_step TEXT NOT NULL DEFAULT 'GREETING',
                    context_json TEXT NOT NULL DEFAULT '{}',
                    turns_json TEXT NOT NULL DEFAULT '[]',
                    started_at TEXT NOT NULL,
                    ended_at TEXT
                );

                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT,
                    event_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            # Migrate legacy adherence_logs table if created by old main.py
            cols = {
                row["name"]
                for row in cur.execute("PRAGMA table_info(adherence_logs)").fetchall()
            }
            migrations = {
                "patient_id": "ALTER TABLE adherence_logs ADD COLUMN patient_id TEXT NOT NULL DEFAULT 'amma_savithri'",
                "medication_id": "ALTER TABLE adherence_logs ADD COLUMN medication_id INTEGER",
                "confirmation_method": "ALTER TABLE adherence_logs ADD COLUMN confirmation_method TEXT NOT NULL DEFAULT 'voice'",
                "detected_language": "ALTER TABLE adherence_logs ADD COLUMN detected_language TEXT NOT NULL DEFAULT 'en'",
                "intent": "ALTER TABLE adherence_logs ADD COLUMN intent TEXT NOT NULL DEFAULT 'UNCLEAR'",
                "hesitation_flagged": "ALTER TABLE adherence_logs ADD COLUMN hesitation_flagged INTEGER NOT NULL DEFAULT 0",
                "acoustic_metrics_json": "ALTER TABLE adherence_logs ADD COLUMN acoustic_metrics_json TEXT NOT NULL DEFAULT '{}'",
                "idempotency_key": "ALTER TABLE adherence_logs ADD COLUMN idempotency_key TEXT",
                "log_date": "ALTER TABLE adherence_logs ADD COLUMN log_date TEXT NOT NULL DEFAULT ''",
            }
            for col_name, ddl in migrations.items():
                if col_name not in cols:
                    cur.execute(ddl)
            # Migrate patients table to keep independent elder (spoken) and caregiver UI languages
            patient_cols = {
                row["name"]
                for row in cur.execute("PRAGMA table_info(patients)").fetchall()
            }
            if "caregiver_language" not in patient_cols:
                cur.execute(
                    "ALTER TABLE patients ADD COLUMN caregiver_language TEXT NOT NULL DEFAULT 'en'"
                )
            if "timezone" not in patient_cols:
                cur.execute(
                    "ALTER TABLE patients ADD COLUMN timezone TEXT NOT NULL DEFAULT 'Asia/Kolkata'"
                )

            # Re-check adherence_logs for multi-occurrence daily disambiguation
            adh_cols = {
                row["name"]
                for row in cur.execute("PRAGMA table_info(adherence_logs)").fetchall()
            }
            if "occurrence_key" not in adh_cols:
                cur.execute(
                    "ALTER TABLE adherence_logs ADD COLUMN occurrence_key TEXT NOT NULL DEFAULT ''"
                )
            if "scheduled_time" not in adh_cols:
                cur.execute(
                    "ALTER TABLE adherence_logs ADD COLUMN scheduled_time TEXT NOT NULL DEFAULT ''"
                )
            # Migrate medications table away from legacy table-level UNIQUE(patient_id, name, slot)
            # so soft-deleted medications (active = 0) can be cleanly re-added without IntegrityError.
            med_ddl_row = cur.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'medications'"
            ).fetchone()
            med_ddl = (med_ddl_row["sql"] if med_ddl_row else "") or ""
            if "UNIQUE(patient_id, name, slot)" in med_ddl or "UNIQUE (patient_id, name, slot)" in med_ddl:
                conn.execute("PRAGMA foreign_keys = OFF;")
                cur.executescript(
                    """
                    CREATE TABLE medications_migrated (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
                        name TEXT NOT NULL,
                        dosage TEXT NOT NULL DEFAULT '',
                        slot TEXT NOT NULL DEFAULT 'Morning',
                        scheduled_time TEXT NOT NULL DEFAULT '08:00',
                        routine_anchor TEXT NOT NULL DEFAULT '',
                        pack_size INTEGER NOT NULL DEFAULT 30,
                        daily_dosage INTEGER NOT NULL DEFAULT 1,
                        tablets_remaining INTEGER NOT NULL DEFAULT 30,
                        last_refill_date TEXT,
                        jan_aushadhi_price REAL NOT NULL DEFAULT 0.0,
                        retail_mrp REAL NOT NULL DEFAULT 0.0,
                        active INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL
                    );
                    INSERT INTO medications_migrated
                        (id, patient_id, name, dosage, slot, scheduled_time, routine_anchor,
                         pack_size, daily_dosage, tablets_remaining, last_refill_date,
                         jan_aushadhi_price, retail_mrp, active, created_at)
                    SELECT id, patient_id, name, dosage, slot, scheduled_time, routine_anchor,
                           pack_size, daily_dosage, tablets_remaining, last_refill_date,
                           jan_aushadhi_price, retail_mrp, active, created_at
                    FROM medications;
                    DROP TABLE medications;
                    ALTER TABLE medications_migrated RENAME TO medications;
                    """
                )
                conn.execute("PRAGMA foreign_keys = ON;")

            cur.execute("DROP INDEX IF EXISTS idx_medications_active_unique")
            cur.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_medications_active_occ_unique "
                "ON medications(patient_id, LOWER(name), LOWER(slot), scheduled_time) WHERE active = 1"
            )
            cur.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_adherence_idempotency ON adherence_logs(idempotency_key) WHERE idempotency_key IS NOT NULL"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_adherence_occ ON adherence_logs(patient_id, log_date, occurrence_key, medication_id)"
            )

    def seed_defaults_if_empty(self) -> None:
        now = utc_now_iso()
        with self.connection() as conn:
            cur = conn.cursor()
            count = cur.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
            if count > 0:
                return

            default_patients = [
                (
                    "amma_savithri",
                    "Savithri Devi",
                    "Mother (Amma)",
                    68,
                    "+919000000101",
                    "kn",
                    "Bengaluru, Karnataka",
                    "Demo Residence, Bengaluru",
                    "Nokia 105 (2G Keypad)",
                    1,
                    1,
                    now,
                    now,
                ),
                (
                    "appa_ramaswamy",
                    "Ramaswamy Iyer",
                    "Father (Appa)",
                    74,
                    "+919000000102",
                    "ta",
                    "Madurai, Tamil Nadu",
                    "Demo Residence, Madurai",
                    "Samsung Guru (2G Keypad)",
                    1,
                    1,
                    now,
                    now,
                ),
                (
                    "dadi_shanti",
                    "Shanti Sharma",
                    "Grandmother (Dadi)",
                    75,
                    "+919000000103",
                    "hi",
                    "Varanasi, Uttar Pradesh",
                    "Demo Residence, Varanasi",
                    "JioPhone Keypad",
                    1,
                    1,
                    now,
                    now,
                ),
            ]
            cur.executemany(
                """
                INSERT INTO patients (
                    id, name, relation, age, phone, language, city, address,
                    phone_type, consent_voice, consent_telemetry, consent_updated_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                default_patients,
            )

            default_meds = [
                ("amma_savithri", "Telmisartan", "40mg", "Morning", "08:00", "After morning coffee/tea", 30, 1, 8, "2026-11-04", 42.0, 284.0, 1, now),
                ("amma_savithri", "Metformin", "500mg", "Afternoon", "13:30", "After lunch", 30, 1, 14, "2026-11-10", 19.5, 67.5, 1, now),
                ("amma_savithri", "Calcium + Vitamin D3", "500mg", "Evening", "20:30", "After dinner with warm milk", 30, 1, 18, "2026-11-14", 75.0, 287.5, 1, now),
                ("appa_ramaswamy", "Amlodipine", "5mg", "Morning", "08:00", "After breakfast", 30, 1, 12, "2026-11-08", 24.0, 140.0, 1, now),
                ("dadi_shanti", "Atorvastatin", "10mg", "Evening", "21:00", "Before sleep", 30, 1, 10, "2026-11-06", 28.0, 185.0, 1, now),
            ]
            cur.executemany(
                """
                INSERT INTO medications (
                    patient_id, name, dosage, slot, scheduled_time, routine_anchor,
                    pack_size, daily_dosage, tablets_remaining, last_refill_date,
                    jan_aushadhi_price, retail_mrp, active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                default_meds,
            )

            default_circle = [
                ("amma_savithri", "Meera Devi", "Demo Caregiver (Daughter)", "+919000000104", 1, now),
                ("amma_savithri", "Karthik", "Demo Secondary Contact", "+919000000105", 2, now),
                ("amma_savithri", "Rohan", "Demo Neighbor Contact", "+919000000106", 2, now),
                ("amma_savithri", "Dr. Rao", "Demo Physician Reference", "+919000000107", 3, now),
            ]
            cur.executemany(
                """
                INSERT INTO care_circle (patient_id, name, role, phone, priority, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                default_circle,
            )

            default_reminders = [
                ("amma_savithri", 1, "Morning BP Medication Check", "08:00", "voice_demo", "SCHEDULED", None, now),
                ("amma_savithri", 2, "Afternoon Diabetes Medication Check", "13:30", "voice_demo", "SCHEDULED", None, now),
                ("amma_savithri", 3, "Evening Calcium & Wellness Check", "20:30", "voice_demo", "SCHEDULED", None, now),
            ]
            cur.executemany(
                """
                INSERT INTO reminders (patient_id, medication_id, title, scheduled_time, channel, status, last_triggered_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                default_reminders,
            )

    # ------------------------------------------------------------------
    # Patients & Consent
    # ------------------------------------------------------------------
    def list_patients(self) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM patients ORDER BY created_at ASC").fetchall()
            return [dict(r) for r in rows]

    def get_patient(self, patient_id: str) -> Optional[Dict[str, Any]]:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
            return dict(row) if row else None

    def upsert_patient(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        pid = clean_text(payload.get("id"), 64) or f"patient_{uuid.uuid4().hex[:8]}"
        name = clean_text(payload.get("name"), 120)
        if not name:
            raise ValueError("Patient name is required")
        phone = sanitize_phone(payload.get("phone"))
        if len(re.sub(r"\D", "", phone)) < 8:
            raise ValueError("Valid phone number (at least 8 digits) is required")
        age = max(1, min(120, int(payload.get("age", 70))))
        relation = clean_text(payload.get("relation"), 60, "Parent")
        language = clean_text(payload.get("language") or payload.get("elder_language"), 10, "kn").lower()
        caregiver_language = clean_text(payload.get("caregiver_language"), 10, "en").lower()
        timezone_name = validate_timezone_name(payload.get("timezone"))
        city = clean_text(payload.get("city"), 120, "")
        address = clean_text(payload.get("address"), 240, "")
        phone_type = clean_text(payload.get("phone_type"), 80, "Feature / Keypad Phone")
        consent_voice = 1 if payload.get("consent_voice", True) else 0
        consent_telemetry = 1 if payload.get("consent_telemetry", True) else 0
        now = utc_now_iso(clock=self._clock)

        with self.connection() as conn:
            existing = conn.execute("SELECT id FROM patients WHERE id = ?", (pid,)).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE patients
                    SET name=?, relation=?, age=?, phone=?, language=?, caregiver_language=?, timezone=?, city=?, address=?,
                        phone_type=?, consent_voice=?, consent_telemetry=?, consent_updated_at=?
                    WHERE id=?
                    """,
                    (name, relation, age, phone, language, caregiver_language, timezone_name, city, address, phone_type, consent_voice, consent_telemetry, now, pid),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO patients (
                        id, name, relation, age, phone, language, caregiver_language, timezone, city, address,
                        phone_type, consent_voice, consent_telemetry, consent_updated_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (pid, name, relation, age, phone, language, caregiver_language, timezone_name, city, address, phone_type, consent_voice, consent_telemetry, now, now),
                )
        self.log_audit(pid, "PATIENT_SAVED", f"Updated profile for {name} (consent_voice={consent_voice})")
        return self.get_patient(pid)  # type: ignore

    def update_patient_languages(
        self,
        patient_id: str,
        elder_language: Optional[str] = None,
        caregiver_language: Optional[str] = None,
    ) -> Dict[str, Any]:
        existing = self.get_patient(patient_id)
        if not existing:
            raise ValueError(f"Unknown patient_id: {patient_id}")
        next_elder = clean_text(elder_language, 10, existing.get("language", "kn")).lower()
        next_caregiver = clean_text(caregiver_language, 10, existing.get("caregiver_language", "en")).lower()
        with self.connection() as conn:
            conn.execute(
                "UPDATE patients SET language=?, caregiver_language=? WHERE id=?",
                (next_elder, next_caregiver, patient_id),
            )
        self.log_audit(patient_id, "LANGUAGE_UPDATED", f"elder={next_elder}, caregiver={next_caregiver}")
        return self.get_patient(patient_id)  # type: ignore

    def update_consent(self, patient_id: str, consent_voice: bool, consent_telemetry: bool) -> Dict[str, Any]:
        now = utc_now_iso()
        with self.connection() as conn:
            res = conn.execute(
                "UPDATE patients SET consent_voice=?, consent_telemetry=?, consent_updated_at=? WHERE id=?",
                (1 if consent_voice else 0, 1 if consent_telemetry else 0, now, patient_id),
            )
            if res.rowcount == 0:
                raise ValueError(f"Unknown patient_id: {patient_id}")
        self.log_audit(patient_id, "CONSENT_UPDATED", f"voice={consent_voice}, telemetry={consent_telemetry}")
        return self.get_patient(patient_id)  # type: ignore

    # ------------------------------------------------------------------
    # Medications & Duplicate-Safe Adherence Logs
    # ------------------------------------------------------------------
    def list_medications(
        self,
        patient_id: str,
        *,
        clock: Optional[Callable[[], datetime]] = None,
        now_override: Optional[datetime | str] = None,
    ) -> List[Dict[str, Any]]:
        eff_clock = clock or self._clock
        with self.connection() as conn:
            patient = self.get_patient(patient_id) or {"id": patient_id, "timezone": DEFAULT_PATIENT_TIMEZONE}
            today = local_date_str(patient.get("timezone"), clock=eff_clock, now_override=now_override)
            meds = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM medications WHERE patient_id = ? AND active = 1 ORDER BY scheduled_time ASC, id ASC",
                    (patient_id,),
                ).fetchall()
            ]
            today_logs = conn.execute(
                """
                SELECT medication_id, occurrence_key, scheduled_time, log_date, status, confirmation_method,
                       intent, hesitation_flagged, timestamp, latency_sec, acoustic_metrics_json
                FROM adherence_logs
                WHERE patient_id = ? AND log_date = ?
                ORDER BY id DESC
                """,
                (patient_id, today),
            ).fetchall()
            log_dicts = [dict(r) for r in today_logs]
            sched = evaluate_daily_schedule(
                patient,
                meds,
                log_dicts,
                clock=eff_clock,
                now_override=now_override,
            )
            occ_by_mid = {int(o["medication_id"]): o for o in sched["occurrences"]}
            latest_by_occ: Dict[str, Dict[str, Any]] = {}
            latest_by_med: Dict[int, Dict[str, Any]] = {}
            for row in log_dicts:
                ok_k = (row.get("occurrence_key") or "").strip()
                if ok_k and ok_k not in latest_by_occ:
                    latest_by_occ[ok_k] = row
                mid = row["medication_id"]
                if mid is not None and mid not in latest_by_med:
                    latest_by_med[mid] = row

            for m in meds:
                occ = occ_by_mid.get(int(m["id"]), {})
                occ_key = occ.get("occurrence_key", "")
                tlog = latest_by_occ.get(occ_key) or latest_by_med.get(m["id"])
                m["today_log"] = tlog
                # Safety invariant: only unambiguous explicit confirmation marks medication taken.
                m["taken_today"] = bool(tlog and tlog["status"] == "TAKEN_CONFIRMED")
                m["adherence_state"] = map_adherence_state(tlog["status"] if tlog else None)
                m["last_recorded_at"] = tlog["timestamp"] if tlog else None
                m["occurrence_key"] = occ_key
                m["schedule_status"] = occ.get("schedule_status", "upcoming")
                m["schedule_status_label"] = occ.get("schedule_status_label", "Upcoming")
                m["checkin_window_start"] = occ.get("checkin_window_start")
                m["checkin_window_end"] = occ.get("checkin_window_end")
                m["low_stock"] = bool(m.get("tablets_remaining", 0) <= 5)
            return meds

    def add_medication(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        patient_id = clean_text(payload.get("patient_id"), 64, "amma_savithri")
        patient = self.get_patient(patient_id)
        if not patient:
            raise ValueError(f"Unknown patient_id: {patient_id}")
        name = clean_text(payload.get("name"), 120)
        if not name:
            raise ValueError("Medication name is required")
        slot_raw = clean_text(payload.get("slot"), 30, "Morning").lower()
        slot_map = {"morning": "Morning", "afternoon": "Afternoon", "evening": "Evening", "night": "Night"}
        if slot_raw not in slot_map:
            raise ValueError("Medication slot must be Morning, Afternoon, Evening, or Night")
        slot = slot_map[slot_raw]
        dosage = clean_text(payload.get("dosage"), 60, "")
        raw_time = clean_text(payload.get("scheduled_time"), 20, "")
        if not raw_time:
            raw_time = SLOT_DEFAULT_TIME.get(slot, "08:00")
        hh, mm = parse_scheduled_hhmm(raw_time, fallback_slot=slot)
        scheduled_time = format_hhmm(hh, mm)
        routine_anchor = clean_text(payload.get("routine_anchor"), 140, "")
        raw_pack = payload.get("pack_size")
        pack_size = max(1, min(365, int(30 if raw_pack is None else raw_pack)))
        raw_daily = payload.get("daily_dosage")
        daily_dosage = max(1, min(10, int(1 if raw_daily is None else raw_daily)))
        raw_remaining = payload.get("tablets_remaining")
        tablets_remaining = pack_size if raw_remaining is None else max(0, min(pack_size, int(raw_remaining)))
        raw_jan = payload.get("jan_aushadhi_price")
        jan_price = max(0.0, float(0.0 if raw_jan is None else raw_jan))
        raw_mrp = payload.get("retail_mrp")
        retail_mrp = max(0.0, float(0.0 if raw_mrp is None else raw_mrp))
        now = utc_now_iso(clock=self._clock)
        today = local_date_str(patient.get("timezone"), clock=self._clock)

        with self.connection() as conn:
            existing = conn.execute(
                "SELECT id FROM medications WHERE patient_id = ? AND LOWER(name) = LOWER(?) AND LOWER(slot) = LOWER(?) AND scheduled_time = ? AND active = 1",
                (patient_id, name, slot, scheduled_time),
            ).fetchone()
            if existing:
                raise ValueError(f"Medication '{name}' in slot '{slot}' at '{scheduled_time}' already exists for this patient")
            cur = conn.execute(
                """
                INSERT INTO medications (
                    patient_id, name, dosage, slot, scheduled_time, routine_anchor,
                    pack_size, daily_dosage, tablets_remaining, last_refill_date,
                    jan_aushadhi_price, retail_mrp, active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    patient_id, name, dosage, slot, scheduled_time, routine_anchor,
                    pack_size, daily_dosage, tablets_remaining, today,
                    jan_price, retail_mrp, now,
                ),
            )
            med_id = cur.lastrowid
            row = dict(conn.execute("SELECT * FROM medications WHERE id = ?", (med_id,)).fetchone())
        self.log_audit(patient_id, "MEDICATION_ADDED", f"{name} {dosage} ({slot})")
        return row

    def delete_medication(self, med_id: int) -> bool:
        with self.connection() as conn:
            res = conn.execute("UPDATE medications SET active = 0 WHERE id = ?", (med_id,))
            return res.rowcount > 0

    def record_adherence(
        self,
        patient_id: str,
        medication_id: Optional[int],
        slot_name: str,
        medication_name: str,
        status: str,
        confirmation_method: str,
        transcript: str,
        detected_language: str,
        intent: str,
        latency_sec: Optional[float],
        hesitation_flagged: bool,
        acoustic_metrics: Optional[Dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        allow_daily_update: bool = True,
        notes: Optional[str] = None,
        occurrence_key: Optional[str] = None,
        scheduled_time: Optional[str] = None,
        now_override: Optional[datetime | str] = None,
    ) -> Dict[str, Any]:
        if status not in VALID_ADHERENCE_STATUSES:
            raise ValueError(f"Invalid adherence status '{status}'. Allowed: {sorted(VALID_ADHERENCE_STATUSES)}")
        if notes:
            acoustic_metrics = {**(acoustic_metrics or {}), "followup_reason": clean_text(notes, 200)}
        patient = self.get_patient(patient_id)
        if not patient:
            raise ValueError(f"Unknown patient_id: {patient_id}")

        today = local_date_str(patient.get("timezone"), clock=self._clock, now_override=now_override)
        now = utc_now_iso(clock=self._clock) if now_override is None else resolve_now_utc(now_override=now_override).strftime("%Y-%m-%dT%H:%M:%SZ")
        metrics_json = json.dumps(acoustic_metrics or {})

        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            resolved_sched_time = clean_text(scheduled_time, 20, "")
            resolved_slot = clean_text(slot_name, 40, "Morning")
            occ_key = clean_text(occurrence_key, 120, "")
            if medication_id is not None:
                med_row = conn.execute(
                    "SELECT id, patient_id, slot, scheduled_time FROM medications WHERE id = ? AND active = 1",
                    (medication_id,),
                ).fetchone()
                if not med_row or med_row["patient_id"] != patient_id:
                    raise ValueError(f"Active medication {medication_id} not found for patient '{patient_id}'")
                resolved_slot = normalize_slot_name(slot_name or med_row["slot"], resolved_sched_time or med_row["scheduled_time"])
                if not resolved_sched_time:
                    resolved_sched_time = str(med_row["scheduled_time"] or "")
                if not occ_key:
                    occ_key = build_occurrence_key(today, int(medication_id), resolved_slot, resolved_sched_time)

            # 1. Exact idempotency key deduplication
            if idempotency_key:
                dup = conn.execute(
                    "SELECT * FROM adherence_logs WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if dup:
                    res = dict(dup)
                    res["duplicate_prevented"] = True
                    return res

            # 2. Daily per-occurrence duplicate prevention & transition-safe blister stock accounting
            if medication_id is not None:
                existing_today = conn.execute(
                    """
                    SELECT * FROM adherence_logs
                    WHERE patient_id = ? AND medication_id = ? AND log_date = ?
                      AND (occurrence_key = ? OR occurrence_key = '')
                    ORDER BY id DESC LIMIT 1
                    """,
                    (patient_id, medication_id, today, occ_key),
                ).fetchone()
                if existing_today:
                    if existing_today["status"] == status and not allow_daily_update:
                        res = dict(existing_today)
                        res["duplicate_prevented"] = True
                        return res
                    if existing_today["status"] == "TAKEN_CONFIRMED" and status == "TAKEN_CONFIRMED":
                        res = dict(existing_today)
                        res["duplicate_prevented"] = True
                        return res
                    was_taken = existing_today["status"] == "TAKEN_CONFIRMED"
                    is_taken = status == "TAKEN_CONFIRMED"
                    conn.execute(
                        """
                        UPDATE adherence_logs
                        SET status=?, confirmation_method=?, transcript=?, detected_language=?,
                            intent=?, latency_sec=?, hesitation_flagged=?, acoustic_metrics_json=?,
                            idempotency_key=COALESCE(?, idempotency_key),
                            occurrence_key=COALESCE(NULLIF(?, ''), occurrence_key),
                            scheduled_time=COALESCE(NULLIF(?, ''), scheduled_time),
                            timestamp=?
                        WHERE id=?
                        """,
                        (
                            status, confirmation_method, clean_text(transcript, 500),
                            detected_language, intent, latency_sec,
                            1 if hesitation_flagged else 0, metrics_json,
                            idempotency_key, occ_key, resolved_sched_time, now, existing_today["id"],
                        ),
                    )
                    if not was_taken and is_taken:
                        conn.execute(
                            "UPDATE medications SET tablets_remaining = MAX(0, tablets_remaining - daily_dosage) WHERE id = ?",
                            (medication_id,),
                        )
                    elif was_taken and not is_taken:
                        conn.execute(
                            "UPDATE medications SET tablets_remaining = MIN(pack_size, tablets_remaining + daily_dosage) WHERE id = ?",
                            (medication_id,),
                        )
                    updated = dict(conn.execute("SELECT * FROM adherence_logs WHERE id = ?", (existing_today["id"],)).fetchone())
                    updated["duplicate_prevented"] = False
                    updated["updated_existing_daily_record"] = True
                    return updated

            cur = conn.execute(
                """
                INSERT INTO adherence_logs (
                    patient_id, medication_id, elder_name, slot_name, medication, status,
                    confirmation_method, transcript, detected_language, intent,
                    latency_sec, hesitation_flagged, acoustic_metrics_json,
                    idempotency_key, occurrence_key, scheduled_time, log_date, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    patient_id, medication_id, patient["name"], resolved_slot, medication_name,
                    status, confirmation_method, clean_text(transcript, 500),
                    detected_language, intent, latency_sec, 1 if hesitation_flagged else 0,
                    metrics_json, idempotency_key, occ_key, resolved_sched_time, today, now,
                ),
            )
            log_id = cur.lastrowid

            # Decrement remaining blister stock strictly on explicit confirmed intake
            if medication_id is not None and status == "TAKEN_CONFIRMED":
                conn.execute(
                    "UPDATE medications SET tablets_remaining = MAX(0, tablets_remaining - daily_dosage) WHERE id = ?",
                    (medication_id,),
                )

            created = dict(conn.execute("SELECT * FROM adherence_logs WHERE id = ?", (log_id,)).fetchone())
            created["duplicate_prevented"] = False
            return created

    def list_adherence_logs(self, patient_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            if patient_id:
                rows = conn.execute(
                    "SELECT * FROM adherence_logs WHERE patient_id = ? ORDER BY id DESC LIMIT ?",
                    (patient_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM adherence_logs ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Reminders
    # ------------------------------------------------------------------
    def list_reminders(self, patient_id: str) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM reminders WHERE patient_id = ? ORDER BY scheduled_time ASC, id ASC",
                (patient_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def create_reminder(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        patient_id = clean_text(payload.get("patient_id"), 64, "amma_savithri")
        if not self.get_patient(patient_id):
            raise ValueError(f"Unknown patient_id: {patient_id}")
        title = clean_text(payload.get("title"), 160)
        if not title:
            raise ValueError("Reminder title is required")
        scheduled_time = clean_text(payload.get("scheduled_time"), 20, "08:00")
        channel = clean_text(payload.get("channel"), 40, "voice_demo")
        medication_id = payload.get("medication_id")
        now = utc_now_iso()
        with self.connection() as conn:
            existing = conn.execute(
                "SELECT * FROM reminders WHERE patient_id = ? AND LOWER(title) = LOWER(?) AND scheduled_time = ?",
                (patient_id, title, scheduled_time),
            ).fetchone()
            if existing:
                res = dict(existing)
                res["duplicate_prevented"] = True
                return res
            cur = conn.execute(
                """
                INSERT INTO reminders (patient_id, medication_id, title, scheduled_time, channel, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'SCHEDULED', ?)
                """,
                (patient_id, medication_id, title, scheduled_time, channel, now),
            )
            row = dict(conn.execute("SELECT * FROM reminders WHERE id = ?", (cur.lastrowid,)).fetchone())
            row["duplicate_prevented"] = False
            return row

    def update_reminder_status(self, reminder_id: int, status: str) -> Optional[Dict[str, Any]]:
        allowed = {"SCHEDULED", "TRIGGERED", "ACKNOWLEDGED", "COMPLETED", "SNOOZED", "CANCELLED"}
        status_up = status.upper()
        if status_up not in allowed:
            raise ValueError(f"Invalid reminder status: {status}")
        now = utc_now_iso()
        with self.connection() as conn:
            res = conn.execute(
                "UPDATE reminders SET status=?, last_triggered_at=? WHERE id=?",
                (status_up, now if status_up == "TRIGGERED" else None, reminder_id),
            )
            if res.rowcount == 0:
                return None
            return dict(conn.execute("SELECT * FROM reminders WHERE id = ?", (reminder_id,)).fetchone())

    # ------------------------------------------------------------------
    # Jan Aushadhi Refill Requests (Caregiver Approval Flow)
    # ------------------------------------------------------------------
    def create_refill_request(
        self,
        patient_id: str,
        pharmacy_name: str,
        items: List[Dict[str, Any]],
        caregiver_name: str = "",
        notes: str = "",
    ) -> Dict[str, Any]:
        if not self.get_patient(patient_id):
            raise ValueError(f"Unknown patient_id: {patient_id}")
        if not items:
            raise ValueError("At least one medication item is required for refill request")
        jan_total = round(sum(float(i.get("jan_aushadhi_price", 0.0)) for i in items), 2)
        retail_total = round(sum(float(i.get("retail_mrp", 0.0)) for i in items), 2)
        now = utc_now_iso()
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO refill_requests (
                    patient_id, pharmacy_name, items_json, jan_aushadhi_total,
                    retail_total, caregiver_name, caregiver_approved, status, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, 'PENDING_CAREGIVER_APPROVAL', ?, ?)
                """,
                (
                    patient_id,
                    clean_text(pharmacy_name, 160, "Jan Aushadhi Kendra"),
                    json.dumps(items),
                    jan_total,
                    retail_total,
                    clean_text(caregiver_name, 120, ""),
                    clean_text(notes, 240, ""),
                    now,
                ),
            )
            row = dict(conn.execute("SELECT * FROM refill_requests WHERE id = ?", (cur.lastrowid,)).fetchone())
        self.log_audit(patient_id, "REFILL_REQUESTED", f"Jan Aushadhi refill #{row['id']} awaiting caregiver approval")
        return row

    def approve_refill_request(self, refill_id: int, approved_by: str, approve: bool = True) -> Optional[Dict[str, Any]]:
        now = utc_now_iso()
        with self.connection() as conn:
            existing = conn.execute("SELECT * FROM refill_requests WHERE id = ?", (refill_id,)).fetchone()
            if not existing:
                return None
            new_status = "APPROVED_FOR_PHARMACY" if approve else "REJECTED_BY_CAREGIVER"
            conn.execute(
                """
                UPDATE refill_requests
                SET caregiver_approved=?, caregiver_name=?, approved_at=?, status=?
                WHERE id=?
                """,
                (1 if approve else 0, clean_text(approved_by, 120, "Caregiver"), now, new_status, refill_id),
            )
            if approve:
                # Replenish medication stock only after explicit caregiver approval
                items = json.loads(existing["items_json"])
                for item in items:
                    med_id = item.get("medication_id")
                    if med_id:
                        conn.execute(
                            "UPDATE medications SET tablets_remaining = pack_size, last_refill_date = ? WHERE id = ?",
                            (local_date_str(), med_id),
                        )
            updated = dict(conn.execute("SELECT * FROM refill_requests WHERE id = ?", (refill_id,)).fetchone())
        self.log_audit(existing["patient_id"], "REFILL_DECISION", f"Refill #{refill_id} -> {new_status} by {approved_by}")
        return updated

    def list_refill_requests(self, patient_id: str) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM refill_requests WHERE patient_id = ? ORDER BY id DESC",
                (patient_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["items"] = json.loads(d.pop("items_json", "[]"))
                out.append(d)
            return out

    # ------------------------------------------------------------------
    # Care Circle & Escalations
    # ------------------------------------------------------------------
    def list_care_circle(self, patient_id: str) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM care_circle WHERE patient_id = ? ORDER BY priority ASC, id ASC",
                (patient_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_care_contact(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        patient_id = clean_text(payload.get("patient_id"), 64, "amma_savithri")
        name = clean_text(payload.get("name"), 120)
        role = clean_text(payload.get("role"), 100, "Caregiver")
        phone = sanitize_phone(payload.get("phone"))
        if not name or len(re.sub(r"\D", "", phone)) < 8:
            raise ValueError("Valid contact name and phone number are required")
        priority = max(1, min(5, int(payload.get("priority", 2))))
        contact_id = payload.get("id")
        now = utc_now_iso()
        with self.connection() as conn:
            if contact_id:
                conn.execute(
                    "UPDATE care_circle SET name=?, role=?, phone=?, priority=? WHERE id=? AND patient_id=?",
                    (name, role, phone, priority, int(contact_id), patient_id),
                )
                row_id = int(contact_id)
            else:
                cur = conn.execute(
                    "INSERT INTO care_circle (patient_id, name, role, phone, priority, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (patient_id, name, role, phone, priority, now),
                )
                row_id = cur.lastrowid
            return dict(conn.execute("SELECT * FROM care_circle WHERE id = ?", (row_id,)).fetchone())

    def record_escalation(
        self,
        patient_id: str,
        tier: int,
        trigger_reason: str,
        mode: str,
        ambulance_status: str,
        location_source: str,
        latitude: Optional[float],
        longitude: Optional[float],
        caregiver_notified: bool,
        notes: str = "",
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO escalations (
                    patient_id, tier, trigger_reason, mode, ambulance_status,
                    location_source, latitude, longitude, caregiver_notified,
                    resolved, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    patient_id,
                    tier,
                    clean_text(trigger_reason, 240),
                    mode,
                    ambulance_status,
                    location_source,
                    latitude,
                    longitude,
                    1 if caregiver_notified else 0,
                    clean_text(notes, 300),
                    now,
                ),
            )
            row = dict(conn.execute("SELECT * FROM escalations WHERE id = ?", (cur.lastrowid,)).fetchone())
        self.log_audit(patient_id, f"ESCALATION_TIER_{tier}", f"{trigger_reason} ({ambulance_status})")
        return row

    def list_escalations(self, patient_id: str, limit: int = 30) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM escalations WHERE patient_id = ? ORDER BY id DESC LIMIT ?",
                (patient_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def resolve_escalation(self, escalation_id: int, notes: str = "") -> Optional[Dict[str, Any]]:
        with self.connection() as conn:
            res = conn.execute(
                "UPDATE escalations SET resolved = 1, notes = CASE WHEN ? != '' THEN ? ELSE notes END WHERE id = ?",
                (clean_text(notes, 240), clean_text(notes, 240), escalation_id),
            )
            if res.rowcount == 0:
                return None
            return dict(conn.execute("SELECT * FROM escalations WHERE id = ?", (escalation_id,)).fetchone())

    # ------------------------------------------------------------------
    # Voice Conversation Sessions (Stateful Multi-Turn Context)
    # ------------------------------------------------------------------
    def create_voice_session(self, patient_id: str, mode: str, language: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        sid = f"vs_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO voice_sessions (id, patient_id, mode, language, status, current_step, context_json, turns_json, started_at)
                VALUES (?, ?, ?, ?, 'ACTIVE', 'GREETING', ?, '[]', ?)
                """,
                (sid, patient_id, mode, language, json.dumps(context or {}), now),
            )
        return self.get_voice_session(sid)  # type: ignore

    def get_voice_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM voice_sessions WHERE id = ?", (session_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["context"] = json.loads(d.pop("context_json", "{}"))
            d["turns"] = json.loads(d.pop("turns_json", "[]"))
            return d

    def update_voice_session(
        self,
        session_id: str,
        current_step: Optional[str] = None,
        status: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        append_turn: Optional[Dict[str, Any]] = None,
        language: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        existing = self.get_voice_session(session_id)
        if not existing:
            return None
        turns = existing["turns"]
        if append_turn is not None:
            turns.append(append_turn)
        ctx = context if context is not None else existing["context"]
        new_step = current_step or existing["current_step"]
        new_status = status or existing["status"]
        new_lang = clean_text(language, 10, existing["language"]).lower() if language else existing["language"]
        ended_at = utc_now_iso() if new_status in ("COMPLETED", "ENDED", "ESCALATED", "EXPIRED") else existing["ended_at"]
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE voice_sessions
                SET language=?, current_step=?, status=?, context_json=?, turns_json=?, ended_at=?
                WHERE id=?
                """,
                (new_lang, new_step, new_status, json.dumps(ctx), json.dumps(turns), ended_at, session_id),
            )
        return self.get_voice_session(session_id)

    def list_active_voice_sessions(self, patient_id: str) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM voice_sessions WHERE patient_id = ? AND status = 'ACTIVE' ORDER BY started_at DESC LIMIT 10",
                (patient_id,),
            ).fetchall()
            out = []
            for row in rows:
                d = dict(row)
                d["context"] = json.loads(d.pop("context_json", "{}"))
                d["turns"] = json.loads(d.pop("turns_json", "[]"))
                out.append(d)
            return out

    # ------------------------------------------------------------------
    # DPDP Audit & Deletion Controls
    # ------------------------------------------------------------------
    def log_audit(self, patient_id: Optional[str], event_type: str, summary: str) -> None:
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO audit_events (patient_id, event_type, summary, created_at) VALUES (?, ?, ?, ?)",
                (patient_id, clean_text(event_type, 64), clean_text(summary, 300), utc_now_iso()),
            )

    def list_audit_events(self, patient_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            if patient_id:
                rows = conn.execute(
                    "SELECT * FROM audit_events WHERE patient_id = ? ORDER BY id DESC LIMIT ?",
                    (patient_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_events ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def delete_patient_telemetry_data(self, patient_id: str) -> Dict[str, int]:
        """DPDP Act Section 12 right to erasure for a specific patient's telemetry and logs."""
        if not self.get_patient(patient_id):
            raise ValueError(f"Unknown patient_id: {patient_id}")
        deleted = {}
        with self.connection() as conn:
            for tbl in ("adherence_logs", "voice_sessions", "escalations", "refill_requests", "audit_events"):
                res = conn.execute(f"DELETE FROM {tbl} WHERE patient_id = ?", (patient_id,))
                deleted[tbl] = res.rowcount
            conn.execute(
                "UPDATE patients SET consent_voice = 0, consent_telemetry = 0, consent_updated_at = ? WHERE id = ?",
                (utc_now_iso(), patient_id),
            )
        self.log_audit(patient_id, "DPDP_DATA_DELETED", f"Erased user telemetry records: {deleted}")
        return deleted

    def get_session_lock(self, session_id: str) -> threading.RLock:
        with _SESSION_LOCKS_GUARD:
            lock = _SESSION_LOCKS.get(session_id)
            if lock is None:
                lock = threading.RLock()
                _SESSION_LOCKS[session_id] = lock
            return lock

    def get_recent_voice_sessions(self, patient_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM voice_sessions WHERE patient_id = ? ORDER BY started_at DESC LIMIT ?",
                (patient_id, limit),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["context"] = json.loads(d.pop("context_json") or "{}")
            d["turns"] = json.loads(d.pop("turns_json") or "[]")
            out.append(d)
        return out

    def get_schedule_summary(
        self,
        patient_id: str,
        *,
        clock: Optional[Callable[[], datetime]] = None,
        now_override: Optional[datetime | str] = None,
    ) -> Dict[str, Any]:
        eff_clock = clock or self._clock
        with self.connection() as conn:
            patient = self.get_patient(patient_id)
            if not patient:
                raise ValueError(f"Unknown patient_id: {patient_id}")
            today = local_date_str(patient.get("timezone"), clock=eff_clock, now_override=now_override)
            meds = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM medications WHERE patient_id = ? AND active = 1 ORDER BY scheduled_time ASC, id ASC",
                    (patient_id,),
                ).fetchall()
            ]
            today_logs = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT medication_id, occurrence_key, scheduled_time, log_date, status, confirmation_method,
                           intent, hesitation_flagged, timestamp, latency_sec, acoustic_metrics_json
                    FROM adherence_logs
                    WHERE patient_id = ? AND log_date = ?
                    ORDER BY id DESC
                    """,
                    (patient_id, today),
                ).fetchall()
            ]
            sessions = self.get_recent_voice_sessions(patient_id, limit=5)
            latest_sess = sessions[0] if sessions else None
            l_ctx = (latest_sess or {}).get("context") or {}
            p_conf = l_ctx.get("pending_confirmation") or {}
            return evaluate_daily_schedule(
                patient,
                meds,
                today_logs,
                pending_confirmation_med_id=p_conf.get("medication_id"),
                pending_confirmation_reason=str(p_conf.get("reason") or ""),
                unable_med_id=l_ctx.get("unable_med_id") or l_ctx.get("med_id"),
                latest_session_failed_reason=str(l_ctx.get("failure_reason") or ""),
                clock=eff_clock,
                now_override=now_override,
            )

    def build_caregiver_followup_summary(
        self,
        patient_id: str,
        *,
        clock: Optional[Callable[[], datetime]] = None,
        now_override: Optional[datetime | str] = None,
    ) -> Dict[str, Any]:
        """Builds an explainable 6-state caregiver follow-up intelligence summary."""
        eff_clock = clock or self._clock
        with self.connection():
            patient = self.get_patient(patient_id) or {"id": patient_id, "timezone": DEFAULT_PATIENT_TIMEZONE}
            meds = self.list_medications(patient_id, clock=eff_clock, now_override=now_override)
            sessions = self.get_recent_voice_sessions(patient_id, limit=10)
            logs = self.list_adherence_logs(patient_id, limit=30)
            today = local_date_str(patient.get("timezone"), clock=eff_clock, now_override=now_override)

        today_logs_by_med: Dict[int, Dict[str, Any]] = {}
        for lg in logs:
            if lg.get("log_date") == today and lg.get("medication_id") is not None:
                mid = int(lg["medication_id"])
                if mid not in today_logs_by_med:
                    today_logs_by_med[mid] = lg

        latest_session = sessions[0] if sessions else None
        latest_ctx = (latest_session or {}).get("context") or {}
        pending_conf = latest_ctx.get("pending_confirmation") or {}
        pending_med_id = pending_conf.get("medication_id")

        incomplete_statuses = {"UNABLE_TO_COMPLETE", "SILENCE_TIMEOUT", "CANCELLED", "INCOMPLETE", "EXPIRED"}
        incomplete_sessions: List[Dict[str, Any]] = []
        last_success_at: Optional[str] = None
        for sess in sessions:
            sess_status = str(sess.get("status") or "")
            sess_step = str(sess.get("current_step") or "")
            sess_ctx = sess.get("context") or {}
            turns = sess.get("turns") or []
            if sess_status in incomplete_statuses or sess_step == "UNABLE_TO_COMPLETE":
                incomplete_sessions.append({
                    "session_id": sess["id"],
                    "status": sess_status,
                    "step": sess_step,
                    "started_at": sess.get("started_at"),
                    "ended_at": sess.get("ended_at"),
                    "reason": sess_ctx.get("failure_reason") or sess_ctx.get("last_quality_issue") or sess_step,
                })
            if last_success_at is None:
                for t in reversed(turns):
                    if t.get("intent") in ("CONFIRM_TAKEN", "DENY_OR_SKIPPED", "UNCERTAIN_RESPONSE", "CORRECT_PREVIOUS"):
                        last_success_at = t.get("timestamp") or sess.get("ended_at") or sess.get("started_at")
                        break
        for lg in logs:
            if last_success_at is None and lg.get("status") in ("TAKEN_CONFIRMED", "SKIPPED_OR_PENDING"):
                last_success_at = lg.get("timestamp")

        counts = {k: 0 for k in ADHERENCE_STATE_LABELS}
        buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ADHERENCE_STATE_LABELS}
        followup_reasons: List[str] = []

        for med in meds:
            mid = int(med["id"])
            lg = today_logs_by_med.get(mid)
            has_pending = bool(
                (pending_med_id is not None and int(pending_med_id) == mid)
                or (latest_session and latest_session.get("status") == "ACTIVE" and latest_ctx.get("med_states", {}).get(str(mid)) == "PENDING_CONFIRMATION")
            )
            state_code = map_adherence_state((lg or {}).get("status"), has_pending_confirmation=has_pending)
            # Surface failed/unable-to-complete session when medication is still not checked in
            if state_code == "NOT_YET_CHECKED_IN" and latest_session:
                l_status = str(latest_session.get("status") or "")
                l_step = str(latest_session.get("current_step") or "")
                target_mid = latest_ctx.get("unable_med_id") or latest_ctx.get("med_id")
                if (l_status in ("UNABLE_TO_COMPLETE", "SILENCE_TIMEOUT") or l_step == "UNABLE_TO_COMPLETE") and (
                    target_mid is None or int(target_mid) == mid
                ):
                    state_code = "UNABLE_TO_COMPLETE"

            reason = ""
            if lg:
                if lg.get("notes"):
                    reason = str(lg["notes"])
                elif lg.get("acoustic_metrics_json"):
                    try:
                        am = json.loads(lg["acoustic_metrics_json"] or "{}")
                        if isinstance(am, dict) and am.get("followup_reason"):
                            reason = str(am["followup_reason"])
                    except Exception:
                        pass
            if not reason and has_pending and pending_conf.get("reason"):
                reason = str(pending_conf["reason"])
            elif not reason and state_code == "UNABLE_TO_COMPLETE" and incomplete_sessions:
                reason = str(incomplete_sessions[0].get("reason") or "Check-in could not be completed")

            item = {
                "medication_id": mid,
                "occurrence_key": med.get("occurrence_key", ""),
                "name": f"{med['name']} {med.get('dosage', '')}".strip(),
                "slot": med.get("slot"),
                "scheduled_time": med.get("scheduled_time"),
                "schedule_status": med.get("schedule_status"),
                "schedule_status_label": med.get("schedule_status_label"),
                "state": state_code,
                "state_label": ADHERENCE_STATE_LABELS[state_code],
                "reason": reason,
                "tablets_remaining": med.get("tablets_remaining"),
                "low_stock": bool(med.get("low_stock")),
            }
            counts[state_code] += 1
            buckets[state_code].append(item)
            if reason and state_code in ("PENDING_CONFIRMATION", "UNCERTAIN", "UNABLE_TO_COMPLETE", "REPORTED_NOT_TAKEN"):
                tag = f"{item['name']} ({ADHERENCE_STATE_LABELS[state_code]}): {reason}"
                if tag not in followup_reasons:
                    followup_reasons.append(tag)

        return {
            "patient_id": patient_id,
            "date": today,
            "timezone": validate_timezone_name(patient.get("timezone")),
            "state_labels": ADHERENCE_STATE_LABELS,
            "counts": counts,
            "latest_checkin": {
                "session_id": latest_session["id"] if latest_session else None,
                "status": latest_session.get("status") if latest_session else "NONE",
                "current_step": latest_session.get("current_step") if latest_session else None,
                "language": latest_session.get("language") if latest_session else None,
                "started_at": latest_session.get("started_at") if latest_session else None,
                "ended_at": latest_session.get("ended_at") if latest_session else None,
                "failure_reason": latest_ctx.get("failure_reason"),
                "quality_issue": latest_ctx.get("last_quality_issue"),
            },
            "confirmed_items": buckets["CONFIRMED_TAKEN"],
            "reported_not_taken_items": buckets["REPORTED_NOT_TAKEN"],
            "uncertain_items": buckets["UNCERTAIN"],
            "unresolved_confirmations": buckets["PENDING_CONFIRMATION"],
            "unable_to_complete_items": buckets["UNABLE_TO_COMPLETE"],
            "not_yet_checked_in_items": buckets["NOT_YET_CHECKED_IN"],
            "followup_reasons": followup_reasons,
            "last_successful_interaction_at": last_success_at,
            "incomplete_or_failed_checkins": incomplete_sessions,
            "non_diagnostic_disclaimer": (
                "Caregiver follow-up statuses summarize logged voice/app check-ins and acoustic "
                "quality signals only; they never estimate clinical risk or replace medical evaluation."
            ),
        }

    def get_patient_overview_data(
        self,
        patient_id: str,
        *,
        clock: Optional[Callable[[], datetime]] = None,
        now_override: Optional[datetime | str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Fetches all overview collections + time-aware schedule inside ONE transaction."""
        eff_clock = clock or self._clock
        with self.connection():
            patient = self.get_patient(patient_id)
            if not patient:
                return None
            meds = self.list_medications(patient_id, clock=eff_clock, now_override=now_override)
            active_sessions = self.list_active_voice_sessions(patient_id)
            logs = self.list_adherence_logs(patient_id, limit=25)
            reminders = self.list_reminders(patient_id)
            refills = self.list_refill_requests(patient_id)
            care_circle = self.list_care_circle(patient_id)
            escalations = self.list_escalations(patient_id, limit=15)
            audits = self.list_audit_events(patient_id, limit=20)
            caregiver_followup = self.build_caregiver_followup_summary(
                patient_id,
                clock=eff_clock,
                now_override=now_override,
            )
            schedule_summary = self.get_schedule_summary(
                patient_id,
                clock=eff_clock,
                now_override=now_override,
            )
            return {
                "patient": patient,
                "medications": meds,
                "active_sessions": active_sessions,
                "adherence_logs": logs,
                "reminders": reminders,
                "refill_requests": refills,
                "care_circle": care_circle,
                "escalations": escalations,
                "audit_events": audits,
                "caregiver_followup": caregiver_followup,
                "schedule_summary": schedule_summary,
            }


import contextvars

_default_db: Optional[DatabaseManager] = None
_current_visitor_db: contextvars.ContextVar[Optional[DatabaseManager]] = contextvars.ContextVar("current_visitor_db", default=None)
_current_visitor_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("current_visitor_id", default=None)
_SESSION_LOCKS_GUARD = threading.Lock()
_SESSION_LOCKS: Dict[str, threading.RLock] = {}


def set_current_visitor_db(db: Optional[DatabaseManager], visitor_id: Optional[str] = None) -> None:
    _current_visitor_db.set(db)
    _current_visitor_id.set(visitor_id)


def get_current_visitor_id() -> Optional[str]:
    return _current_visitor_id.get()


def get_current_visitor_db() -> Optional[DatabaseManager]:
    return _current_visitor_db.get()


def get_db(db_path: Optional[str] = None) -> DatabaseManager:
    global _default_db
    if db_path is not None:
        return DatabaseManager(db_path=db_path)
    visitor_db = _current_visitor_db.get()
    if visitor_db is not None:
        return visitor_db
    from security.judge_demo import is_judge_demo_mode
    if is_judge_demo_mode():
        raise RuntimeError(
            "FAIL CLOSED: No active visitor database in Judge Demo mode. "
            "Direct access to private database is strictly prohibited."
        )
    if _default_db is None:
        _default_db = DatabaseManager()
    return _default_db
