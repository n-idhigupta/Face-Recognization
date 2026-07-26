"""
database.py — SQLite handler for Face Recognition Attendance System
"""

import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "attendance.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist."""
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS persons (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT    NOT NULL,
            roll_number TEXT    UNIQUE NOT NULL,
            created_at  TEXT    NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id   INTEGER NOT NULL,
            name        TEXT    NOT NULL,
            roll_number TEXT    NOT NULL,
            status      TEXT    NOT NULL DEFAULT 'Present',
            timestamp   TEXT    NOT NULL,
            date        TEXT    NOT NULL,
            FOREIGN KEY (person_id) REFERENCES persons(id)
        )
    """)

    conn.commit()
    conn.close()


# ── Person operations ──────────────────────────────────────────────────────────

def add_person(name: str, roll_number: str) -> int:
    """Insert a new person. Returns their new id."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO persons (name, roll_number, created_at) VALUES (?, ?, ?)",
        (name.strip(), roll_number.strip(), datetime.now().isoformat()),
    )
    conn.commit()
    person_id = cur.lastrowid
    conn.close()
    return person_id


def get_all_persons():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM persons ORDER BY name").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_person_by_id(person_id: int):
    conn = get_connection()
    row = conn.execute("SELECT * FROM persons WHERE id = ?", (person_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def delete_person(person_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM attendance WHERE person_id = ?", (person_id,))
    conn.execute("DELETE FROM persons WHERE id = ?", (person_id,))
    conn.commit()
    conn.close()


# ── Attendance operations ──────────────────────────────────────────────────────

def mark_attendance(person_id: int, name: str, roll_number: str, status: str = "Present") -> bool:
    """
    Mark attendance for today — only once per day per person.
    Stores name and roll_number directly in the attendance record.
    Returns True if a new record was inserted, False if already marked today.
    """
    today = datetime.now().strftime("%Y-%m-%d")
    conn = get_connection()
    existing = conn.execute(
        "SELECT id FROM attendance WHERE person_id = ? AND date = ?",
        (person_id, today),
    ).fetchone()

    if existing:
        conn.close()
        return False  # already marked

    conn.execute(
        """INSERT INTO attendance
           (person_id, name, roll_number, status, timestamp, date)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (person_id, name.strip(), roll_number.strip(), status,
         datetime.now().isoformat(), today),
    )
    conn.commit()
    conn.close()
    return True


def get_attendance(date: str = None):
    """
    Fetch attendance records for a given date (today if None).
    Returns name, roll_number and status stored directly in the attendance table.
    """
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")

    conn = get_connection()
    rows = conn.execute(
        """
        SELECT a.id, a.name, a.roll_number, a.status, a.timestamp, a.date
        FROM attendance a
        WHERE a.date = ?
        ORDER BY a.timestamp
        """,
        (date,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_attendance():
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT a.id, a.name, a.roll_number, a.status, a.timestamp, a.date
        FROM attendance a
        ORDER BY a.date DESC, a.timestamp DESC
        """
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
