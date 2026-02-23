"""
HealthAI Database Module
SQLite database with secure schema for patients, doctors, predictions, reports.
"""

import sqlite3
import os
import hashlib
import secrets
from datetime import datetime # type: ignore

DB_PATH = os.path.join(os.path.dirname(__file__), "healthai.db")


def get_db():
    """Get database connection."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def hash_password(password: str, salt: str = None) -> tuple[str, str]: # type: ignore
    """Hash password with salt using SHA-256."""
    if salt is None: # type: ignore
        salt = secrets.token_hex(32)
    hashed = hashlib.pbkdf2_hmac(
        'sha256',
        password.encode('utf-8'),
        salt.encode('utf-8'),
        iterations=100000
    )
    return hashed.hex(), salt


def verify_password(password: str, stored_hash: str, salt: str) -> bool:
    """Verify password against stored hash."""
    computed_hash, _ = hash_password(password, salt)
    return secrets.compare_digest(computed_hash, stored_hash)


def init_db():
    """Initialize database with all required tables."""
    conn = get_db()
    cursor = conn.cursor()

    # Users table (patients and doctors)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('patient', 'doctor')),
            full_name TEXT NOT NULL,
            phone TEXT,
            date_of_birth TEXT,
            gender TEXT,
            license_number TEXT,  -- for doctors
            specialization TEXT,  -- for doctors
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            last_login TEXT,
            is_active INTEGER NOT NULL DEFAULT 1
        )
    """)

    # Predictions table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            report_id TEXT UNIQUE NOT NULL,
            raw_symptoms TEXT NOT NULL,
            extracted_symptoms TEXT NOT NULL,
            top_disease TEXT NOT NULL,
            top_confidence REAL NOT NULL,
            all_predictions TEXT NOT NULL,  -- JSON string
            severity TEXT NOT NULL,
            emergency_alert INTEGER NOT NULL DEFAULT 0,
            precautions TEXT NOT NULL,  -- JSON string
            doctor_id INTEGER,
            doctor_notes TEXT,
            doctor_status TEXT CHECK(doctor_status IN ('pending', 'confirmed', 'rejected')),
            pdf_path TEXT,
            email_sent INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (patient_id) REFERENCES users(id),
            FOREIGN KEY (doctor_id) REFERENCES users(id)
        )
    """)

    # Sessions table (simple token-based auth)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            token TEXT UNIQUE NOT NULL,
            expires_at TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    # Doctor-patient relationships
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS doctor_patients (
            doctor_id INTEGER NOT NULL,
            patient_id INTEGER NOT NULL,
            assigned_at TEXT NOT NULL DEFAULT (datetime('now')),
            PRIMARY KEY (doctor_id, patient_id),
            FOREIGN KEY (doctor_id) REFERENCES users(id),
            FOREIGN KEY (patient_id) REFERENCES users(id)
        )
    """)

    conn.commit()
    conn.close()
    print("  Database initialized successfully")


def seed_demo_data():
    """Seed demo users for testing."""
    conn = get_db()
    cursor = conn.cursor()

    # Check if already seeded
    existing = cursor.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if existing > 0:
        conn.close()
        return

    # Demo patient
    pw_hash, salt = hash_password("patient123")
    cursor.execute("""
        INSERT INTO users (email, password_hash, salt, role, full_name, phone, date_of_birth, gender)
        VALUES (?, ?, ?, 'patient', 'John Doe', '9876543210', '1990-05-15', 'Male')
    """, ("patient@demo.com", pw_hash, salt))

    # Demo doctor
    pw_hash2, salt2 = hash_password("doctor123")
    cursor.execute("""
        INSERT INTO users (email, password_hash, salt, role, full_name, phone, license_number, specialization)
        VALUES (?, ?, ?, 'doctor', 'Dr. Sarah Smith', '9123456789', 'MCI-2019-12345', 'General Medicine')
    """, ("doctor@demo.com", pw_hash2, salt2))

    conn.commit()
    conn.close()
    print("  Demo data seeded (patient@demo.com / patient123, doctor@demo.com / doctor123)")


if __name__ == "__main__":
    init_db()
    seed_demo_data()
