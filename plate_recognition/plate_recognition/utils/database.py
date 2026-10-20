# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
import sqlite3
from pathlib import Path
from datetime import datetime


class DatabaseManager:
    def __init__(self, db_path: Path, session_id=None):
        self.session_id = session_id
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        cur = self.conn.cursor()

        # -------------------------------
        # Plate detections
        # -------------------------------
        cur.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            track_id INTEGER,
            vehicle_type TEXT,
            plate_text TEXT,
            confidence REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            image_path TEXT
        )
        """)

        # -------------------------------
        # Parking events (IN / OUT)
        # -------------------------------
        cur.execute("""
        CREATE TABLE IF NOT EXISTS parking_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_track_id INTEGER,
            plate_text TEXT,
            vehicle_type TEXT,
            direction TEXT,
            in_time DATETIME,
            out_time DATETIME,
            duration_sec INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """)

        self.conn.commit()
        self._migrate_tables()
        for table in ("detections", "parking_events"):
            columns = {row[1] for row in self.conn.execute(f"PRAGMA table_info({table})")}
            if "session_id" not in columns:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN session_id TEXT")
        self.conn.commit()

    def _migrate_tables(self):
        """Add missing columns to existing tables (schema migration)"""
        cur = self.conn.cursor()
        
        # Check if vehicle_track_id column exists in parking_events
        cur.execute("PRAGMA table_info(parking_events)")
        columns = [col[1] for col in cur.fetchall()]
        
        if 'vehicle_track_id' not in columns:
            print("🔄 Migrating database: Adding vehicle_track_id column...")
            cur.execute("ALTER TABLE parking_events ADD COLUMN vehicle_track_id INTEGER")
            self.conn.commit()
            print("✅ Database migration complete")

    # --------------------------------
    # LOGGING METHODS
    # --------------------------------
    def log_detection(self, track_id, vehicle_type, plate_text, confidence, image_path):
        cur = self.conn.cursor()
        cur.execute("""
        INSERT INTO detections (
            track_id, vehicle_type, plate_text, confidence, image_path, session_id
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """, (
            track_id,
            vehicle_type,
            plate_text,
            confidence,
            image_path,
            self.session_id
        ))
        self.conn.commit()

    def log_parking_event(
        self,
        plate_text,
        vehicle_type,
        direction,
        in_time=None,
        out_time=None,
        duration_sec=None,
        vehicle_track_id=None
    ):
        cur = self.conn.cursor()
        cur.execute("""
        INSERT INTO parking_events (
            vehicle_track_id,
            plate_text,
            vehicle_type,
            direction,
            in_time,
            out_time,
            duration_sec,
            session_id
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            vehicle_track_id,
            plate_text,
            vehicle_type,
            direction,
            in_time,
            out_time,
            duration_sec,
            self.session_id
        ))
        self.conn.commit()

    def update_parking_plate(self, vehicle_track_id, plate_text):
        """Update plate text for an existing crossing by vehicle track ID"""
        cur = self.conn.cursor()
        cur.execute("""
        UPDATE parking_events 
        SET plate_text = ?
        WHERE vehicle_track_id = ? AND (plate_text IS NULL OR plate_text = '')
          AND (session_id = ? OR ? IS NULL)
        """, (plate_text, vehicle_track_id, self.session_id, self.session_id))
        self.conn.commit()
