# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
import sqlite3
from datetime import datetime
from pathlib import Path

class DatabaseManager:
    def __init__(self, db_path):
        Path(db_path).parent.mkdir(exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.cursor = self.conn.cursor()
        self._create_tables()

    def _create_tables(self):
        # Create table with new schema if it doesn't exist
        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS intrusion_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER,
            path TEXT,
            event TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """)
        
        # Migration: Check if we need to add columns to an existing older table
        self.cursor.execute("PRAGMA table_info(intrusion_events)")
        existing_columns = [column[1] for column in self.cursor.fetchall()]
        
        if "person_id" not in existing_columns:
            print("🗄️ Migrating database: Adding 'person_id' column...")
            self.cursor.execute("ALTER TABLE intrusion_events ADD COLUMN person_id INTEGER")
            
        if "path" not in existing_columns:
            print("🗄️ Migrating database: Adding 'path' column...")
            self.cursor.execute("ALTER TABLE intrusion_events ADD COLUMN path TEXT")

        self.conn.commit()

    def log_event(self, person_id, path, event="PERSON_ENTRY"):
        self.cursor.execute(
            "INSERT INTO intrusion_events (person_id, path, event) VALUES (?, ?, ?)",
            (person_id, path, event)
        )
        self.conn.commit()

    def get_person_id_by_path(self, path):
        """Retrieves the person_id associated with a specific file path."""
        self.cursor.execute("SELECT person_id FROM intrusion_events WHERE path = ?", (path,))
        result = self.cursor.fetchone()
        return result[0] if result else None

    def close(self):
        if self.conn:
            self.conn.close()
