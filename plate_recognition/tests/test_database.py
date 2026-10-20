# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""Exercise SQLite event storage using temporary databases only."""
import sqlite3
import pytest
from plate_recognition.utils.database import DatabaseManager


@pytest.fixture
def database(tmp_path):
    manager = DatabaseManager(tmp_path / "events.db")
    yield manager
    manager.conn.close()


def test_detection_is_persisted(database):
    database.log_detection(999, "car", "TEST123", 0.99, "test_image.jpg")
    row = database.conn.execute("SELECT * FROM detections").fetchone()
    assert (row["track_id"], row["plate_text"], row["confidence"]) == (999, "TEST123", 0.99)
    assert row["vehicle_type"] == "car"
    assert row["image_path"] == "test_image.jpg"


def test_entry_exit_fields_are_persisted(database):
    database.log_parking_event("TEST123", "car", "IN", in_time="2026-01-01T12:00:00", vehicle_track_id=7)
    database.log_parking_event(
        "TEST123", "car", "OUT", in_time="2026-01-01T12:00:00",
        out_time="2026-01-01T12:05:00", duration_sec=300, vehicle_track_id=7,
    )
    rows = database.conn.execute("SELECT * FROM parking_events ORDER BY id").fetchall()
    assert [row["direction"] for row in rows] == ["IN", "OUT"]
    assert rows[1]["duration_sec"] == 300
    assert rows[1]["vehicle_track_id"] == 7
    assert rows[1]["out_time"] == "2026-01-01T12:05:00"


def test_late_plate_update_only_changes_pending_matches(database):
    database.log_parking_event(None, "car", "IN", vehicle_track_id=7)
    database.log_parking_event("EXISTING", "car", "OUT", vehicle_track_id=7)
    database.log_parking_event(None, "bus", "IN", vehicle_track_id=8)
    database.update_parking_plate(7, "TEST123")
    rows = database.conn.execute("SELECT plate_text FROM parking_events ORDER BY id").fetchall()
    assert [row[0] for row in rows] == ["TEST123", "EXISTING", None]


def test_legacy_parking_schema_is_migrated_without_losing_rows(tmp_path):
    path = tmp_path / "legacy.db"
    connection = sqlite3.connect(path)
    connection.execute("""CREATE TABLE parking_events (
        id INTEGER PRIMARY KEY, plate_text TEXT, vehicle_type TEXT,
        direction TEXT, in_time DATETIME, out_time DATETIME,
        duration_sec INTEGER, timestamp DATETIME
    )""")
    connection.execute("INSERT INTO parking_events (id, plate_text) VALUES (1, 'KEEP123')")
    connection.commit()
    connection.close()
    manager = DatabaseManager(path)
    try:
        columns = {row[1] for row in manager.conn.execute("PRAGMA table_info(parking_events)")}
        assert "vehicle_track_id" in columns
        assert manager.conn.execute("SELECT plate_text FROM parking_events WHERE id=1").fetchone()[0] == "KEEP123"
    finally:
        manager.conn.close()
