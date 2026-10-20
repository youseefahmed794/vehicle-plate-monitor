# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""Integration checks for renamed paths and safe offline entry points."""
import hashlib
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
COMPONENT = REPOSITORY / "plate_recognition"
VIEWER = REPOSITORY / "intrusion_monitor" / "view_events.py"


def run_python(arguments, directory):
    env = os.environ.copy()
    env.update(PYTHONPATH=str(COMPONENT), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(
        [sys.executable, *arguments], cwd=directory, env=env,
        capture_output=True, text=True, timeout=20,
    )


@pytest.mark.parametrize("arguments", [
    ["-m", "plate_recognition", "--help"],
    [str(COMPONENT / "scripts" / "run_detection.py"), "--help"],
    [str(VIEWER), "--help"],
])
def test_help_works_from_another_directory(arguments, tmp_path):
    result = run_python(arguments, tmp_path)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
    assert not list(tmp_path.iterdir())


def test_database_utilities_do_not_load_inference_dependencies(tmp_path):
    result = run_python(["-c", """
import sys
from plate_recognition.utils import DatabaseManager
assert 'plate_recognition.config' not in sys.modules
assert not {'torch', 'ultralytics', 'paddleocr', 'cv2'} & set(sys.modules)
"""], tmp_path)
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.iterdir())


def test_safe_settings_do_not_load_legacy_configuration():
    import sys
    from plate_recognition.demo_settings import DemoSettings
    assert DemoSettings.__dataclass_fields__["output_dir"].default == Path("demo-output")
    assert "plate_recognition.config" not in sys.modules


def test_event_viewer_does_not_create_a_missing_database(tmp_path):
    database = tmp_path / "missing.db"
    result = run_python([str(VIEWER), "--db", str(database)], tmp_path)
    assert result.returncode == 2
    assert not database.exists()


def test_event_viewer_reads_without_changing_the_database(tmp_path):
    database = tmp_path / "events.db"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE intrusion_events (event TEXT)")
    connection.execute("INSERT INTO intrusion_events VALUES ('TEST_EVENT')")
    connection.commit()
    connection.close()
    original = hashlib.sha256(database.read_bytes()).digest()
    result = run_python([str(VIEWER), "--db", str(database)], tmp_path)
    assert result.returncode == 0, result.stderr
    assert "TEST_EVENT" in result.stdout
    assert hashlib.sha256(database.read_bytes()).digest() == original


def test_all_public_entry_points_have_explicit_inputs_and_safe_help(tmp_path):
    arguments = [
        ["-m", "plate_recognition", "--help"],
        [str(COMPONENT / "scripts/run_detection.py"), "--help"],
        [str(REPOSITORY / "intrusion_monitor/monitor.py"), "--help"],
    ]
    for command in arguments:
        result = run_python(command, tmp_path)
        assert result.returncode == 0, result.stderr
    result = run_python(["-m", "plate_recognition"], tmp_path)
    assert result.returncode == 2
    assert "--model" in result.stderr and "--source" in result.stderr
    assert not list(tmp_path.iterdir())


def test_legacy_monitor_import_does_not_load_integrations(tmp_path):
    program = f"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location('legacy_monitor', {str(REPOSITORY / 'intrusion_monitor/monitor.py')!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert not {{'config','requests','cv2','ultralytics','database'}} & set(sys.modules)
assert module.main([]) == 2
"""
    result = run_python(["-c", program], tmp_path)
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.iterdir())
