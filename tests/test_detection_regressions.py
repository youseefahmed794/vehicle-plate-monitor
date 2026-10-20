# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""Behavioral regression tests; fake detections do not establish inference accuracy."""
from datetime import datetime, timedelta
from pathlib import Path
import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from plate_recognition.crossing import crossing_transition
from plate_recognition.demo_settings import DemoSettings
from plate_recognition.utils.database import DatabaseManager


def test_crossing_can_enter_exit_and_reenter_without_neutral_jitter():
    side = None
    events = []
    for center in [30, 48, 51, 70, 71, 50, 49, 30, 29, 70]:
        side, event = crossing_transition(side, center, 50, 5)
        if event:
            events.append(event)
    assert events == ["IN", "OUT", "IN"]


@pytest.fixture
def detector(tmp_path):
    from plate_recognition.core.detector import LicensePlateDetector
    instance = LicensePlateDetector.__new__(LicensePlateDetector)
    instance.settings = SimpleNamespace(OCR_RESULTS_DIR=tmp_path, OUTPUT_DIR=tmp_path,
        DEFAULT_CONF_THRESHOLD=0.25, VIDEO_EXTENSION=".mp4", VIDEO_CODEC="mp4v")
    instance.model = SimpleNamespace(predictor=object())
    instance.vehicle_model = SimpleNamespace(predictor=object())
    instance.db = DatabaseManager(tmp_path / "temporary.db")
    instance.ocr_thread = None
    instance.ocr_running = False
    instance.ocr_processor = None
    instance._ocr_lock = threading.RLock()
    instance._reset_session()
    yield instance
    instance.close()
    instance.db.conn.close()


def test_real_crossing_method_allows_return_and_suppresses_duplicates(detector):
    detector.LINE_Y, detector.MARGIN = 50, 5
    for y in [20, 80, 80, 50, 20, 20]:
        detector._check_vehicle_crossing(7, y, "car")
    assert (detector.count_in, detector.count_out) == (1, 1)
    rows = detector.db.conn.execute("SELECT direction FROM parking_events ORDER BY id").fetchall()
    assert [r[0] for r in rows] == ["IN", "OUT"]
    assert detector.plate_sessions == {}


def test_out_closes_session_and_preserves_zero_duration(detector):
    now = datetime(2026, 1, 1, 12)
    detector._commit_crossing(4, None, "car", "IN", now)
    detector._commit_crossing(4, None, "car", "OUT", now)
    row = detector.db.conn.execute("SELECT * FROM parking_events WHERE direction='OUT'").fetchone()
    assert row["duration_sec"] == 0
    assert row["in_time"] == row["out_time"] == now.isoformat()
    assert ",0\n" in detector.parking_csv_path.read_text()


def test_late_plate_update_cannot_change_another_clip(detector):
    detector.db.session_id = "clip-a"
    detector.db.log_parking_event(None, "car", "IN", vehicle_track_id=1)
    detector.db.session_id = "clip-b"
    detector.db.log_parking_event(None, "car", "IN", vehicle_track_id=1)
    detector.db.update_parking_plate(1, "TEST")
    rows = detector.db.conn.execute("SELECT plate_text FROM parking_events ORDER BY id").fetchall()
    assert [r[0] for r in rows] == [None, "TEST"]


def test_reset_clears_geometry_identity_cache_queue_and_trackers(detector):
    old_csv, old_session = detector.parking_csv_path, detector.db.session_id
    detector.track_last_side[1] = "BELOW"
    detector.finalized_track_ids.add(1)
    detector.vehicle_to_plate[1] = "TEST"
    detector.LINE_Y = 123
    detector.frame_count = detector.count_in = 9
    detector._last_vehicles = [{"id": 1}]
    detector.ocr_queue.put((1, None, "car"))
    detector._reset_session()
    assert detector.track_last_side == detector.vehicle_to_plate == {}
    assert not detector.finalized_track_ids and detector.LINE_Y is None
    assert detector.frame_count == detector.count_in == 0
    assert detector._last_vehicles == [] and detector.ocr_queue.empty()
    assert detector.model.predictor is detector.vehicle_model.predictor is None
    assert detector.parking_csv_path != old_csv and old_csv.exists()
    assert detector.db.session_id != old_session


class FakeCapture:
    def __init__(self):
        self.left = 3
        self.released = False

    def isOpened(self): return True
    def get(self, prop):
        import cv2
        return 29.97 if prop == cv2.CAP_PROP_FPS else 3
    def read(self):
        self.left -= 1
        return (True, np.zeros((100, 160, 3), dtype=np.uint8)) if self.left >= 0 else (False, None)
    def release(self): self.released = True


@pytest.mark.parametrize("fail", [False, True])
def test_writer_matches_processed_size_and_resources_release(detector, monkeypatch, fail):
    import plate_recognition.core.detector as module
    capture = FakeCapture()
    written = []
    writer = SimpleNamespace(isOpened=lambda: True, write=lambda frame: written.append(frame.shape),
                             release=lambda: written.append("released"))
    monkeypatch.setattr(module.cv2, "VideoCapture", lambda _: capture)
    created = []
    monkeypatch.setattr(module.VideoUtils, "get_video_writer",
        lambda path, fps, w, h, codec: created.append((fps, w, h)) or writer)
    calls = []
    def process(frame, *args):
        calls.append(1)
        if fail and len(calls) == 2:
            raise RuntimeError("intentional processing failure")
        return frame[::2, ::2], 0
    monkeypatch.setattr(detector, "_process_single_frame", process)
    if fail:
        with pytest.raises(RuntimeError, match="intentional"):
            detector.process_video("fixture.mp4")
    else:
        detector.process_video("fixture.mp4")
    assert created == [(29.97, 80, 50)]
    assert all(shape == (50, 80, 3) for shape in written[:-1])
    assert written[-1] == "released" and capture.released


def test_ocr_worker_acknowledges_errors_and_joins(detector):
    class BrokenOCR:
        def process_image_from_array(self, _): raise ValueError("fixture failure")
    detector.ocr_processor = BrokenOCR()
    detector.ocr_queue.put((2, None, "car"))
    detector._start_worker()
    thread = detector.ocr_thread
    detector.close()
    assert not thread.is_alive() and detector.ocr_queue.unfinished_tasks == 0
    assert detector.ocr_errors == ["ValueError"]


def test_ocr_requires_local_assets_before_importing_optional_dependency():
    import sys
    from plate_recognition.core.ocr_processor import PlateOCRProcessor
    with pytest.raises(ValueError, match="automatic downloads are disabled"):
        PlateOCRProcessor()
    assert "paddleocr" not in sys.modules


def test_demo_settings_reject_missing_or_unsafe_inputs(tmp_path):
    from plate_recognition.demo_settings import DemoSettings
    with pytest.raises(ValueError, match="existing local"):
        DemoSettings(tmp_path / "missing.pt", tmp_path / "missing.mp4").validate()
    model, image = tmp_path / "m.pt", tmp_path / "i.png"
    model.touch(); image.touch()
    with pytest.raises(ValueError, match="separate"):
        DemoSettings(model, image, tmp_path).validate()


def test_import_and_help_do_not_load_config_models_or_notifications(tmp_path):
    import os, subprocess, sys
    component = Path(__file__).resolve().parents[1] / "plate_recognition"
    env = dict(os.environ, PYTHONPATH=str(component), PYTHONDONTWRITEBYTECODE="1")
    program = """
import sys
import plate_recognition.demo
import plate_recognition.core
assert not {'plate_recognition.config','ultralytics','torch','cv2','paddleocr','requests'} & set(sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", program], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    result = subprocess.run([sys.executable, "-m", "plate_recognition.demo", "--help"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0 and "--source" in result.stdout
    assert not list(tmp_path.iterdir())


def test_offline_guard_blocks_network_database_installer_and_outside_writes(tmp_path):
    import os, subprocess, sys
    component = Path(__file__).resolve().parents[1] / "plate_recognition"
    env = dict(os.environ, PYTHONPATH=str(component), PYTHONDONTWRITEBYTECODE="1")
    program = """
from pathlib import Path
import socket, sqlite3, subprocess, sys
from plate_recognition.offline import enable_offline
root = Path(sys.argv[1])
enable_offline(root)
operations = [lambda: socket.socket(), lambda: sqlite3.connect(':memory:'),
              lambda: subprocess.run(['/usr/bin/true']),
              lambda: (root.parent / 'forbidden').write_text('no')]
for operation in operations:
    try: operation()
    except PermissionError: pass
    else: raise AssertionError('restriction did not apply')
(root / 'allowed.txt').write_text('ok')
"""
    result = subprocess.run([sys.executable, "-c", program, str(tmp_path / "output")], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "output/allowed.txt").read_text() == "ok"
    assert not (tmp_path / "forbidden").exists()


def test_processing_failure_is_not_reported_as_success(detector):
    import numpy as np
    # A malformed processing scale must reach process_video's cleanup handler.
    detector.FRAME_SCALE = -1
    import cv2
    with pytest.raises(cv2.error):
        detector._process_single_frame(np.zeros((20, 20, 3), dtype=np.uint8), 0.25)


def test_experimental_detector_rejects_implicit_configuration():
    from plate_recognition.core.detector import LicensePlateDetector
    with pytest.raises(ValueError, match="Explicit nonsecret settings"):
        LicensePlateDetector()


def test_experimental_detector_rejects_missing_weights_before_loading(tmp_path):
    from plate_recognition.core.detector import LicensePlateDetector
    settings = SimpleNamespace(MODEL_PATH=tmp_path / 'missing.pt', MODELS_DIR=tmp_path)
    with pytest.raises(ValueError, match="automatic downloads are disabled"):
        LicensePlateDetector(settings=settings, enable_ocr=False)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('kind', ['image', 'video'])
def test_demo_synthetic_inputs_and_actual_saved_media(tmp_path, kind):
    """Exercise the real CLI lifecycle/codec path with a deterministic fake model."""
    import os, subprocess, sys
    component = Path(__file__).resolve().parents[1] / "plate_recognition"
    env = dict(os.environ, PYTHONPATH=str(component), PYTHONDONTWRITEBYTECODE='1')
    program = """
from pathlib import Path
from types import SimpleNamespace
import json, sys
import cv2, numpy as np
from plate_recognition.demo import run_demo
from plate_recognition.demo_settings import DemoSettings
root = Path(sys.argv[1]); kind = sys.argv[2]
model = root / 'trusted-test-placeholder.pt'; model.touch()
frame = np.zeros((48, 64, 3), dtype=np.uint8)
if kind == 'image':
    source = root / 'synthetic.png'; assert cv2.imwrite(str(source), frame)
else:
    source = root / 'synthetic.mp4'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 29.97, (64, 48))
    assert writer.isOpened()
    for _ in range(3): writer.write(frame)
    writer.release()
class Model:
    def __init__(self, *args, **kwargs): pass
    def predict(self, **kwargs):
        boxes = SimpleNamespace(xyxy=np.array([[2, 2, 20, 20]]), cls=np.array([2]))
        return [SimpleNamespace(boxes=boxes)]
output, report = run_demo(DemoSettings(model, source, root/'results'), model_factory=Model)
assert report['status'] == 'completed'
assert report['processed_frames'] == (1 if kind == 'image' else 3)
assert report['detection_count'] == report['processed_frames']
assert report['output_verification']['width'] == 64
assert json.loads((output/'summary.json').read_text())['status'] == 'completed'
assert not list(root.rglob('*.db'))
"""
    result = subprocess.run([sys.executable, '-c', program, str(tmp_path), kind], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
