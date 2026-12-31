# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""Offline output-integrity tests; no real media, weights, network or OpenCV."""

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plate_recognition"))
from plate_recognition.demo import run_demo, verify_video
from plate_recognition.demo_settings import DemoSettings


def frame(width=4, height=2):
    return types.SimpleNamespace(shape=(height, width, 3), size=width * height * 3)


def capture(rate, frames):
    result = mock.Mock()
    result.isOpened.return_value = True
    result.get.return_value = rate
    result.read.side_effect = [(True, image) for image in frames] + [(False, None)]
    return result


def cv2_for(*captures):
    module = types.SimpleNamespace(CAP_PROP_FPS=1)
    module.VideoCapture = mock.Mock(side_effect=list(captures))
    return module


class OutputIntegrityTests(unittest.TestCase):
    def test_valid_output(self):
        cap = capture(30.0, [frame(), frame()])
        result = verify_video("unused.mp4", 2, (4, 2), 30.0, cv2_for(cap))
        self.assertEqual(result, {"decoded_frames": 2, "width": 4, "height": 2, "fps": 30.0})
        cap.release.assert_called_once()

    def test_invalid_saved_fps_is_rejected_before_decoding(self):
        for rate in (float("nan"), float("inf"), 0.0, -1.0):
            with self.subTest(rate=rate):
                cap = capture(rate, [frame()])
                with self.assertRaisesRegex(RuntimeError, "FPS metadata"):
                    verify_video("unused.mp4", 1, (4, 2), 30.0, cv2_for(cap))
                cap.read.assert_not_called()
                cap.release.assert_called_once()

    def test_invalid_expected_fps_rejected_before_open(self):
        for rate in (float("nan"), float("inf"), 0.0):
            with self.subTest(rate=rate):
                cv2 = cv2_for()
                with self.assertRaisesRegex(ValueError, "Expected output FPS"):
                    verify_video("unused.mp4", 1, (4, 2), rate, cv2)
                cv2.VideoCapture.assert_not_called()

    def test_empty_or_malformed_saved_frame_has_explicit_error(self):
        malformed = [None, types.SimpleNamespace(shape=(2, 4, 3), size=0),
                     types.SimpleNamespace(shape=(4,), size=4)]
        for image in malformed:
            with self.subTest(image=image):
                cap = capture(30.0, [image])
                with self.assertRaisesRegex(RuntimeError, "empty or malformed"):
                    verify_video("unused.mp4", 1, (4, 2), 30.0, cv2_for(cap))
                cap.release.assert_called_once()

    def test_existing_count_dimension_and_fps_checks_preserved(self):
        for cap, expected in [(capture(30.0, [frame()]), "frame count or FPS"),
                              (capture(30.0, [frame(width=6), frame()]), "dimensions"),
                              (capture(30.06, [frame(), frame()]), "frame count or FPS")]:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(RuntimeError, expected):
                    verify_video("unused.mp4", 2, (4, 2), 30.0, cv2_for(cap))
                cap.release.assert_called_once()
        close = capture(30.04, [frame(), frame()])
        verify_video("unused.mp4", 2, (4, 2), 30.0, cv2_for(close))
        close.release.assert_called_once()

    def test_run_demo_failed_summary_on_invalid_saved_fps(self):
        # This exercises ordinary offline video output/status using synthetic
        # decoder/writer/model doubles only. No real detector, OCR or guard
        # implementation is exercised in this test.
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source, model = base / "input.mp4", base / "local.pt"
            source.write_bytes(b"dummy")
            model.write_bytes(b"dummy")
            out = base / "output"
            settings = DemoSettings(model=model, source=source, output_dir=out, kind="vehicle")
            input_cap = capture(30.0, [frame()])
            saved_cap = capture(float("nan"), [frame()])
            cv2 = cv2_for(input_cap, saved_cap)
            writer = mock.Mock()
            writer.isOpened.return_value = True
            cv2.VideoWriter = mock.Mock(return_value=writer)
            cv2.VideoWriter_fourcc = mock.Mock(return_value=0)
            fake_model = mock.Mock()
            fake_model.predict.return_value = [types.SimpleNamespace(boxes=None)]
            offline = types.ModuleType("plate_recognition.offline")
            offline.enable_offline = lambda path: path.mkdir()
            with mock.patch.dict(sys.modules, {"plate_recognition.offline": offline}):
                with self.assertRaisesRegex(RuntimeError, "FPS metadata"):
                    run_demo(settings, model_factory=lambda *a, **kw: fake_model, cv2_module=cv2)
            summaries = list(out.glob("run-*/summary.json"))
            self.assertEqual(len(summaries), 1)
            text = summaries[0].read_text()
            summary = json.loads(text)
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["error_type"], "RuntimeError")
            self.assertEqual(summary["processed_frames"], 1)
            self.assertNotIn("output_verification", summary)
            self.assertNotIn("NaN", text)
            input_cap.release.assert_called_once()
            saved_cap.release.assert_called_once()
            writer.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
