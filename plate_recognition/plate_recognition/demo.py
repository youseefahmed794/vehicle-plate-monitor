# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""Local image/video detection only: no legacy configuration, OCR, DB or alerts."""
import argparse
from collections import Counter
import importlib.metadata
import json
import math
from pathlib import Path
import time
import uuid

from .demo_settings import DemoSettings

VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO car, motorcycle, bus, truck


def verify_video(path, expected_frames, expected_size, expected_fps, cv2):
    """Decode every saved frame, rather than trusting the writer metadata."""
    if not math.isfinite(expected_fps) or expected_fps <= 0:
        raise ValueError("Expected output FPS must be finite and positive.")
    capture = cv2.VideoCapture(str(path))
    count = 0
    try:
        if not capture.isOpened():
            raise RuntimeError("Saved output could not be opened.")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        # NaN would otherwise evade a numeric tolerance check and enter summary JSON.
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("Saved output FPS metadata must be finite and positive.")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame is None or not getattr(frame, "size", 0) or len(getattr(frame, "shape", ())) < 2:
                raise RuntimeError("Saved output contains an empty or malformed frame.")
            if (frame.shape[1], frame.shape[0]) != tuple(expected_size):
                raise RuntimeError("Saved output dimensions do not match processed frames.")
            count += 1
        if count != expected_frames or abs(fps - expected_fps) > 0.05:
            raise RuntimeError("Saved output frame count or FPS does not match input processing.")
        return {"decoded_frames": count, "width": expected_size[0], "height": expected_size[1], "fps": fps}
    finally:
        capture.release()


def run_demo(settings, *, model_factory=None, cv2_module=None):
    """Run one independent clip/image. Optional factories are for unit tests only."""
    settings.validate()
    # Runtime restrictions are installed by main; callers must use the same
    # process-scoped guard. There are no model/input downloads or notifications.
    from .offline import enable_offline
    enable_offline(settings.output_dir)
    if cv2_module is None:
        import cv2 as cv2_module
    cv2 = cv2_module
    if model_factory is None:
        from ultralytics import YOLO
        model_factory = YOLO
    run_dir = settings.output_dir.resolve() / ("run-" + uuid.uuid4().hex)
    run_dir.mkdir()
    started = time.monotonic()
    capture = writer = None
    counts = Counter()
    frames = 0
    kind = "image" if settings.source.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} else "video"
    report = {"status": "running", "input_type": kind, "kind": settings.kind, "ocr": "not run",
              "notifications": "disabled", "database": "disabled", "network": "disabled",
              "confidence": settings.confidence, "image_size": settings.image_size,
              "frame_scale": settings.frame_scale, "device": "cpu"}
    try:
        # A new predictor per input prevents tracker/cache state carrying over.
        model = model_factory(str(settings.model.resolve()), task="detect")
        if kind == "video":
            capture = cv2.VideoCapture(str(settings.source.resolve()))
            if not capture.isOpened():
                raise RuntimeError("Input video could not be decoded.")
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("Video FPS is invalid; refusing to invent an output rate.")
        else:
            fps = None
        size = None
        while settings.max_frames is None or frames < settings.max_frames:
            if kind == "video":
                ok, image = capture.read()
                if not ok:
                    break
            else:
                if frames:
                    break
                image = cv2.imread(str(settings.source.resolve()))
                if image is None:
                    raise RuntimeError("Input image could not be decoded.")
            if settings.frame_scale != 1:
                image = cv2.resize(image, None, fx=settings.frame_scale, fy=settings.frame_scale)
            # mp4v requires even dimensions. Explicitly resize before detection
            # and writing, so saved dimensions match the actual processed image.
            if kind == "video":
                height, width = image.shape[:2]
                even = (width - width % 2, height - height % 2)
                if min(even) < 2:
                    raise ValueError("Video dimensions are too small.")
                if even != (width, height):
                    image = cv2.resize(image, even)
            current_size = (image.shape[1], image.shape[0])
            if size is None:
                size = current_size
                if kind == "video":
                    writer = cv2.VideoWriter(str(run_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                    if not writer.isOpened():
                        raise RuntimeError("Video encoder could not be opened.")
            elif size != current_size:
                raise RuntimeError("Input frame dimensions changed mid-video.")
            predictions = model.predict(source=image, device="cpu", imgsz=settings.image_size,
                                        conf=settings.confidence, save=False, show=False, verbose=False,
                                        classes=VEHICLE_CLASSES if settings.kind == "vehicle" else None)
            boxes = predictions[0].boxes
            if boxes is not None:
                for box, cls in zip(boxes.xyxy.tolist(), boxes.cls.tolist()):
                    counts[int(cls)] += 1
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 0), 2)
            if writer is not None:
                writer.write(image)
            elif not cv2.imwrite(str(run_dir / "annotated.png"), image):
                raise RuntimeError("Image encoder failed.")
            frames += 1
        if not frames:
            raise RuntimeError("No input frames decoded.")
        if writer is not None:
            writer.release()
            writer = None
            report["output_verification"] = verify_video(run_dir / "annotated.mp4", frames, size, fps, cv2)
        else:
            decoded = cv2.imread(str(run_dir / "annotated.png"))
            if decoded is None or (decoded.shape[1], decoded.shape[0]) != size:
                raise RuntimeError("Saved image could not be decoded at the expected size.")
            report["output_verification"] = {"decoded_images": 1, "width": size[0], "height": size[1]}
        report["status"] = "completed"
    except BaseException as error:
        report.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        report.update(processed_frames=frames, detection_count=sum(counts.values()),
                      class_id_counts=dict(counts), elapsed_seconds=round(time.monotonic() - started, 3))
        report["versions"] = {}
        for name in ("torch", "torchvision", "ultralytics", "numpy", "opencv-python"):
            try:
                report["versions"][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                report["versions"][name] = "not installed"
        (run_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return run_dir, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
        epilog="Copyright (C) 2026 youseefahmed794. AGPL-3.0-only; no warranty. "
               "License and source: https://github.com/youseefahmed794/vehicle-plate-monitor")
    from . import __version__
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--model", required=True, type=Path, help="Existing trusted local .pt file")
    parser.add_argument("--source", required=True, type=Path, help="Existing local image/video; no cameras or URLs")
    parser.add_argument("--output-dir", type=Path, default=Path("demo-output"))
    parser.add_argument("--kind", choices=["vehicle", "plate"], default="vehicle")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--frame-scale", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int)
    arguments = parser.parse_args(argv)
    try:
        directory, report = run_demo(DemoSettings(**vars(arguments)))
    except Exception as error:
        # Do not echo input paths, model metadata or OCR text to public logs.
        print(f"Demo failed ({type(error).__name__}). Check local inputs, settings and dependencies.")
        return 2
    print(json.dumps({"output": str(directory), **report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
