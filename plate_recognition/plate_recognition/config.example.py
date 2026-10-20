# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""Nonsecret example for the supported demo. No filesystem work on import.

No copy to config.py is needed. Prefer the CLI's explicit --model/--source flags.
Replace these paths with trusted, licensed files you supply locally.
"""
from pathlib import Path
from plate_recognition.demo_settings import DemoSettings


def make_settings(model: Path, source: Path, output: Path) -> DemoSettings:
    return DemoSettings(model=model, source=source, output_dir=output,
                        kind="vehicle", confidence=0.25, image_size=640,
                        frame_scale=1.0, max_frames=30)
