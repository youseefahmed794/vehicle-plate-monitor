# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""Fresh nonsecret settings. This module never imports legacy configuration."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DemoSettings:
    model: Path
    source: Path
    output_dir: Path = Path("demo-output")
    kind: str = "vehicle"
    confidence: float = 0.25
    image_size: int = 640
    frame_scale: float = 1.0
    max_frames: int | None = None

    def validate(self):
        for path in (self.model, self.source):
            if not Path(path).is_file() or Path(path).is_symlink():
                raise ValueError("Model and input must be existing local regular files (no URLs/devices/symlinks).")
        if self.model.suffix.lower() != ".pt":
            raise ValueError("The demo accepts existing trusted local .pt weights only.")
        if self.source.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".mp4", ".avi", ".mov", ".mkv"}:
            raise ValueError("Choose a local image or video file.")
        root = self.output_dir.resolve()
        package_root = Path(__file__).resolve().parents[1]
        repository = package_root.parent
        if root in {Path("/"), Path.home(), repository, package_root} or root in package_root.parents:
            raise ValueError("Choose a dedicated demo-output directory, not an existing source/home root.")
        for path in (self.source.resolve(), self.model.resolve(), Path(__file__).resolve()):
            if root == path or root in path.parents:
                raise ValueError("Outputs must be separate from source files and model inputs.")
        if self.kind not in {"vehicle", "plate"} or not 0 < self.confidence <= 1:
            raise ValueError("Invalid detection kind or confidence.")
        if not 0 < self.frame_scale <= 1 or self.image_size < 32:
            raise ValueError("Scale must be in (0, 1]; image size must be at least 32.")
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError("max_frames must be positive.")

