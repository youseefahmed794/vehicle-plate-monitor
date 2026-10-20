# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""Database, video, image, and runtime statistics utilities."""
from importlib import import_module

__all__ = ["VideoUtils", "ImageUtils", "StatsTracker", "ThreadedCameraStream", "DatabaseManager"]


def __getattr__(name):
    modules = {
        "VideoUtils": ".video", "ThreadedCameraStream": ".video",
        "ImageUtils": ".image", "StatsTracker": ".stats", "DatabaseManager": ".database",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
