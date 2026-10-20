# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""License plate recognition, vehicle tracking, and event recording."""
from importlib import import_module

__version__ = "1.0.0"
# Historical attribution retained from the original package.
__author__ = "Aitech"
__all__ = ["LicensePlateDetector", "PlateOCRProcessor"]


def __getattr__(name):
    """Load inference dependencies only when an inference class is requested."""
    modules = {
        "LicensePlateDetector": ".core.detector",
        "PlateOCRProcessor": ".core.ocr_processor",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
