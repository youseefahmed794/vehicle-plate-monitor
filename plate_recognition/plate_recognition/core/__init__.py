# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""Core classes load on explicit request; importing core has no application startup."""
from importlib import import_module
__all__ = ["LicensePlateDetector", "PlateOCRProcessor"]

def __getattr__(name):
    modules = {"LicensePlateDetector": ".detector", "PlateOCRProcessor": ".ocr_processor"}
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
