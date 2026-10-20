# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""Hysteresis transitions shared by the legacy tracked-video processor."""


def crossing_transition(previous, center_y, line_y, margin):
    """Return (stable side, optional event); neutral frames retain the last side."""
    if margin < 0:
        raise ValueError("margin must be nonnegative")
    side = "BELOW" if center_y > line_y + margin else "ABOVE" if center_y < line_y - margin else previous
    direction = None
    if previous is not None and side != previous:
        direction = "IN" if side == "BELOW" else "OUT"
    return side, direction

