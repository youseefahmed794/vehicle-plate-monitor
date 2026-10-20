# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""Fresh, nonsecret interface sketch. Legacy live monitoring remains disabled.

These empty/relative values are documentation, not operational configuration.
There are no camera accounts, network addresses, tokens or production paths.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = DATA_DIR / "models" / "user-supplied.pt"
VIDEO_PATH = DATA_DIR / "input_videos" / "user-supplied.mp4"
OUTPUT_DIR = DATA_DIR / "output_videos"
PERSON_OUTPUT_DIR = DATA_DIR / "person_crops"
DB_PATH = DATA_DIR / "events.db"
CONF_THRESHOLD = 0.25
CAMERAS = {}
TELEGRAM_TOKEN = ""
TELEGRAM_CHAT_ID = ""
# Do not rename/import this as config.py to bypass the disabled public entry point.
