# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""Display existing intrusion events without creating or modifying a database."""
import argparse
import sqlite3
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db", type=Path,
        default=Path(__file__).resolve().parent / "data" / "intrusion.db",
        help="Path to an existing intrusion database",
    )
    args = parser.parse_args(argv)
    try:
        connection = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    except sqlite3.OperationalError:
        parser.error("Cannot open the existing database in read-only mode.")
    try:
        for row in connection.execute("SELECT * FROM intrusion_events"):
            print(row)
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
