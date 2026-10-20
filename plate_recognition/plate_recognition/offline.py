# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""Process-scoped demo restrictions; installed explicitly, never on import."""
import os
from pathlib import Path
import sys

_root = None


def enable_offline(output_root):
    """Disable networking, child programs, databases and writes outside outputs.

    Python audit hooks are defense in depth, not a sandbox for untrusted weights.
    Only use trusted local models. Invoke the demo in its own Python process.
    """
    global _root
    output_root = Path(output_root).resolve()
    if _root is not None:
        if output_root != _root:
            raise RuntimeError("Use one output root per demo process.")
        return
    output_root.mkdir(parents=True, exist_ok=True)
    repository = Path(__file__).resolve().parents[2]
    forbidden = {repository / "intrusion_monitor/config.py",
                 repository / "plate_recognition/plate_recognition/config.py"}

    def check(value, write=False):
        if value is None or isinstance(value, int):
            return
        path = Path(os.path.realpath(os.fsdecode(value)))
        lower = path.name.lower()
        if (lower.startswith(".env") or lower in {".netrc", ".pypirc", ".npmrc", "id_rsa", "id_ed25519"}
                or lower.endswith((".pem", ".key", ".p12", ".pfx", ".db", ".sqlite", ".sqlite3"))
                or {".git", ".aws", ".ssh", ".rollback-checkpoints"} & set(path.parts)
                or path in forbidden
                or ("__pycache__" in path.parts and lower.startswith("config."))):
            raise PermissionError("Credential/database/checkpoint access is disabled in the demo.")
        if write and path != output_root and output_root not in path.parents:
            raise PermissionError("All demo writes must stay inside the designated output directory.")

    def audit(event, args):
        if event.startswith("socket.") or event in {"subprocess.Popen", "os.system", "sqlite3.connect"}:
            raise PermissionError("Network, external programs and databases are disabled in the demo.")
        if event == "open":
            mode, flags = args[1:3]
            write = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            check(args[0], bool(write))
        elif event in {"os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.truncate"}:
            check(args[0], True)
        elif event in {"os.rename", "os.link", "os.symlink"}:
            check(args[0], True)
            check(args[1], True)

    _root = output_root
    sys.dont_write_bytecode = True
    for variable, directory in {"YOLO_CONFIG_DIR": "ultralytics", "MPLCONFIGDIR": "matplotlib",
                                "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "settings",
                                "TORCH_HOME": "torch", "TMPDIR": "tmp"}.items():
        path = output_root / ".runtime" / directory
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", CUDA_VISIBLE_DEVICES="")
    sys.addaudithook(audit)

