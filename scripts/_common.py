"""Shared helpers for scripts: path setup, run provenance (spec §11)."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Make src/ importable without an editable install.
sys.path.insert(0, str(REPO_ROOT / "src"))

OUT_RESTRICTED = REPO_ROOT / "outputs" / "restricted" / "tables"
OUT_SECURE_REPORTS = REPO_ROOT / "outputs" / "secure_reports"


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def run_metadata(inputs: list[str | Path], configs: list[str | Path]) -> dict:
    """Provenance record (seed/time/versions/input hashes). Git hash omitted:
    repo is not yet under version control."""
    def digest(paths):
        out = {}
        for p in paths:
            p = Path(p)
            out[str(p)] = sha256(p) if p.exists() else None
        return out

    return {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "input_sha256": digest(inputs),
        "config_sha256": digest(configs),
    }


def write_json(path: str | Path, obj: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=str)
