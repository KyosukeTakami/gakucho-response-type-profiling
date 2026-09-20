"""Input/output: config, restricted CSVs (CP932), and official answer-key JSON.

PRIVACY: CSV loaders return DataFrames that hold row-level micro-data. Callers
must never print/log/serialize them to public outputs. Only aggregates leave
this layer.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

# Repo root = two levels up from this file (src/lak_response_profiles/io.py).
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"

CSV_ENCODING = "cp932"


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(name: str) -> dict[str, Any]:
    """Load a YAML config file from config/ (name with or without .yaml)."""
    if not name.endswith((".yaml", ".yml")):
        name += ".yaml"
    with open(CONFIG_DIR / name, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(path: str | Path) -> Path:
    """Resolve a possibly-relative config path against the repo root."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


# --------------------------------------------------------------------------- #
# CSV micro-data  (RESTRICTED — handle with care)
# --------------------------------------------------------------------------- #
def read_student_csv(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """Read a student micro-data CSV as CP932. Header quotes are preserved
    verbatim here; use `clean_columns` / column-matching helpers to normalise."""
    df = pd.read_csv(resolve(path), encoding=CSV_ENCODING, dtype=str, nrows=nrows)
    return df


def read_csv_header(path: str | Path) -> list[str]:
    """Return the (quote-stripped) column names without loading any rows."""
    head = pd.read_csv(resolve(path), encoding=CSV_ENCODING, nrows=0)
    return [strip_quotes(c) for c in head.columns]


def strip_quotes(name: str) -> str:
    """Strip surrounding double quotes from a header cell (R7 headers are
    quote-wrapped, e.g. '\"類型_国_01\"')."""
    return name.strip().strip('"').strip()


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with quote-stripped column names."""
    df = df.copy()
    df.columns = [strip_quotes(c) for c in df.columns]
    return df


# --------------------------------------------------------------------------- #
# Official answer-key JSON
# --------------------------------------------------------------------------- #
class AnswerKeyLoadError(Exception):
    """Raised when an answer-key JSON cannot be parsed."""


# Unescaped double quotes inside embedded HTML attributes (e.g. style="...")
# break otherwise-valid JSON in some upstream files (e.g. 25mlang.json).
_HTML_ATTR_QUOTE = re.compile(r'(<[^<>]*?=)\s*"([^"<>]*)"([^<>]*?>)')


def load_answer_key(path: str | Path, *, repair: bool = True) -> list[dict[str, Any]]:
    """Load an answer-key JSON as a list of question objects.

    Some upstream files contain unescaped double quotes inside embedded HTML
    (`style="..."`), which is invalid JSON. With ``repair=True`` a targeted
    fix is attempted; the repair is conservative and only touches quotes that
    sit inside angle-bracketed tags. Raises AnswerKeyLoadError if it still
    fails, so callers can record the file as needing manual confirmation.
    """
    p = resolve(path)
    raw = p.read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as first_err:
        if not repair:
            raise AnswerKeyLoadError(f"{p}: {first_err}") from first_err
        repaired = _HTML_ATTR_QUOTE.sub(
            lambda m: f"{m.group(1)}'{m.group(2)}'{m.group(3)}", raw
        )
        try:
            return json.loads(repaired)
        except json.JSONDecodeError as second_err:
            raise AnswerKeyLoadError(
                f"{p}: unrepairable JSON ({second_err})"
            ) from second_err
