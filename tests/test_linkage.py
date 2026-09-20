"""Tests run on SYNTHETIC data only (spec §15). No restricted data touched."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lak_response_profiles import io  # noqa: E402
from lak_response_profiles.item_mapping import (  # noqa: E402
    detect_correct_columns,
    detect_type_columns,
    parse_group,
)
from lak_response_profiles.linkage_validation import (  # noqa: E402
    align_item,
    check_correct_reconstruction,
    type_share_from_microdata,
)
from lak_response_profiles.taxonomy import parse_answer_key  # noqa: E402

SYN = REPO / "data" / "synthetic"


@pytest.fixture(scope="module")
def syn_df():
    return io.clean_columns(io.read_student_csv(SYN / "synthetic_students.csv"))


@pytest.fixture(scope="module")
def syn_key():
    return io.load_answer_key(SYN / "synthetic_langkey.json")


def test_cp932_roundtrip_and_shape(syn_df):
    assert syn_df.shape[0] == 200
    assert "類型_国_01" in syn_df.columns


def test_type_and_correct_columns_pair_up(syn_df):
    t = {(p.subject, p.item_index) for p in detect_type_columns(list(syn_df.columns))}
    c = {(p.subject, p.item_index) for p in detect_correct_columns(list(syn_df.columns))}
    assert t == c and len(t) == 3


@pytest.mark.parametrize("token,expected", [
    ("国Ａ", ("LANG", "A")), ("国A", ("LANG", "A")), ("数Ｂ", ("MATH", "B")),
    ("理科", ("SCI", None)), ("理", ("SCI", None)), ("国", ("LANG", None)),
])
def test_parse_group_handles_widths_and_booklets(token, expected):
    assert parse_group(token) == expected


def test_omission_and_other_classified_from_answer_type(syn_key):
    cv = io.load_config("code_values")
    tax = parse_answer_key(syn_key, year="SYN", school_level="JHS",
                           subject="LANG", booklet=None,
                           source_json="syn", code_values=cv)
    omit = tax[tax["local_type_id"] == 0].iloc[0]
    other = tax[tax["local_type_id"] == 99].iloc[0]
    assert omit["is_omitted"] and not omit["is_other"]
    assert other["is_other"] and not other["is_omitted"]


def test_type_id_not_cross_question_comparable(syn_key):
    """Same raw type_id in different questions maps to distinct item_ids."""
    cv = io.load_config("code_values")
    tax = parse_answer_key(syn_key, year="SYN", school_level="JHS",
                           subject="LANG", booklet=None,
                           source_json="syn", code_values=cv)
    ids = tax[tax["local_type_id"] == 1]["item_id"].nunique()
    assert ids == 3  # one per question, not collapsed


def test_micro_shares_align_with_json(syn_df, syn_key):
    """Synthetic JSON rates are computed from the same draws => tight alignment."""
    cv = io.load_config("code_values")
    tax = parse_answer_key(syn_key, year="SYN", school_level="JHS",
                           subject="LANG", booklet=None,
                           source_json="syn", code_values=cv)
    item1 = tax[tax["item_index"] == 1]
    micro = type_share_from_microdata(syn_df["類型_国_01"])
    aligned = align_item(micro, item1)
    assert aligned["abs_diff"].max() < 0.2


def test_correct_reconstruction_matches(syn_df, syn_key):
    cv = io.load_config("code_values")
    tax = parse_answer_key(syn_key, year="SYN", school_level="JHS",
                           subject="LANG", booklet=None,
                           source_json="syn", code_values=cv)
    item1 = tax[tax["item_index"] == 1]
    res = check_correct_reconstruction(
        syn_df["類型_国_01"], syn_df["正誤_国_01"], item1)
    assert res["agreement_rate"] == 1.0


def test_malformed_html_json_is_repaired(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(
        '[{"question_number":"1","correct_examples":'
        '["x <span style="border: dashed;">y</span> z"],"answers":[]}]',
        encoding="utf-8")
    data = io.load_answer_key(bad)  # should not raise
    assert data[0]["question_number"] == "1"


def test_public_dir_is_clean():
    from lak_response_profiles.privacy import audit_public_dir
    assert audit_public_dir(REPO / "outputs" / "public") == []
