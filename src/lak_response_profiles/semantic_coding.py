"""Semantic response features (spec §6.6, Phase F).

Two strictly separated layers:

1. OBJECTIVE features — mechanically derivable from the official answer-key
   text (`answer_type`, `correct_condition`, examples). These are used in the
   main analyses: condition satisfaction counts, partial-credit-likeness,
   distractor selection, item format, multiple-correct strategy id.

2. INTERPRETIVE labels (misconception families etc.) — require researcher
   judgement and dual annotation. `draft_codebook` emits a skeleton
   config/semantic_codebook.yaml with the objective layer pre-filled and the
   interpretive slots empty; only researcher-confirmed labels may enter the
   main analysis (the pipeline treats the draft as unconfirmed).

`type_id` stays question-local throughout (spec §4.1): features are defined
per (item_id, local_type_id) and only FEATURES are compared across items.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

# Condition tokens: circled digits ①-⑨ and latin letters in (a)/（ａ）/(ｂ) form.
_CIRCLED = "①②③④⑤⑥⑦⑧⑨"
_COND_LETTER = re.compile(r"[（(]\s*([a-dａ-ｄ])\s*[）)]")

# Verb phrases that close a condition chunk. Longest alternatives first so
# 満たしていない matches before 満たしている, 満たさない before 満たし.
_VERB = re.compile(
    r"満たしていない|満たさない|満たしている|満たして|満たし"
    r"|記述が十分でなく|記述が十分でない|記述に誤りがある|記述している")
_NEGATIVE_VERBS = {"満たしていない", "満たさない",
                   "記述が十分でなく", "記述が十分でない", "記述に誤りがある"}


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", str(s))


def _condition_tokens(text: str) -> set[str]:
    t = str(text)
    toks = {ch for ch in t if ch in _CIRCLED}
    toks |= {m.lower() for m in
             (_norm(m) for m in _COND_LETTER.findall(t))}
    return toks


def parse_conditions(answer_type: str) -> tuple[set[str], set[str]]:
    """Split an answer_type description into (satisfied, unsatisfied) condition
    token sets, e.g. 「条件①を満たし，条件②を満たさないで解答しているもの」->
    ({'①'}, {'②'}). Tokens are assigned to the verb phrase that closes their
    chunk, so negated conditions never leak into the satisfied set.
    """
    text = str(answer_type)
    if not text:
        return set(), set()
    met: set[str] = set()
    unmet: set[str] = set()
    pos = 0
    for m in _VERB.finditer(text):
        toks = _condition_tokens(text[pos:m.start()])
        if m.group(0) in _NEGATIVE_VERBS:
            unmet |= toks
        else:
            met |= toks
        pos = m.end()
    # 「(a)のみ/だけ…」without explicit negation: the complement (vs. the item's
    # condition universe) is marked unmet later in build_semantic_taxonomy.
    return met, unmet


_MC_TOKEN = re.compile(r"^[0-9０-９アイウエオカキクケコ㋐-㋾ABCＡＢＣ]{1,2}$")


def build_semantic_taxonomy(taxonomy: pd.DataFrame) -> pd.DataFrame:
    """Objective semantic features per (item_id, local_type_id).

    Adds: conditions_total, conditions_met_count, conditions_unmet_count,
    is_partial_credit_like, is_selected_distractor, item_format,
    correct_strategy_id (question-local id among correct types, else NA).
    """
    df = taxonomy.copy()
    parsed = df["answer_type"].map(parse_conditions)
    df["_met"] = parsed.map(lambda p: p[0])
    df["_unmet"] = parsed.map(lambda p: p[1])

    # Item-level: universe of condition tokens and format.
    item_conds = (df.groupby("item_id")
                  .apply(lambda g: set().union(*g["_met"], *g["_unmet"]),
                         include_groups=False)
                  .rename("_universe"))
    df = df.join(item_conds, on="item_id")

    def fmt(g: pd.DataFrame) -> str:
        plain = g[~(g["is_omitted"] | g["is_other"])]
        if len(g["_universe"].iloc[0]) > 0 or g["correct_condition"].any():
            return "CR"  # constructed response with scoring conditions
        n_mc = plain["answer_type"].map(
            lambda s: bool(_MC_TOKEN.match(_norm(s).strip()))).sum()
        return "MC" if len(plain) and n_mc / len(plain) >= 0.5 else "CR_simple"

    item_fmt = df.groupby("item_id").apply(fmt, include_groups=False)
    df["item_format"] = df["item_id"].map(item_fmt)

    df["conditions_total"] = df["_universe"].map(len).astype("int16")
    df["conditions_met_count"] = df["_met"].map(len).astype("int16")
    df["conditions_unmet_count"] = df["_unmet"].map(len).astype("int16")
    # 「のみ/だけ」types: unmet = universe minus met when no explicit negation.
    only_pat = df["answer_type"].map(
        lambda s: any(k in _norm(s) for k in ("のみ", "だけ")))
    fix = only_pat & (df["conditions_unmet_count"] == 0) & (
        df["conditions_total"] > df["conditions_met_count"])
    df.loc[fix, "conditions_unmet_count"] = (
        df.loc[fix, "conditions_total"] - df.loc[fix, "conditions_met_count"])

    special = df["is_omitted"] | df["is_other"]
    df["is_partial_credit_like"] = (
        ~df["is_correct"] & ~special & (df["conditions_met_count"] > 0))
    df["is_selected_distractor"] = (
        ~df["is_correct"] & ~special
        & (df["item_format"] == "MC"))

    # question-local strategy id among correct types (only if multiple).
    def strategy_ids(g: pd.DataFrame) -> pd.Series:
        corr = g[g["is_correct"]].sort_values("local_type_id")
        ids = pd.Series(pd.NA, index=g.index, dtype="Int16")
        if len(corr) > 1:
            ids.loc[corr.index] = range(1, len(corr) + 1)
        return ids

    df["correct_strategy_id"] = (
        df.groupby("item_id", group_keys=False)
        .apply(strategy_ids, include_groups=False))
    return df.drop(columns=["_met", "_unmet", "_universe"])


def ensure_semantic_taxonomy() -> pd.DataFrame:
    """Load (or build+cache) the objective semantic taxonomy."""
    from . import io

    path = io.REPO_ROOT / "outputs/restricted/tables/semantic_taxonomy.parquet"
    if path.exists():
        return pd.read_parquet(path)
    tax = pd.read_parquet(
        io.REPO_ROOT / "outputs/restricted/tables/item_response_taxonomy.parquet")
    sem = build_semantic_taxonomy(tax)
    sem.to_parquet(path)
    return sem


def ensure_student_features(year: str) -> pd.DataFrame:
    """Load (or build+cache) per-student per-subject semantic features."""
    from . import preprocessing as pp

    path = pp.SECURE_DIR / f"semantic_features_{year}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    long = pp.load_long(year)
    feats = student_semantic_features(long, ensure_semantic_taxonomy())
    feats.to_parquet(path, index=False)
    return feats


STUDENT_FEATURES = [
    "omission_rate", "other_rate", "partial_credit_rate", "distractor_rate",
    "cr_omission_rate", "mc_omission_rate", "conditions_met_share",
]


def student_semantic_features(long: pd.DataFrame,
                              sem_tax: pd.DataFrame) -> pd.DataFrame:
    """Per-student, per-subject semantic feature aggregates (cross-item
    comparable by construction). Input: secure long table + semantic taxonomy.
    Output rows: (internal_student_id, subject) with STUDENT_FEATURES columns.
    """
    keys = ["item_id", "local_type_id"]
    attrs = sem_tax.set_index(keys)[
        ["is_partial_credit_like", "is_selected_distractor", "item_format",
         "conditions_met_count", "conditions_total"]]
    j = long.join(attrs, on=keys)
    j["is_cr"] = j["item_format"].isin(["CR", "CR_simple"])
    j["cond_share"] = (j["conditions_met_count"]
                       / j["conditions_total"].where(j["conditions_total"] > 0))

    g = j.groupby(["internal_student_id", "subject"])
    out = pd.DataFrame({
        "n_items": g.size(),
        "omission_rate": g["is_omitted"].mean(),
        "other_rate": g["is_other"].mean(),
        "partial_credit_rate": g["is_partial_credit_like"].mean(),
        "distractor_rate": g["is_selected_distractor"].mean(),
        "conditions_met_share": g["cond_share"].mean(),
    })
    cr = j[j["is_cr"]].groupby(["internal_student_id", "subject"])
    mc = j[~j["is_cr"]].groupby(["internal_student_id", "subject"])
    out["cr_omission_rate"] = cr["is_omitted"].mean()
    out["mc_omission_rate"] = mc["is_omitted"].mean()
    return out.reset_index()
