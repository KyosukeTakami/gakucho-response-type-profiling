#!/usr/bin/env python3
"""Semantic response features (spec §6.6, Phase F, script 09).

1. Build & cache the objective semantic taxonomy and per-student features.
2. Emit the DRAFT interpretive codebook (config/semantic_codebook.yaml) with
   the objective layer pre-filled; interpretive labels stay empty until dual
   annotation (spec §6.6 steps 2-6) — the pipeline never reads unconfirmed
   labels into the main analysis.
3. Class-level semantic profiles: mean feature vector per response-type LCA
   class (z-scored within unit) — the cross-year comparable representation
   used by the replication phase.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from _common import OUT_RESTRICTED, run_metadata, write_json

from lak_response_profiles import io, preprocessing as pp, semantic_coding as sc

UNITS = [(y, s) for y in ("H27", "H30", "R4", "R7")
         for s in ("LANG", "MATH", "SCI")
         if not (y == "R7" and s == "SCI")]


def draft_codebook(sem_tax: pd.DataFrame) -> dict:
    """Objective labels per (item_id, local_type_id) + empty interpretive slot."""
    book: dict = {"_status": "DRAFT — objective layer auto-derived from the "
                             "official answer keys; interpretive labels require "
                             "dual annotation before analysis use (spec §6.6)."}
    for item_id, g in sem_tax.groupby("item_id"):
        entry = {}
        for _, r in g.iterrows():
            labels = []
            if r["is_correct"]:
                labels.append("fully_correct" if not r["is_partial_credit_like"]
                              else "correct_with_conditions")
                if pd.notna(r["correct_strategy_id"]):
                    labels.append(f"strategy_{int(r['correct_strategy_id'])}")
            if r["is_omitted"]:
                labels.append("omission")
            if r["is_other"]:
                labels.append("other_unclassified")
            if r["is_partial_credit_like"]:
                labels.append("partial_mastery")
                labels.append("incomplete_condition_satisfaction")
            if r["is_selected_distractor"]:
                labels.append("distractor_specific")
            if not labels:
                labels.append("incorrect_unspecified")
            entry[int(r["local_type_id"])] = {
                "objective_labels": labels,
                "interpretive_labels": [],   # researcher annotation slot
            }
        book[item_id] = entry
    return book


def main() -> None:
    sem_tax = sc.ensure_semantic_taxonomy()

    # 1. draft codebook
    book = draft_codebook(sem_tax)
    with open(io.CONFIG_DIR / "semantic_codebook.yaml", "w",
              encoding="utf-8") as fh:
        yaml.safe_dump(book, fh, allow_unicode=True, sort_keys=True, width=100)
    print(f"draft codebook: {len(book)-1} items")

    # 2. per-student features (cached) + class-level profiles
    profiles = []
    for year in ("H27", "H30", "R4", "R7"):
        feats = sc.ensure_student_features(year)
        for subject in ("LANG", "MATH", "SCI"):
            if (year, subject) not in UNITS:
                continue
            lca_path = pp.SECURE_DIR / f"type_lca_{year}_{subject}.parquet"
            if not lca_path.exists():
                continue
            lca = pd.read_parquet(lca_path)
            f = feats[feats["subject"] == subject].merge(
                lca[["internal_student_id", "type_class"]],
                on="internal_student_id")
            cols = [c for c in sc.STUDENT_FEATURES if c in f.columns]
            z = f[cols].apply(lambda s: (s - s.mean()) / s.std())
            z["type_class"] = f["type_class"]
            prof = z.groupby("type_class").mean()
            prof["n"] = f.groupby("type_class").size()
            raw = f.groupby("type_class")[cols].mean()
            raw.columns = [c + "_raw" for c in raw.columns]
            prof = prof.join(raw).reset_index()
            prof.insert(0, "subject", subject)
            prof.insert(0, "year", year)
            profiles.append(prof)
    if profiles:
        allp = pd.concat(profiles, ignore_index=True)
        allp.to_csv(OUT_RESTRICTED / "class_semantic_profiles.csv", index=False)
        print(f"class semantic profiles: {len(allp)} rows "
              f"({allp[['year','subject']].drop_duplicates().shape[0]} units)")

    write_json(OUT_RESTRICTED / "09_semantic_feature_analysis_run.json", {
        "n_items": int(sem_tax["item_id"].nunique()),
        "meta": run_metadata(inputs=[], configs=[
            io.CONFIG_DIR / "semantic_codebook.yaml"]),
    })


if __name__ == "__main__":
    main()
