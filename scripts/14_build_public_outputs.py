#!/usr/bin/env python3
"""Public, disclosure-controlled tables and figures (spec §12, script 14).

Everything written here goes to outputs/public/ and must survive the privacy
audit: aggregate statistics only, group sizes carried in 'n' columns, small
cells suppressed upstream. Figures are static (paper-ready), light surface,
colorblind-validated categorical palette; profiles keep neutral names.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import OUT_RESTRICTED, REPO_ROOT

from lak_response_profiles import io
from lak_response_profiles.privacy import privacy_config

PUB_T = REPO_ROOT / "outputs/public/tables"
PUB_F = REPO_ROOT / "outputs/public/figures"
UNITS = [(y, s) for y in ("H27", "H30", "R4", "R7")
         for s in ("LANG", "MATH", "SCI")
         if not (y == "R7" and s == "SCI")]
# Assessment rounds are stored under Japanese-era codes; paper figures label
# them by Western year.
ERA_TO_YEAR = {"H27": "2015", "H30": "2018", "R4": "2022", "R7": "2025"}


def year_label(code: str) -> str:
    return ERA_TO_YEAR.get(str(code), str(code))

# Validated categorical palette (dataviz reference, light mode).
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7",
       "#008300", "#e34948"]
TEXT1, TEXT2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 9,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT1,
    "axes.titlecolor": TEXT1, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.facecolor": "white",
    "axes.facecolor": "white", "font.family": "DejaVu Sans",
})

MIN_N = privacy_config()["minimum_cell_size"]


def profile_name(k: int) -> str:
    return f"Profile {k + 1}"


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def t1_dataset_overview():
    run04 = json.loads((OUT_RESTRICTED /
                        "04_build_secure_long_table_run.json").read_text())
    tax = pd.read_csv(OUT_RESTRICTED / "json_taxonomy_summary.csv")
    rows = []
    for d in run04["diagnostics"]:
        rows.append({"year": d["year"], "n": d["n_students"],
                     "linked_type_columns": d["n_type_columns_linked"],
                     "n_responses_linked": d["n_long_rows"],
                     "n_pseudo_schools": d["n_pseudo_schools"]})
    df = pd.DataFrame(rows)
    df.to_csv(PUB_T / "table1_dataset_overview.csv", index=False)
    tax.to_csv(PUB_T / "table2_item_taxonomy_summary.csv", index=False)


def t3_linkage_quality():
    al = pd.read_csv(OUT_RESTRICTED / "response_rate_alignment.csv")
    cr = pd.read_csv(OUT_RESTRICTED / "correct_reconstruction.csv")
    g = (al.assign(unit=al["year"] + "_" + al["item_id"].str.split("_").str[2])
         .groupby(["year"])
         .agg(n_items=("item_id", "nunique"),
              share_within_2pp=("within_tolerance", "mean"),
              median_max_diff_pp=("max_abs_diff", "median")))
    g["share_within_2pp"] = (100 * g["share_within_2pp"]).round(1)
    g["median_max_diff_pp"] = g["median_max_diff_pp"].round(2)
    cr_g = cr.groupby("year").agg(
        n=("n_compared", "sum"),
        agreement=("agreement_rate", "mean"))
    cr_g["agreement"] = (100 * cr_g["agreement"]).round(2)
    out = g.join(cr_g).reset_index()
    out.to_csv(PUB_T / "table3_linkage_quality.csv", index=False)


def t4_model_comparison():
    run06 = json.loads((OUT_RESTRICTED /
                        "06_fit_response_type_lca_run.json").read_text())
    rows = []
    for r in run06["results"]:
        c = r["heldout_comparison"]
        rows.append({
            "year": r["year"], "subject": r["subject"], "k": c["k"],
            "type_lca_logloss": round(c["type_lca"]["log_loss"], 4),
            "binary_lca_logloss": round(c["binary_lca"]["log_loss"], 4),
            "type_lca_auc": round(c["type_lca"]["auc"], 4),
            "binary_lca_auc": round(c["binary_lca"]["auc"], 4),
            "n": c["type_lca"]["n_pred"],
            "entropy_r2": round(r["entropy_r2"], 3),
            "seed_ari": round(r["seed_stability"]["ari_mean"], 3),
            "bootstrap_ari": round(r["bootstrap_stability"]["ari_mean"], 3),
        })
    pd.DataFrame(rows).to_csv(PUB_T / "table4_model_comparison.csv",
                              index=False)


def t5_selection_and_summary():
    sel, summ = [], []
    for y, s in UNITS:
        f = OUT_RESTRICTED / f"type_lca_selection_{y}_{s}.csv"
        if f.exists():
            sel.append(pd.read_csv(f))
        f2 = OUT_RESTRICTED / f"type_lca_class_summary_{y}_{s}.csv"
        if f2.exists():
            summ.append(pd.read_csv(f2))
    if sel:
        pd.concat(sel).to_csv(PUB_T / "table5_lca_selection.csv", index=False)
    if summ:
        cs = pd.concat(summ)
        cs = cs.rename(columns={"n_students_hard": "n"})
        cs["class"] = cs["class"].map(profile_name)
        for c in ("p_corr", "p_omit", "p_other", "share"):
            cs[c] = cs[c].round(3)
        cs = cs[cs["n"] >= MIN_N]
        cs.to_csv(PUB_T / "table6_profile_summary.csv", index=False)


def t7_same_score():
    rows = []
    for y, s in UNITS:
        f = OUT_RESTRICTED / f"same_score_smd_{y}_{s}.csv"
        if f.exists():
            rows.append(pd.read_csv(f))
    if not rows:
        return
    smd = pd.concat(rows, ignore_index=True)
    smd = smd[smd["n_focal"] >= MIN_N]
    smd["class"] = smd["class"].map(profile_name)
    for c in ("smd", "ci_lo", "ci_hi"):
        smd[c] = smd[c].round(3)
    smd = smd.rename(columns={"n_focal": "n"})
    smd.drop(columns=["se"], errors="ignore").to_csv(
        PUB_T / "table7_same_score_smd.csv", index=False)


def t8_multilevel():
    f = OUT_RESTRICTED / "multilevel_models.csv"
    if not f.exists():
        return
    ml = pd.read_csv(f)
    ml = ml[ml["n"] >= MIN_N].copy()
    keep = ml["term"].str.startswith(("z_", "female")) | (
        ml["term"] == "ICC_school")
    ml = ml[keep]
    for c in ("coef", "se"):
        ml[c] = ml[c].round(4)
    ml.to_csv(PUB_T / "table8_multilevel_models.csv", index=False)


def t9_replication():
    for src, dst in [
        ("replication_profile_similarity.csv", "table9a_profile_similarity.csv"),
        ("replication_sign_agreement.csv", "table9b_sign_agreement.csv"),
        ("replication_same_score_consistency.csv",
         "table9c_same_score_consistency.csv"),
        ("omission_overdispersion.csv", "table10_omission_overdispersion.csv"),
        ("robustness_multistart.csv", "table11_robustness_multistart.csv"),
        ("positional_omission.csv", "table12_positional_omission.csv"),
        ("proxy_icc_diagnostics.csv", "table13_proxy_icc.csv"),
    ]:
        f = OUT_RESTRICTED / src
        if f.exists():
            pd.read_csv(f).to_csv(PUB_T / dst, index=False)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig0_taxonomy_example(item_id="R4_JHS_MATH_12"):
    """One published item's official response taxonomy, grouped by role, with
    the published national response rates — all public information."""
    sem = pd.read_parquet(OUT_RESTRICTED / "semantic_taxonomy.parquet")
    g = sem[sem["item_id"] == item_id]
    if g.empty:
        return
    # role grouping for R4 math 8(2): three correct strategies, partial, etc.
    rows = [
        ("Correct — strategy A: read from the graph", [1, 2], "#2a78d6"),
        ("Correct — strategy B: solve the equation", [6, 7], "#2a78d6"),
        ("Correct — strategy C: use the rate of change", [10, 11], "#2a78d6"),
        ("Partial — one scoring condition only", [3, 4, 8], "#eda100"),
        ("Other incorrect (classified)", [5, 12, 13, 9], "#52514e"),
        ("Out of taxonomy ('answers other than the above')", [99], "#4a3aa7"),
        ("Omitted (no answer)", [0], "#eb6834"),
    ]
    labels, vals, colors = [], [], []
    for label, tids, color in rows:
        rate = g[g["local_type_id"].isin(tids)]["human_response_rate"].sum()
        labels.append(label)
        vals.append(rate)
        colors.append(color)
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    y = np.arange(len(labels))
    ax.barh(y, vals, color=colors, height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v + 0.6, yi, f"{v:.1f}%", va="center", fontsize=8,
                color=TEXT1)
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Published national response rate (%)")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_title("One item, one score point — seven ways to respond\n"
                 "(official response taxonomy, 2022 mathematics 8(2); "
                 "published rates)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(PUB_F / "fig0_taxonomy_example.png", bbox_inches="tight")
    plt.close(fig)


SUBJECT_LABEL = {"LANG": "Japanese", "MATH": "mathematics", "SCI": "science"}


def profile_label(k: int, arch: dict[str, int] | None,
                  sep: str = " — ") -> str:
    """'Profile k', with the archetype tag used across figures 1 and 2
    (``sep="\n"`` gives a two-line tick label)."""
    if arch and k == arch["omission_heavy"]:
        return f"{profile_name(k)}{sep}omission-heavy"
    if arch and k == arch["off_taxonomy"]:
        return f"{profile_name(k)}{sep}off-taxonomy"
    return profile_name(k)


def fig1_profile_heatmap(year="R4", subject="MATH"):
    f = OUT_RESTRICTED / f"type_lca_profiles_{year}_{subject}.csv"
    if not f.exists():
        return
    prof = pd.read_csv(f)
    k = prof["class"].max() + 1
    arch = archetype_classes(year, subject)
    tag_color = {arch["omission_heavy"]: CAT[arch["omission_heavy"] % len(CAT)],
                 arch["off_taxonomy"]: CAT[arch["off_taxonomy"] % len(CAT)]}
    panels = [("P(correct)", "is_correct", "Blues"),
              ("P(omitted)", "is_omitted", "Oranges"),
              ("P(out-of-taxonomy)", "is_other", "Purples")]
    items = sorted(prof["item_id"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 0.16 * len(items) + 1.9),
                             sharey=True)
    for ax, (title, flag, cmap) in zip(axes, panels):
        mat = (prof[prof[flag] == True]            # noqa: E712
               .groupby(["item_id", "class"])["prob"].sum()
               .unstack("class").reindex(items).fillna(0))
        im = ax.imshow(mat.to_numpy(), aspect="auto", cmap=cmap, vmin=0,
                       vmax=1)
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(k),
                      [profile_label(i, arch, sep="\n") for i in range(k)],
                      rotation=45, ha="right", fontsize=7, linespacing=1.1)
        # Same tagging as fig. 2: archetype columns get the category colour
        # on the tick label and a thin outline around the column.
        for lab, i in zip(ax.get_xticklabels(), range(k)):
            if i in tag_color:
                lab.set_color(tag_color[i])
                lab.set_fontweight("bold")
                ax.add_patch(plt.Rectangle(
                    (i - 0.5, -0.5), 1, len(items), fill=False,
                    edgecolor=tag_color[i], linewidth=1.4, zorder=3))
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    axes[0].set_yticks(range(len(items)),
                       [i.split("_", 2)[-1] for i in items], fontsize=6)
    axes[0].set_ylabel("Item")
    fig.suptitle("Model-implied response-type probabilities by profile "
                 f"({year_label(year)} {SUBJECT_LABEL.get(subject, subject)}, "
                 "aggregate parameters)", fontsize=10)
    fig.tight_layout()
    fig.savefig(PUB_F / f"fig1_profile_heatmap_{year}_{subject}.png",
                bbox_inches="tight")
    plt.close(fig)


def archetype_classes(year: str, subject: str) -> dict[str, int]:
    """Identify the two recurring archetypes among the fitted classes from
    the aggregate class summary (same rule as the review analyses):
    omission-heavy = class with the largest model-implied omission share,
    off-taxonomy = class with the largest out-of-taxonomy share (excluding the
    omission-heavy class if both maxima coincide)."""
    cs = pd.read_csv(OUT_RESTRICTED /
                     f"type_lca_class_summary_{year}_{subject}.csv")
    k_omit = int(cs.loc[cs["p_omit"].idxmax(), "class"])
    rest = cs[cs["class"] != k_omit]
    k_other = int(rest.loc[rest["p_other"].idxmax(), "class"])
    return {"omission_heavy": k_omit, "off_taxonomy": k_other}


def fig2_profile_mix(year="R4", subject="MATH"):
    f = OUT_RESTRICTED / f"profile_mix_by_band_{year}_{subject}.csv"
    if not f.exists():
        return
    mix = pd.read_csv(f).dropna(subset=["share_percent"])
    cs = (pd.read_csv(OUT_RESTRICTED /
                      f"type_lca_class_summary_{year}_{subject}.csv")
          .set_index("class"))
    arch = archetype_classes(year, subject)
    k_omit, k_other = arch["omission_heavy"], arch["off_taxonomy"]
    bands = sorted(mix["score_band"].unique())
    ks = sorted(mix["type_class"].unique())
    # Stack order (bottom -> top): remaining profiles from highest to lowest
    # P(correct), then the two archetypes on top so they align across bands.
    others = sorted([k for k in ks if k not in (k_omit, k_other)],
                    key=lambda k: -cs.loc[k, "p_corr"])
    order = others + [k_other, k_omit]
    # Colours: the categorical palette indexed by profile number, as in the
    # other per-profile figures (Profile 1 = CAT[0], ...).
    style = {k: dict(color=CAT[k % len(CAT)], hatch=None) for k in ks}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bottom = np.zeros(len(bands))
    handles = {}
    for k in order:
        v = (mix[mix["type_class"] == k].set_index("score_band")
             ["share_percent"].reindex(bands).fillna(0).to_numpy())
        if k == k_omit:
            label = (f"{profile_label(k, arch)} "
                     f"(omits {cs.loc[k, 'p_omit']:.0%} of items)")
        elif k == k_other:
            label = (f"{profile_label(k, arch)} "
                     f"({cs.loc[k, 'p_other']:.0%} out-of-taxonomy)")
        else:
            label = f"{profile_name(k)} (P(correct) {cs.loc[k, 'p_corr']:.2f})"
        st = style[k]
        h = ax.bar(range(len(bands)), v, bottom=bottom, width=0.86,
                   color=st["color"], hatch=st["hatch"], label=label,
                   edgecolor="white", linewidth=1.2)
        handles[k] = h
        bottom += v
    ax.set_xticks(range(len(bands)), bands, rotation=45, ha="right",
                  fontsize=7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of students (%)")
    ax.set_xlabel("Score band (share of max score)", labelpad=6)
    # Legend above the axes, archetypes first; the caption carries the
    # description (no title).
    legend_order = [k_omit, k_other] + others
    ax.legend([handles[k] for k in legend_order],
              [handles[k].get_label() for k in legend_order],
              frameon=False, fontsize=7.2, ncol=3, loc="lower left",
              bbox_to_anchor=(0, 1.02, 1, 0.3), mode="expand",
              borderaxespad=0)
    fig.tight_layout()
    fig.savefig(PUB_F / f"fig2_profile_mix_{year}_{subject}.png",
                bbox_inches="tight")
    plt.close(fig)


def fig3_nrm_curves(year="R4", subject="MATH", n_items=2):
    f = OUT_RESTRICTED / f"nrm_curves_{year}_{subject}.csv"
    fp = OUT_RESTRICTED / f"nrm_params_{year}_{subject}.csv"
    if not (f.exists() and fp.exists()):
        return
    curves = pd.read_csv(f)
    params = pd.read_csv(fp)
    # exemplars: items whose omission category has the largest |slope|
    omit = params[params["is_omitted"]]
    top = (omit.assign(absa=omit["a"].abs())
           .sort_values("absa", ascending=False)["item_id"]
           .drop_duplicates().head(n_items).tolist())
    fig, axes = plt.subplots(1, n_items, figsize=(4.2 * n_items, 3.2),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, item in zip(axes, top):
        cc = curves[curves["item_id"] == item]
        pp_ = params[params["item_id"] == item].set_index("local_type_id")
        labeled_roles: set[str] = set()
        # label at most one curve per role (highest peak), selective labels
        peaks = {tid: g["prob"].max() for tid, g in cc.groupby("local_type_id")}
        best_by_role: dict[str, int] = {}
        for tid in peaks:
            role = ("correct" if pp_.loc[tid, "is_correct"] else
                    "omission" if pp_.loc[tid, "is_omitted"] else
                    "other" if pp_.loc[tid, "is_other"] else "error type")
            if role not in best_by_role or peaks[tid] > peaks[best_by_role[role]]:
                best_by_role[role] = tid
        for tid, g in cc.groupby("local_type_id"):
            role = ("correct" if pp_.loc[tid, "is_correct"] else
                    "omission" if pp_.loc[tid, "is_omitted"] else
                    "other" if pp_.loc[tid, "is_other"] else "error type")
            color = ("#2a78d6" if role == "correct" else
                     "#eb6834" if role == "omission" else
                     "#4a3aa7" if role == "other" else "#52514e")
            lw = 2.0 if role in ("correct", "omission") else 1.1
            ax.plot(g["theta"], g["prob"], color=color, linewidth=lw,
                    alpha=0.95 if lw > 1.5 else 0.6)
            if role in ("correct", "omission", "other") \
                    and best_by_role.get(role) == tid \
                    and role not in labeled_roles:
                labeled_roles.add(role)
                ymax = g["prob"].idxmax()
                ax.annotate(f"type {tid} ({role})",
                            (g.loc[ymax, "theta"], g.loc[ymax, "prob"]),
                            fontsize=7, color=color,
                            textcoords="offset points", xytext=(4, 3))
        ax.set_title(item.split("_", 2)[-1], fontsize=9)
        ax.set_xlabel(r"Ability $\theta$")
    axes[0].set_ylabel("Category probability")
    fig.suptitle(f"NRM category response curves — exemplar items "
                 f"({year} {subject})", fontsize=10)
    fig.tight_layout()
    fig.savefig(PUB_F / f"fig3_nrm_curves_{year}_{subject}.png",
                bbox_inches="tight")
    plt.close(fig)


def fig4_model_comparison():
    f = PUB_T / "table4_model_comparison.csv"
    if not f.exists():
        return
    t = pd.read_csv(f)
    t["unit"] = t["year"] + " " + t["subject"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ypos = np.arange(len(t))
    ax.hlines(ypos, t["binary_lca_logloss"], t["type_lca_logloss"],
              color=GRID, linewidth=2)
    ax.plot(t["binary_lca_logloss"], ypos, "o", color="#52514e", ms=6,
            label="Binary-correctness LCA")
    ax.plot(t["type_lca_logloss"], ypos, "o", color="#2a78d6", ms=6,
            label="Response-type LCA")
    ax.set_yticks(ypos, t["unit"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Held-out leave-one-item-out log-loss (correctness; lower = better)")
    ax.set_title("Predicting held-out correctness: response types vs binary "
                 "scoring", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(PUB_F / "fig4_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig5_semantic_profiles():
    f = OUT_RESTRICTED / "class_semantic_profiles.csv"
    if not f.exists():
        return
    prof = pd.read_csv(f)
    prof = prof[prof["n"] >= MIN_N]
    feats = ["omission_rate", "cr_omission_rate", "partial_credit_rate",
             "distractor_rate", "other_rate", "conditions_met_share"]
    feats = [c for c in feats if c in prof.columns]
    units = list(prof[["year", "subject"]].drop_duplicates()
                 .itertuples(index=False, name=None))
    ncol = 4
    nrow = int(np.ceil(len(units) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.4 * nrow),
                             sharex=True)
    vmax = 1.5
    for ax, (y, s) in zip(np.ravel(axes), units):
        p = prof[(prof["year"] == y) & (prof["subject"] == s)]
        mat = p.set_index("type_class")[feats]
        im = ax.imshow(mat.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       aspect="auto")
        ax.set_title(f"{y} {s}", fontsize=8)
        ax.set_yticks(range(len(mat)),
                      [profile_name(int(i)) for i in mat.index], fontsize=6)
        ax.set_xticks(range(len(feats)),
                      [c.replace("_rate", "").replace("_", "\n")
                       for c in feats], fontsize=5.5)
        ax.grid(False)
    for ax in np.ravel(axes)[len(units):]:
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.5, label="z-scored feature mean")
    fig.suptitle("Semantic response-feature profiles by latent class "
                 "(z within year x subject)", fontsize=10)
    fig.savefig(PUB_F / "fig5_semantic_profiles.png", bbox_inches="tight")
    plt.close(fig)


def fig6_smd_forest(subject="MATH"):
    rows = []
    for y, s in UNITS:
        if s != subject:
            continue
        f = OUT_RESTRICTED / f"same_score_smd_{y}_{s}.csv"
        if f.exists():
            rows.append(pd.read_csv(f))
    if not rows:
        return
    smd = pd.concat(rows, ignore_index=True)
    smd = smd[smd["n_focal"] >= MIN_N]
    # focal class per (year): the most omission-heavy (largest omission SMD)
    om = smd[smd["outcome"] == "omission_rate"]
    focal = om.loc[om.groupby("year")["smd"].idxmax(),
                   ["year", "class"]].set_index("year")["class"]
    scales = [c for c in smd["outcome"].unique() if c.startswith("q_")]
    # reader-facing names; headline row (constructed-response persistence)
    # goes at the bottom, preceded by time sufficiency
    pretty = {
        "q_self_efficacy": "Self-efficacy",
        "q_goal_orientation": "Goal orientation",
        "q_planned_study": "Planned study",
        "q_study_time_weekday": "Weekday study time",
        "q_reading_time": "Reading time",
        "q_school_enjoyment": "School enjoyment",
        "q_math_like": "Mathematics liking",
        "q_math_value": "Mathematics value",
        "q_math_understand": "Mathematics understanding",
        "q_math_persist": "Subject persistence",
        "q_lang_like": "Language liking",
        "q_lang_understand": "Language understanding",
        "q_sci_like": "Science liking",
        "q_sci_understand": "Science understanding",
        "q_effort_descriptive_math": "Constructed-response persistence",
        "q_effort_descriptive_lang": "Constructed-response persistence",
        "q_effort_descriptive_sci": "Constructed-response persistence",
        "q_time_sufficiency_math": "Time sufficiency",
        "q_time_sufficiency_lang": "Time sufficiency",
        "q_time_sufficiency_sci": "Time sufficiency",
    }

    def order_key(c):
        if c.startswith("q_effort_descriptive"):
            return (2, c)
        if c.startswith("q_time_sufficiency"):
            return (1, c)
        return (0, scales.index(c))

    scales = sorted(scales, key=order_key)
    years = sorted(focal.index)
    # Compact journal layout: one row per scale, the four rounds as offset
    # point+CI marks within the row (fits a single page column).
    n_y = len(years)
    offsets = np.linspace(-0.27, 0.27, n_y)
    fig, ax = plt.subplots(figsize=(6.8, 0.46 * len(scales) + 1.3))
    for si, sc_ in enumerate(scales):
        if si % 2 == 0:                       # subtle row banding
            ax.axhspan(si - 0.5, si + 0.5, color="#f3f2ee", zorder=0)
        for yi, yr in enumerate(years):
            r = smd[(smd["year"] == yr) & (smd["outcome"] == sc_)
                    & (smd["class"] == focal[yr])]
            if r.empty:
                continue
            r = r.iloc[0]
            color = CAT[yi % len(CAT)]        # one fixed hue per round
            yy = si + offsets[yi]
            ax.plot([r["ci_lo"], r["ci_hi"]], [yy, yy], color=color,
                    linewidth=1.5, zorder=2)
            ax.plot(r["smd"], yy, "o", color=color, ms=4.5, zorder=3)
    ax.axvline(0, color=TEXT2, linewidth=0.8, zorder=1)
    ax.set_yticks(range(len(scales)),
                  [pretty.get(s, s[2:].replace("_", " ")) for s in scales],
                  fontsize=8)
    ax.set_ylim(len(scales) - 0.5, -0.5)      # first scale on top
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], marker="o", linestyle="-",
                              color=CAT[yi % len(CAT)], label=year_label(yr),
                              ms=4.5)
                       for yi, yr in enumerate(years)],
              frameon=False, fontsize=8, ncol=n_y, loc="lower left",
              bbox_to_anchor=(0, 1.01, 1, 0.12), mode="expand",
              borderaxespad=0)
    ax.set_xlabel("Standardized mean difference vs same-score peers "
                  "(95% cluster-bootstrap CI)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(PUB_F / f"fig6_smd_forest_{subject}.png", bbox_inches="tight")
    plt.close(fig)


def fig7_replication():
    f = OUT_RESTRICTED / "replication_profile_similarity.csv"
    if not f.exists():
        return
    sim = pd.read_csv(f)
    cy = sim[sim["comparison"] == "cross_year"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    subjects = sorted(cy["subject_a"].unique())
    for si, subj in enumerate(subjects):
        g = cy[cy["subject_a"] == subj]
        pairs = (g["year_a"].map(year_label) + "→"
                 + g["year_b"].map(year_label))
        x = np.arange(len(g)) + si * 0.0
        ax.scatter(g["cosine"], [f"{subj}: {p}" for p in pairs],
                   color=CAT[si % 3], s=22, label=subj)
    ax.set_xlabel("Cosine similarity of matched semantic profiles")
    ax.set_xlim(-1, 1.02)
    ax.axvline(0, color=TEXT2, linewidth=0.8)
    ax.set_title("Cross-year replication of semantic profiles "
                 "(Hungarian-matched classes)", fontsize=10)
    ax.tick_params(axis="y", labelsize=6)
    fig.tight_layout()
    fig.savefig(PUB_F / "fig7_replication.png", bbox_inches="tight")
    plt.close(fig)


def fig8_decomposition(year="R4", subject="MATH"):
    f = OUT_RESTRICTED / "class_semantic_profiles.csv"
    if not f.exists():
        return
    prof = pd.read_csv(f)
    p = prof[(prof["year"] == year) & (prof["subject"] == subject)
             & (prof["n"] >= MIN_N)]
    if p.empty:
        return
    cats = [("omission_rate_raw", "Omission", "#eb6834"),
            ("partial_credit_rate_raw", "Partial credit", "#eda100"),
            ("distractor_rate_raw", "Distractor", "#4a3aa7"),
            ("other_rate_raw", "Out-of-taxonomy", "#e87ba4")]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    x = np.arange(len(p))
    bottom = np.zeros(len(p))
    for col, label, color in cats:
        v = p[col].to_numpy() * 100
        ax.bar(x, v, bottom=bottom, color=color, label=label, width=0.7,
               edgecolor="white", linewidth=1.2)
        bottom += v
    ax.set_xticks(x, [profile_name(int(k)) for k in p["type_class"]],
                  fontsize=8)
    ax.set_ylabel("Mean share of items (%)")
    ax.set_title(f"Non-correct response composition by profile "
                 f"({year} {subject})", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(PUB_F / f"fig8_decomposition_{year}_{subject}.png",
                bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PUB_T.mkdir(parents=True, exist_ok=True)
    PUB_F.mkdir(parents=True, exist_ok=True)
    t1_dataset_overview()
    t3_linkage_quality()
    t4_model_comparison()
    t5_selection_and_summary()
    t7_same_score()
    t8_multilevel()
    t9_replication()
    fig0_taxonomy_example()
    fig1_profile_heatmap()
    fig2_profile_mix()
    fig3_nrm_curves()
    fig4_model_comparison()
    fig5_semantic_profiles()
    for subj in ("MATH", "LANG", "SCI"):
        fig6_smd_forest(subj)
    fig7_replication()
    fig8_decomposition()
    n_t = len(list(PUB_T.glob("*.csv")))
    n_f = len(list(PUB_F.glob("*.png")))
    print(f"public outputs: {n_t} tables, {n_f} figures")


if __name__ == "__main__":
    main()
