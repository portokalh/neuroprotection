#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HFD longitudinal weight analysis (publication-ready)

Features
--------
- Baseline = AnimalWeight_060125 (treated as 0 months)
- Parses AnimalWeight_* date suffixes (MMDDYY) into calendar dates, computes Months since baseline
- Coerces weight columns to numeric (strips units/symbols), robust to 'NA', '—', '21 g', etc.
- Reshapes to long format
- MixedLM: random intercepts by default; optional random slopes via random_slopes=True
- Filters to mice with >= 2 timepoints for MixedLM; centers time to improve convergence
- Computes Δ weight per mouse (last − first) without GroupBy.apply warnings
- Exports tidy tables + model summary + Δ tables + multiple PNG plots
- Pure matplotlib (no seaborn), no colors specified

Usage
-----
python HFD_longitudinal_weights.py
# or from Python:
# from HFD_longitudinal_weights import main
# main(random_slopes=True)
"""

import os
import re
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf


# ----------------------------- Helpers -----------------------------

def _clean_colname(c: str) -> str:
    c = str(c).strip()
    c = re.sub(r"\s+", "_", c)
    c = c.replace("-", "_")
    return c

def _parse_mmddyy(sfx: str):
    """Parse a MMDDYY 6-char string to datetime(20YY)."""
    if not re.fullmatch(r"\d{6}", sfx):
        return None
    mm = int(sfx[0:2]); dd = int(sfx[2:4]); yy = int(sfx[4:6])
    year = 2000 + yy
    try:
        return datetime(year, mm, dd)
    except ValueError:
        return None

def _months_between(d1: datetime, d0: datetime) -> float:
    """Fractional months using average month length."""
    return (d1 - d0).days / 30.4375

def _to_numeric_series(s: pd.Series) -> pd.Series:
    """Strip non-numeric characters; coerce to float with NaN for bad cells."""
    s = s.astype(str).str.replace(r"[^\d\.\-]+", "", regex=True)
    return pd.to_numeric(s, errors="coerce")

def _sem(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return np.nan if x.size == 0 else x.std(ddof=1) / np.sqrt(x.size)


# ------------------------------ Main -------------------------------

def main(
    excel_path="../data/Mouse_HFD_GLP1_June2025_CohortB.xlsx",
    sheet_name="HFD",
    outdir="../results/hfd_results_final",
    id_candidates=("Animal_ID","MouseID","Mouse_Id","ID","Id","Mouse_ID"),
    sex_candidates=("Sex","SEX","sex","Mouse_Sex"),
    genotype_candidates=("Genotype","GENOTYPE","geno","ApoE","APOE"),
    group_candidates=("Group","GROUP","Diet_Group","HFD_Group","Treatment"),
    random_slopes=False
):
    os.makedirs(outdir, exist_ok=True)

    # ------------------ Load & clean ------------------
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    df.columns = [_clean_colname(c) for c in df.columns]

    # ------------------ Weight columns ----------------
    baseline_col = "AnimalWeight_060125"  # baseline = 0 months
    weight_cols = []
    if baseline_col in df.columns:
        weight_cols.append(baseline_col)
    for c in df.columns:
        if c.startswith("AnimalWeight_") and c != baseline_col:
            weight_cols.append(c)

    # Coerce weights to numeric
    nonnum_counts = {}
    for c in weight_cols:
        before_na = df[c].isna().sum()
        df[c] = _to_numeric_series(df[c])
        after_na = df[c].isna().sum()
        nonnum_counts[c] = max(0, after_na - before_na)  # for logging

    # ------------------ Dates & months ----------------
    col_to_date = {}
    for c in weight_cols:
        if c == baseline_col:
            col_to_date[c] = None
        else:
            m = re.search(r"AnimalWeight_(\d{6})$", c)
            col_to_date[c] = _parse_mmddyy(m.group(1)) if m else None

    # Earliest dated column (not the baseline) defines month=0 reference for dated cols
    dated = [d for d in col_to_date.values() if isinstance(d, datetime)]
    baseline_date = min(dated) if len(dated) > 0 else None

    col_to_months = {}
    for c, d in col_to_date.items():
        if c == baseline_col:
            col_to_months[c] = 0.0
        elif isinstance(d, datetime) and baseline_date is not None:
            col_to_months[c] = round(_months_between(d, baseline_date), 6)
        else:
            col_to_months[c] = None

    weight_cols = [c for c in weight_cols if col_to_months.get(c) is not None]

    # ------------------ IDs & covariates --------------
    animal_id_col = next((c for c in id_candidates if c in df.columns), None)
    if animal_id_col is None:
        animal_id_col = "Animal_ID_fabricated"
        df[animal_id_col] = [f"M{idx+1:03d}" for idx in range(len(df))]

    sex_col = next((c for c in sex_candidates if c in df.columns), None)
    genotype_col = next((c for c in genotype_candidates if c in df.columns), None)
    group_col = next((c for c in group_candidates if c in df.columns), None)

    # ------------------ Long format -------------------
    id_vars = [animal_id_col]
    for opt in [sex_col, genotype_col, group_col]:
        if opt and opt not in id_vars:
            id_vars.append(opt)

    long_df = df.melt(
        id_vars=id_vars,
        value_vars=weight_cols,
        var_name="Timepoint",
        value_name="Weight_g"
    ).copy()
    long_df["Months"] = long_df["Timepoint"].map(col_to_months)

    # Drop missing and sort
    long_df = long_df.dropna(subset=["Weight_g", "Months"]).reset_index(drop=True)
    long_df = long_df.sort_values([animal_id_col, "Months"]).reset_index(drop=True)

    # Save tidy
    tidy_path = os.path.join(outdir, "weights_long.csv")
    long_df.to_csv(tidy_path, index=False)

    # ------------------ Mixed model -------------------
    # Keep only mice with >= 2 distinct timepoints
    counts = long_df.groupby(animal_id_col)["Months"].nunique()
    keep_ids = counts[counts >= 2].index
    long_mixed = long_df[long_df[animal_id_col].isin(keep_ids)].copy()

    # Center time to help convergence
    long_mixed["Months_c"] = long_mixed["Months"] - long_mixed["Months"].mean()

    # Build formula using centered time
    terms = ["Months_c"]
    if sex_col is not None:
        terms += [f"C({sex_col})", f"Months_c:C({sex_col})"]
    if genotype_col is not None:
        terms += [f"C({genotype_col})", f"Months_c:C({genotype_col})"]
    if group_col is not None:
        terms += [f"C({group_col})", f"Months_c:C({group_col})"]
    formula = "Weight_g ~ " + " + ".join(terms)

    # Fit model if there's time variation
    if long_mixed["Months_c"].nunique() >= 2:
        try:
            model_type = "random_intercepts"
            if random_slopes:
                model_type = "random_intercepts_and_slopes"
                md = smf.mixedlm(
                    formula, data=long_mixed, groups=long_mixed[animal_id_col],
                    re_formula="~Months_c"
                )
            else:
                md = smf.mixedlm(
                    formula, data=long_mixed, groups=long_mixed[animal_id_col]
                )
            mdf = md.fit(method="lbfgs", maxiter=500, disp=False)
            header = f"MODEL USED: {model_type}\nFormula: {formula}\n\n"
            model_summary_text = header + mdf.summary().as_text()
        except Exception as e:
            model_summary_text = f"MixedLM failed with error:\n{e}\n\nFormula attempted: {formula}"
    else:
        model_summary_text = (
            "Insufficient distinct timepoints to estimate a slope after filtering."
        )

    with open(os.path.join(outdir, "mixedlm_summary.txt"), "w") as f:
        f.write(model_summary_text)

    # ------------------ Δ weight per mouse ------------
    # Use ONLY mice with >= 2 distinct timepoints for delta, based on sorted long_df
    sorted_df = long_df.sort_values([animal_id_col, "Months"]).copy()
    counts = sorted_df.groupby(animal_id_col)["Months"].nunique()
    keep_ids = counts[counts >= 2].index
    sorted_df = sorted_df[sorted_df[animal_id_col].isin(keep_ids)].copy()

    delta_tbl = sorted_df.groupby(animal_id_col)["Weight_g"].agg(start="first", end="last").reset_index()
    delta_tbl["Delta_g"] = delta_tbl["end"] - delta_tbl["start"]

    # ---- Attach covariates robustly (handle duplicate Animal IDs) ----
    meta_cols = [c for c in [sex_col, genotype_col, group_col] if c]
    
    if len(meta_cols):
        # Take the first non-null value per animal for each covariate
        agg_funcs = {c: (lambda s: s.dropna().iloc[0] if s.dropna().size else np.nan) for c in meta_cols}
        meta = (
            df[[animal_id_col] + meta_cols]
            .groupby(animal_id_col, as_index=False)
            .agg(agg_funcs)
        )
        delta_tbl = delta_tbl.merge(meta, on=animal_id_col, how="left")

    deltas = delta_tbl.rename(columns={"start": "Start_g", "end": "End_g"})
    deltas_path = os.path.join(outdir, "delta_by_mouse.csv")
    deltas.to_csv(deltas_path, index=False)

    # Group summaries for deltas
    for gcol in [genotype_col, sex_col, group_col]:
        if gcol and gcol in deltas.columns:
            summ = deltas.groupby(gcol)["Delta_g"].describe()
            summ.to_csv(os.path.join(outdir, f"delta_summary_by_{gcol}.csv"))

    # ------------------ Weights by timepoint ----------
    # Human-readable labels for timepoints
    def tp_label(tp):
        d = col_to_date.get(tp)
        if isinstance(d, datetime):
            return d.strftime("%m/%d/%y")
        if tp == baseline_col:
            return "06/01/25 (baseline)"
        return tp

    time_order = (
        long_df[["Timepoint", "Months"]]
        .drop_duplicates()
        .sort_values("Months")
    )

    tp_stats = (
        long_df.groupby("Timepoint")["Weight_g"]
        .agg(N="count", Mean="mean", SD="std", Median="median", Min="min", Max="max")
        .reset_index()
    )
    tp_stats = tp_stats.merge(time_order, on="Timepoint", how="left").sort_values("Months")
    tp_stats["Label"] = tp_stats["Timepoint"].map(tp_label)
    tp_stats_path = os.path.join(outdir, "weights_by_timepoint_summary.csv")
    tp_stats.to_csv(tp_stats_path, index=False)

    # Optional: by Genotype x Timepoint
    if genotype_col is not None:
        geno_tp_stats = (
            long_df.groupby([genotype_col, "Timepoint"])["Weight_g"]
            .agg(N="count", Mean="mean", SD="std", Median="median", Min="min", Max="max")
            .reset_index()
        )
        geno_tp_stats = geno_tp_stats.merge(time_order, on="Timepoint", how="left") \
                                     .sort_values(["Months", genotype_col])
        geno_tp_stats["Label"] = geno_tp_stats["Timepoint"].map(tp_label)
        geno_tp_stats_path = os.path.join(outdir, "weights_by_timepoint_by_genotype.csv")
        geno_tp_stats.to_csv(geno_tp_stats_path, index=False)

    # ------------------ Plots (PNG) -------------------
    # 1) Spaghetti per-mouse trajectories (first 50)
    plt.figure(figsize=(8, 6))
    for i, (mid, sub) in enumerate(long_df.groupby(animal_id_col)):
        if i >= 50:
            break
        sub = sub.sort_values("Months")
        plt.plot(sub["Months"], sub["Weight_g"], marker="o", alpha=0.4)
    plt.xlabel("Months since baseline")
    plt.ylabel("Weight (g)")
    plt.title("Per-Mouse Weight Trajectories (first 50)")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "spaghetti_first50.png"), dpi=300)
    plt.close()

    # 2) Δ scatter by Genotype
    if genotype_col and genotype_col in deltas.columns:
        vals_by_group = deltas.groupby(genotype_col)["Delta_g"].apply(list).to_dict()
        plt.figure(figsize=(8, 6))
        for xi, (g, vals) in enumerate(vals_by_group.items()):
            x = np.full(len(vals), xi, dtype=float)
            plt.scatter(x, vals, s=16, alpha=0.7)
            if len(vals):
                med = float(np.nanmedian(vals))
                plt.hlines(med, xi - 0.25, xi + 0.25)
        xticks = list(vals_by_group.keys())
        plt.xticks(range(len(xticks)), [str(k) for k in xticks], rotation=30)
        plt.ylabel("Δ Weight (g) (last − first)")
        plt.title("Weight Change by Genotype")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "delta_scatter_by_genotype.png"), dpi=300)
        plt.close()

    # 3) Δ scatter by Sex
    if sex_col and sex_col in deltas.columns:
        vals_by_group = deltas.groupby(sex_col)["Delta_g"].apply(list).to_dict()
        plt.figure(figsize=(8, 6))
        for xi, (g, vals) in enumerate(vals_by_group.items()):
            x = np.full(len(vals), xi, dtype=float)
            plt.scatter(x, vals, s=16, alpha=0.7)
            if len(vals):
                med = float(np.nanmedian(vals))
                plt.hlines(med, xi - 0.25, xi + 0.25)
        xticks = list(vals_by_group.keys())
        plt.xticks(range(len(xticks)), [str(k) for k in xticks], rotation=30)
        plt.ylabel("Δ Weight (g) (last − first)")
        plt.title("Weight Change by Sex")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "delta_scatter_by_sex.png"), dpi=300)
        plt.close()

    # 4) Boxplot of weights by timepoint (ordered)
    labels = [tp_label(tp) for tp in time_order["Timepoint"]]
    data_by_tp = [
        long_df.loc[long_df["Timepoint"] == tp, "Weight_g"].dropna().values
        for tp in time_order["Timepoint"]
    ]
    plt.figure(figsize=(10, 6))
    plt.boxplot(data_by_tp, showfliers=False)
    plt.xticks(range(1, len(labels) + 1), labels, rotation=30, ha="right")
    plt.xlabel("Timepoint")
    plt.ylabel("Weight (g)")
    plt.title("Weight Distribution by Timepoint")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "weights_by_timepoint_box.png"), dpi=300)
    plt.close()

    # 5) Mean ± SEM over Months
    mean_sem = (
        long_df.groupby("Timepoint")["Weight_g"]
        .agg(Mean="mean", SEM=_sem)
        .reset_index()
        .merge(time_order, on="Timepoint", how="left")
        .sort_values("Months")
    )
    plt.figure(figsize=(8, 6))
    plt.errorbar(mean_sem["Months"], mean_sem["Mean"], yerr=mean_sem["SEM"], marker="o", capsize=4)
    plt.xlabel("Months since baseline")
    plt.ylabel("Weight (g)")
    plt.title("Mean (± SEM) Weight Over Time")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "weights_over_time_mean_sem.png"), dpi=300)
    plt.close()
    
    
    vals_by_group = deltas.groupby(genotype_col)["Delta_g"].apply(list).to_dict()
    plt.figure(figsize=(8, 6))
    
    for xi, (g, vals) in enumerate(vals_by_group.items()):
        x = xi + 0.15 * np.random.randn(len(vals))  # jitter
        plt.scatter(x, vals, s=16, alpha=0.7)
        if len(vals):
            med = float(np.nanmedian(vals))
            plt.hlines(med, xi - 0.3, xi + 0.3, colors="black")
    
    xticks = list(vals_by_group.keys())
    plt.xticks(range(len(xticks)), [str(k) for k in xticks], rotation=30)
    plt.ylabel("Δ Weight (g) (last − first)")
    plt.title("Weight Change by Genotype (with jitter)")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "delta_scatter_by_genotype_jitter.png"), dpi=300)
    plt.close()



    # 6) Mean over time by Genotype (if present)
    if genotype_col is not None:
        mg = long_df.groupby([genotype_col, "Timepoint"]).agg(Mean=("Weight_g", "mean")).reset_index()
        mg = mg.merge(time_order, on="Timepoint", how="left").sort_values(["Months", genotype_col])
        plt.figure(figsize=(9, 6))
        for g, sub in mg.groupby(genotype_col):
            plt.plot(sub["Months"], sub["Mean"], marker="o", label=str(g))
        plt.xlabel("Months since baseline")
        plt.ylabel("Weight (g)")
        plt.title("Mean Weight Over Time by Genotype")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "weights_over_time_by_genotype.png"), dpi=300)
        plt.close()

    # -------------- Logs --------------
    with open(os.path.join(outdir, "coercion_log.txt"), "w") as f:
        f.write("Non-numeric -> NaN counts per weight column (after cleaning):\n")
        for k, v in nonnum_counts.items():
            f.write(f"{k}: {v}\n")

    print("Outputs written to:", outdir)


if __name__ == "__main__":
    main()
