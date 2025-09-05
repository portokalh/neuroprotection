#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HFD longitudinal weight analysis

- Expects Excel file with sheet "HFD"
- Uses these columns if present:
  AnimalWeight_Start, Initial Glucose, HFD_Start,
  AnimalWeight_070225, FoodWeight_020725, AnimalWeight_071125, AnimalWeight_081925
- Parses AnimalWeight_* date suffixes (MMDDYY) to calendar dates
- Computes Months since baseline (Start=0; earliest dated column = 0 months)
- Reshapes to long format
- Fits MixedLM with random intercept per Animal_ID
- Computes per-mouse delta (last - start)
- Saves tidy tables and plots
"""
import os, re, io
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

def main(
    excel_path="/mnt/data/Mouse_HFD_GLP1_June2025_CohortB.xlsx",
    sheet_name="HFD",
    outdir="/mnt/data/hfd_results_final",
    id_candidates=("Animal_ID","MouseID","Mouse_Id","ID","Id","Mouse_ID"),
    sex_candidates=("Sex","SEX","sex","Mouse_Sex"),
    genotype_candidates=("Genotype","GENOTYPE","geno","ApoE","APOE"),
    group_candidates=("Group","GROUP","Diet_Group","HFD_Group","Treatment")
):
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_excel(excel_path, sheet_name=sheet_name)

    def clean(c):
        c = str(c).strip()
        c = re.sub(r"\s+", "_", c)
        c = c.replace("-", "_")
        return c
    df.columns = [clean(c) for c in df.columns]

    # Identify columns
    weight_cols = []
    if "AnimalWeight_Start" in df.columns:
        weight_cols.append("AnimalWeight_Start")
    for c in df.columns:
        if c.startswith("AnimalWeight_") and c != "AnimalWeight_Start":
            weight_cols.append(c)

    # Map to dates/months
    def parse_mmddyy(sfx):
        if not re.fullmatch(r"\d{6}", sfx):
            return None
        mm = int(sfx[0:2]); dd = int(sfx[2:4]); yy = int(sfx[4:6])
        year = 2000 + yy
        try:
            return datetime(year, mm, dd)
        except ValueError:
            return None

    col_to_date = {}
    for c in weight_cols:
        if c == "AnimalWeight_Start":
            col_to_date[c] = None
        else:
            m = re.search(r"AnimalWeight_(\d{6})$", c)
            if m:
                col_to_date[c] = parse_mmddyy(m.group(1))
            else:
                col_to_date[c] = None

    dated = [d for d in col_to_date.values() if isinstance(d, datetime)]
    baseline_date = min(dated) if len(dated) > 0 else None

    def months_between(d1, d0):
        return (d1 - d0).days / 30.4375

    col_to_months = {}
    for c, d in col_to_date.items():
        if c == "AnimalWeight_Start":
            col_to_months[c] = 0.0
        elif isinstance(d, datetime) and baseline_date is not None:
            col_to_months[c] = round(months_between(d, baseline_date), 6)
        else:
            col_to_months[c] = None

    weight_cols = [c for c in weight_cols if col_to_months.get(c) is not None]

    # IDs & covariates
    animal_id_col = None
    for cand in id_candidates:
        if cand in df.columns:
            animal_id_col = cand; break
    if animal_id_col is None:
        animal_id_col = "Animal_ID_fabricated"
        df[animal_id_col] = [f"M{idx+1:03d}" for idx in range(len(df))]

    sex_col = next((c for c in sex_candidates if c in df.columns), None)
    genotype_col = next((c for c in genotype_candidates if c in df.columns), None)
    group_col = next((c for c in group_candidates if c in df.columns), None)

    # Long format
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
    long_df = long_df.dropna(subset=["Weight_g","Months"]).reset_index(drop=True)
    long_df = long_df.sort_values([animal_id_col, "Months"]).reset_index(drop=True)

    tidy_path = os.path.join(outdir, "weights_long.csv")
    long_df.to_csv(tidy_path, index=False)

    # Mixed model (random intercept)
    distinct_months = long_df["Months"].nunique()
    terms = ["Months"]
    if sex_col is not None:
        terms += [f"C({sex_col})", f"Months:C({sex_col})"]
    if genotype_col is not None:
        terms += [f"C({genotype_col})", f"Months:C({genotype_col})"]
    if group_col is not None:
        terms += [f"C({group_col})", f"Months:C({group_col})"]
    formula = "Weight_g ~ " + " + ".join(terms)

    if distinct_months >= 2:
        try:
            md = smf.mixedlm(formula, data=long_df, groups=long_df[animal_id_col])
            mdf = md.fit(method="lbfgs", maxiter=200, disp=False)
            model_summary_text = mdf.summary().as_text()
        except Exception as e:
            model_summary_text = f"MixedLM failed with error:\\n{e}\\n\\nFormula attempted: {formula}"
    else:
        model_summary_text = (
            "Insufficient distinct timepoints to estimate a slope. "
            f"Detected {distinct_months} unique Months values."
        )
    with open(os.path.join(outdir, "mixedlm_summary.txt"), "w") as f:
        f.write(model_summary_text)

    # ---- Delta weight per mouse (last - start) ----
    # For each mouse, take earliest Months as baseline and last Months as follow-up
    def delta_for_sub(sub):
        sub = sub.sort_values("Months")
        return sub["Weight_g"].iloc[-1] - sub["Weight_g"].iloc[0]

    deltas = long_df.groupby(animal_id_col).apply(delta_for_sub).reset_index(name="Delta_g")

    # Attach covariates for grouping summaries
    covars = {}
    if sex_col: covars[sex_col] = df.set_index(animal_id_col)[sex_col]
    if genotype_col: covars[genotype_col] = df.set_index(animal_id_col)[genotype_col]
    if group_col: covars[group_col] = df.set_index(animal_id_col)[group_col]
    for name, mapping in covars.items():
        deltas[name] = deltas[animal_id_col].map(mapping.to_dict())

    deltas_path = os.path.join(outdir, "delta_by_mouse.csv")
    deltas.to_csv(deltas_path, index=False)

    # Group summaries (if covariates exist)
    group_summary_paths = []
    for gcol in [genotype_col, sex_col, group_col]:
        if gcol and gcol in deltas.columns:
            summ = deltas.groupby(gcol)["Delta_g"].describe()
            p = os.path.join(outdir, f"delta_summary_by_{gcol}.csv")
            summ.to_csv(p); group_summary_paths.append(p)

    # ---- Plots ----
    # 1) Spaghetti per-mouse trajectories (first 50)
    plt.figure(figsize=(8,6))
    for i, (mid, sub) in enumerate(long_df.groupby(animal_id_col)):
        if i >= 50: break
        sub = sub.sort_values("Months")
        plt.plot(sub["Months"], sub["Weight_g"], marker="o", alpha=0.4)
    plt.xlabel("Months since baseline")
    plt.ylabel("Weight (g)")
    plt.title("Per-Mouse Weight Trajectories (first 50)")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "spaghetti_first50.png"), dpi=200)
    plt.close()

    # 2) Delta scatter by Genotype (if present)
    if genotype_col and genotype_col in deltas.columns:
        vals_by_group = deltas.groupby(genotype_col)["Delta_g"].apply(list).to_dict()
        plt.figure(figsize=(8,6))
        for xi, (g, vals) in enumerate(vals_by_group.items()):
            x = np.full(len(vals), xi, dtype=float)
            plt.scatter(x, vals, s=16, alpha=0.7)
            med = float(np.median(vals)) if len(vals) else np.nan
            plt.hlines(med, xi-0.25, xi+0.25)
        xticks = list(vals_by_group.keys())
        plt.xticks(range(len(xticks)), [str(x) for x in xticks], rotation=30)
        plt.ylabel("Δ Weight (g) (last − start)")
        plt.title("Weight Change by Genotype")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "delta_scatter_by_genotype.png"), dpi=200)
        plt.close()

    # 3) Delta scatter by Sex (if present)
    if sex_col and sex_col in deltas.columns:
        vals_by_group = deltas.groupby(sex_col)["Delta_g"].apply(list).to_dict()
        plt.figure(figsize=(8,6))
        for xi, (g, vals) in enumerate(vals_by_group.items()):
            x = np.full(len(vals), xi, dtype=float)
            plt.scatter(x, vals, s=16, alpha=0.7)
            med = float(np.median(vals)) if len(vals) else np.nan
            plt.hlines(med, xi-0.25, xi+0.25)
        xticks = list(vals_by_group.keys())
        plt.xticks(range(len(xticks)), [str(x) for x in xticks], rotation=30)
        plt.ylabel("Δ Weight (g) (last − start)")
        plt.title("Weight Change by Sex")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "delta_scatter_by_sex.png"), dpi=200)
        plt.close()

    # Report
    with open(os.path.join(outdir, "run_report.txt"), "w") as f:
        f.write("Weights long: " + tidy_path + "\n")
        f.write("Model summary: " + os.path.join(outdir, "mixedlm_summary.txt") + "\n")
        f.write("Deltas by mouse: " + deltas_path + "\n")
        for p in group_summary_paths:
            f.write("Group summary: " + p + "\n")
        f.write("Plots saved in: " + outdir + "\n")

if __name__ == "__main__":
    main()
