#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HFD longitudinal weight analysis (publication-ready)

Adds:
- Per-animal inclusion audit (CSV)
- Violin + raw points + median for Δ-weight (by genotype; by sex; sex×genotype)
- Longitudinal mean curves with 95% CI (overall, per-genotype)
- Longitudinal mean curves with SE bars (all genotypes together; all sexes together)
- Pure matplotlib, no seaborn, no explicit colors

Usage
-----
python HFD_longitudinal_weights.py
# or:
# from HFD_longitudinal_weights import main
# main(random_slopes=True)
"""

# ----------------------------- Imports -----------------------------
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
    outdir="../results/hfd_results_090525",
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
        before_na = df[c].isna().sum() if c in df.columns else 0
        if c in df.columns:
            df[c] = _to_numeric_series(df[c])
            after_na = df[c].isna().sum()
            nonnum_counts[c] = max(0, after_na - before_na)
        else:
            nonnum_counts[c] = None

    # ------------------ Dates & months ----------------
    col_to_date = {}
    for c in weight_cols:
        if c == baseline_col:
            col_to_date[c] = None
        else:
            m = re.search(r"AnimalWeight_(\d{6})$", c)
            col_to_date[c] = _parse_mmddyy(m.group(1)) if m else None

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

    # keep only timepoints where Months is known (baseline or parsable date)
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

    # ------------------ AUDIT: animal inclusion/exclusion -------------------
    all_animals = set(df[animal_id_col].astype(str))
    any_weight_cols = [c for c in df.columns if c.startswith("AnimalWeight_")]
    if any_weight_cols:
        any_weight_numeric = df[any_weight_cols].apply(
            lambda s: pd.to_numeric(
                s.astype(str).str.replace(r"[^\d\.\-]+","", regex=True),
                errors="coerce"
            )
        )
        animals_with_any_weight = set(
            df.loc[any_weight_numeric.notna().any(axis=1), animal_id_col].astype(str)
        )
    else:
        animals_with_any_weight = set()

    animals_in_long = set(long_df[animal_id_col].astype(str))
    counts = long_df.groupby(animal_id_col)["Months"].nunique()
    keep_ids = set(counts[counts >= 2].index.astype(str))

    audit_rows = []
    for a in sorted(all_animals):
        if a not in animals_with_any_weight:
            status = "No numeric weight in any AnimalWeight_* column"
        elif a not in animals_in_long:
            status = "Has numeric weight but dropped (Months missing or Weight NA)"
        elif a not in keep_ids:
            status = "Only 1 distinct timepoint (excluded from MixedLM/Δ)"
        else:
            status = "Included in MixedLM and Δ"
        audit_rows.append({animal_id_col: a, "Status": status})
    audit_df = pd.DataFrame(audit_rows)
    audit_path = os.path.join(outdir, "animal_audit.csv")
    audit_df.to_csv(audit_path, index=False)

    # ------------------ Mixed model -------------------
    counts = long_df.groupby(animal_id_col)["Months"].nunique()
    keep_ids_idx = counts[counts >= 2].index
    long_mixed = long_df[long_df[animal_id_col].isin(keep_ids_idx)].copy()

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
            if random_slopes:
                md = smf.mixedlm(
                    formula, data=long_mixed, groups=long_mixed[animal_id_col],
                    re_formula="~Months_c"
                )
            else:
                md = smf.mixedlm(
                    formula, data=long_mixed, groups=long_mixed[animal_id_col]
                )
            mdf = md.fit(method="lbfgs", maxiter=500, disp=False)
            header = f"MODEL USED: {'random_intercepts_and_slopes' if random_slopes else 'random_intercepts'}\nFormula: {formula}\n\n"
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
    sorted_df = long_df.sort_values([animal_id_col, "Months"]).copy()
    counts2 = sorted_df.groupby(animal_id_col)["Months"].nunique()
    keep_ids2 = counts2[counts2 >= 2].index
    sorted_df = sorted_df[sorted_df[animal_id_col].isin(keep_ids2)].copy()

    delta_tbl = sorted_df.groupby(animal_id_col)["Weight_g"].agg(start="first", end="last").reset_index()
    delta_tbl["Delta_g"] = delta_tbl["end"] - delta_tbl["start"]

    # ---- Attach covariates robustly (handle duplicate Animal IDs) ----
    meta_cols = [c for c in [sex_col, genotype_col, group_col] if c]
    if len(meta_cols):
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
        
        
        
        
    
        
    
    
    
    # ------------------ LRT "ANOVA"-style tests for time -------------------
    # ------------------ LRT "ANOVA"-style tests for time (robust) -------------------
    from scipy.stats import chi2
    import warnings
    
    # (A) Robust pre-processing: standardize time & drop unused factor levels
    #    (standardizing improves conditioning for optimizers & Hessian)
    mn = long_mixed["Months"].mean()
    sd = long_mixed["Months"].std(ddof=0)
    if sd > 0:
        long_mixed["Months_c"] = (long_mixed["Months"] - mn) / sd
    else:
        long_mixed["Months_c"] = long_mixed["Months"] - mn  # fallback, but sd==0 means no variation anyway
    
    for fac in [sex_col, genotype_col, group_col]:
        if fac is not None and fac in long_mixed.columns:
            if not pd.api.types.is_categorical_dtype(long_mixed[fac]):
                long_mixed[fac] = long_mixed[fac].astype("category")
            long_mixed[fac] = long_mixed[fac].cat.remove_unused_categories()
    
    def _fit_mixed(formula, data, groups, re_formula=None, reml=False, maxiter=800):
        """
        Try several strategies to avoid singular Hessian failures:
        1) lbfgs
        2) lbfgs + use_sqrt=True (alternative parameterization)
        3) random-intercepts only (if re_formula was slopes)
        4) Nelder–Mead (nm) derivative-free
        Returns a fitted model or raises the last exception.
        """
        last_err = None
        # try 1: lbfgs
        try:
            md = smf.mixedlm(formula, data=data, groups=groups, re_formula=re_formula)
            return md.fit(method="lbfgs", reml=reml, maxiter=maxiter, disp=False)
        except Exception as e:
            last_err = e
        # try 2: lbfgs + use_sqrt
        try:
            md = smf.mixedlm(formula, data=data, groups=groups, re_formula=re_formula, use_sqrt=True)
            return md.fit(method="lbfgs", reml=reml, maxiter=maxiter, disp=False)
        except Exception as e:
            last_err = e
        # try 3: random-intercepts only if we had slopes
        if re_formula is not None:
            try:
                md = smf.mixedlm(formula, data=data, groups=groups)  # re_formula=None
                return md.fit(method="lbfgs", reml=reml, maxiter=maxiter, disp=False)
            except Exception as e:
                last_err = e
            try:
                md = smf.mixedlm(formula, data=data, groups=groups, use_sqrt=True)
                return md.fit(method="lbfgs", reml=reml, maxiter=maxiter, disp=False)
            except Exception as e:
                last_err = e
        # try 4: Nelder–Mead
        try:
            md = smf.mixedlm(formula, data=data, groups=groups, re_formula=re_formula)
            return md.fit(method="nm", reml=reml, maxiter=maxiter, disp=False)
        except Exception as e:
            last_err = e
        # give up
        raise last_err
    
    def _lrt(full_fit, red_fit):
        lr = 2.0 * (full_fit.llf - red_fit.llf)
        # use df_modelwc (total number of "working" parameters)
        df = int(full_fit.df_modelwc - red_fit.df_modelwc)
        p = chi2.sf(lr, df) if df > 0 else np.nan
        return float(lr), df, float(p)
    
    # Build FULL formula (mirrors your previous MixedLM structure, but using standardized Months_c)
    _terms = ["Months_c"]
    if sex_col is not None:
        _terms += [f"C({sex_col})", f"Months_c:C({sex_col})"]
    if genotype_col is not None:
        _terms += [f"C({genotype_col})", f"Months_c:C({genotype_col})"]
    if group_col is not None:
        _terms += [f"C({group_col})", f"Months_c:C({group_col})"]
    full_formula = "Weight_g ~ " + " + ".join(_terms)
    
    # random-effects structure: mirror user's choice; we'll still fallback inside _fit_mixed if needed
    _re_formula = "~Months_c" if random_slopes else None
    
    # Fit FULL with ML (reml=False) for LRT validity
    fit_full = _fit_mixed(full_formula, data=long_mixed, groups=long_mixed[animal_id_col],
                          re_formula=_re_formula, reml=False)
    
    # ----- Test 1: TIME main effect (drop Months_c + all interactions containing it)
    drop_terms = ["Months_c"]
    if sex_col is not None:
        drop_terms.append(f"Months_c:C({sex_col})")
    if genotype_col is not None:
        drop_terms.append(f"Months_c:C({genotype_col})")
    if group_col is not None:
        drop_terms.append(f"Months_c:C({group_col})")
    
    red_terms_time = [t for t in _terms if t not in drop_terms]
    reduced_time_formula = "Weight_g ~ " + " + ".join(red_terms_time) if red_terms_time else "Weight_g ~ 1"
    fit_red_time = _fit_mixed(reduced_time_formula, data=long_mixed, groups=long_mixed[animal_id_col],
                              re_formula=_re_formula, reml=False)
    chi2_time, df_time, p_time = _lrt(fit_full, fit_red_time)
    
    # ----- Test 2: TIME×GENOTYPE (if present)
    chi2_mxg = df_mxg = p_mxg = np.nan
    if genotype_col is not None:
        inter_g = f"Months_c:C({genotype_col})"
        if inter_g in _terms:
            red_terms_mxg = [t for t in _terms if t != inter_g]
            reduced_mxg_formula = "Weight_g ~ " + " + ".join(red_terms_mxg)
            fit_red_mxg = _fit_mixed(reduced_mxg_formula, data=long_mixed, groups=long_mixed[animal_id_col],
                                     re_formula=_re_formula, reml=False)
            chi2_mxg, df_mxg, p_mxg = _lrt(fit_full, fit_red_mxg)
    
    # ----- Test 3: TIME×SEX (if present)
    chi2_mxs = df_mxs = p_mxs = np.nan
    if sex_col is not None:
        inter_s = f"Months_c:C({sex_col})"
        if inter_s in _terms:
            red_terms_mxs = [t for t in _terms if t != inter_s]
            reduced_mxs_formula = "Weight_g ~ " + " + ".join(red_terms_mxs)
            fit_red_mxs = _fit_mixed(reduced_mxs_formula, data=long_mixed, groups=long_mixed[animal_id_col],
                                     re_formula=_re_formula, reml=False)
            chi2_mxs, df_mxs, p_mxs = _lrt(fit_full, fit_red_mxs)
    
    # ----- Save results
    anova_rows = [
        {"Effect": "Time (Months_c)", "Chi2": chi2_time, "df": df_time, "p": p_time,
         "FullFormula": full_formula, "ReducedFormula": reduced_time_formula},
    ]
    if genotype_col is not None:
        anova_rows.append({"Effect": "Time×Genotype", "Chi2": chi2_mxg, "df": df_mxg, "p": p_mxg,
                           "FullFormula": full_formula,
                           "ReducedFormula": reduced_mxg_formula if 'reduced_mxg_formula' in locals() else ""})
    if sex_col is not None:
        anova_rows.append({"Effect": "Time×Sex", "Chi2": chi2_mxs, "df": df_mxs, "p": p_mxs,
                           "FullFormula": full_formula,
                           "ReducedFormula": reduced_mxs_formula if 'reduced_mxs_formula' in locals() else ""})
    
    anova_df = pd.DataFrame(anova_rows)
    anova_csv = os.path.join(outdir, "mixedlm_lrt_anova.csv")
    anova_df.to_csv(anova_csv, index=False)
    
    with open(os.path.join(outdir, "mixedlm_summary.txt"), "a") as f:
        f.write("\n\n=== LRT 'ANOVA' on MixedLM (robust ML fits) ===\n")
        for r in anova_rows:
            f.write(f"{r['Effect']}: chi2={r['Chi2']:.3f}, df={r['df']}, p={r['p']:.6f}\n")
        f.write("(Time test drops Months and all interactions containing it; models refit with ML.)\n")

        

    ###############
    # ------------------ Δ-weight OLS + ANOVA (Type II + optional Type III) ------------------
    from statsmodels.formula.api import ols
    from statsmodels.stats.anova import anova_lm
    
    # Work on a clean copy; drop rows without Delta or factors
    d_deltas = deltas.copy()
    d_deltas = d_deltas.dropna(subset=["Delta_g"]).reset_index(drop=True)
    
    # Cast factors to categories and drop unused levels
    fac_list = []
    if genotype_col and genotype_col in d_deltas.columns:
        d_deltas[genotype_col] = d_deltas[genotype_col].astype("category")
        d_deltas[genotype_col] = d_deltas[genotype_col].cat.remove_unused_categories()
        fac_list.append(genotype_col)
    if sex_col and sex_col in d_deltas.columns:
        d_deltas[sex_col] = d_deltas[sex_col].astype("category")
        d_deltas[sex_col] = d_deltas[sex_col].cat.remove_unused_categories()
        fac_list.append(sex_col)
    
    # Build formula dynamically
    # Start with intercept-only; add main effects and interaction if both present
    if len(fac_list) == 0:
        delta_formula = "Delta_g ~ 1"
    elif len(fac_list) == 1:
        f = fac_list[0]
        delta_formula = f"Delta_g ~ C({f})"
    else:
        # two or more: keep first two (Genotype, Sex); you can extend if you add Group later
        f1, f2 = fac_list[0], fac_list[1]
        delta_formula = f"Delta_g ~ C({f1}) * C({f2})"
    
    # Fit OLS
    delta_ols = ols(delta_formula, data=d_deltas).fit()
    
    # Type II ANOVA (good default for unbalanced designs)
    anova2 = anova_lm(delta_ols, typ=2)
    
    # Effect sizes: eta^2 and partial eta^2
    ss_total = anova2["sum_sq"].sum()
    ss_error = float(anova2.loc["Residual", "sum_sq"])
    eta2 = []
    peta2 = []
    for idx, row in anova2.iterrows():
        if idx == "Residual":
            eta2.append(np.nan)
            peta2.append(np.nan)
        else:
            ss_eff = float(row["sum_sq"])
            eta2.append(ss_eff / ss_total if ss_total > 0 else np.nan)
            peta2.append(ss_eff / (ss_eff + ss_error) if (ss_eff + ss_error) > 0 else np.nan)
    
    anova2["eta_sq"] = eta2
    anova2["partial_eta_sq"] = peta2
    
    # Save Type II ANOVA
    delta_anova2_csv = os.path.join(outdir, "delta_anova_type2.csv")
    anova2.to_csv(delta_anova2_csv)
    
    # Save OLS summary
    with open(os.path.join(outdir, "delta_ols_summary.txt"), "w") as f:
        f.write(delta_ols.summary().as_text())
        f.write("\n\nFormula used: " + delta_formula + "\n")
    
    # Append a quick summary to the main summary file
    with open(os.path.join(outdir, "mixedlm_summary.txt"), "a") as f:
        f.write("\n\n=== Δ-weight OLS + Type II ANOVA ===\n")
        f.write(f"Formula: {delta_formula}\n")
        f.write(anova2.to_string())
        f.write("\n(Effect sizes: eta_sq = SS_effect/SS_total; partial_eta_sq = SS_effect/(SS_effect+SS_error))\n")
    
    # -------- Optional: Type III ANOVA with sum-to-zero contrasts (if you want it, reviewers may ask)
    # This uses Sum contrasts for factors so Type III tests are interpretable.
    # If anything fails (e.g., too sparse), we just skip Type III.
    try:
        from patsy.contrasts import Sum
        # Rebuild a Type III model only if we had at least one factor
        if len(fac_list) >= 1:
            # Build a matching formula but explicitly set Sum contrasts on factors in C()
            if len(fac_list) == 1:
                f = fac_list[0]
                delta_formula_t3 = f"Delta_g ~ C({f}, Sum)"
            else:
                f1, f2 = fac_list[0], fac_list[1]
                delta_formula_t3 = f"Delta_g ~ C({f1}, Sum) * C({f2}, Sum)"
    
            delta_ols_t3 = ols(delta_formula_t3, data=d_deltas).fit()
            anova3 = anova_lm(delta_ols_t3, typ=3)  # Type III
    
            # Effect sizes for Type III: use the same definitions
            ss_total3 = anova3.loc[anova3.index != "Residual", "sum_sq"].sum() + float(anova3.loc["Residual", "sum_sq"])
            ss_error3 = float(anova3.loc["Residual", "sum_sq"])
            eta2_3 = []
            peta2_3 = []
            for idx, row in anova3.iterrows():
                if idx == "Residual":
                    eta2_3.append(np.nan); peta2_3.append(np.nan)
                else:
                    ss_eff = float(row["sum_sq"])
                    eta2_3.append(ss_eff / ss_total3 if ss_total3 > 0 else np.nan)
                    peta2_3.append(ss_eff / (ss_eff + ss_error3) if (ss_eff + ss_error3) > 0 else np.nan)
            anova3["eta_sq"] = eta2_3
            anova3["partial_eta_sq"] = peta2_3
    
            delta_anova3_csv = os.path.join(outdir, "delta_anova_type3.csv")
            anova3.to_csv(delta_anova3_csv)
    
            with open(os.path.join(outdir, "mixedlm_summary.txt"), "a") as f:
                f.write("\n\n=== Δ-weight OLS + Type III ANOVA (Sum contrasts) ===\n")
                f.write(f"Formula: {delta_formula_t3}\n")
                f.write(anova3.to_string())
                f.write("\n")
    except Exception as e:
        with open(os.path.join(outdir, "mixedlm_summary.txt"), "a") as f:
            f.write("\n\n[Type III ANOVA skipped due to error: " + str(e) + "]\n")

    
    
    # ------------------ Δ-weight post-hoc tests (Tukey HSD) ------------------
    from statsmodels.stats.multicomp import MultiComparison
    
    def _tukey_to_df(tukey_res):
        # Convert summary table to DataFrame
        tbl = tukey_res.summary()
        df = pd.DataFrame(tbl.data[1:], columns=tbl.data[0])
        # try to coerce numeric columns
        for col in ["meandiff","p-adj","lower","upper"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "reject" in df.columns:
            df["reject"] = df["reject"].astype(str)
        return df
    
    def _save_tukey(y, groups, outfile_prefix):
        try:
            mc = MultiComparison(y, groups)
            res = mc.tukeyhsd()
            df_out = _tukey_to_df(res)
            csv_path = os.path.join(outdir, f"{outfile_prefix}.csv")
            df_out.to_csv(csv_path, index=False)
            # also write text summary
            with open(os.path.join(outdir, f"{outfile_prefix}.txt"), "w") as f:
                f.write(res.summary().as_text())
            return True
        except Exception as e:
            with open(os.path.join(outdir, f"{outfile_prefix}_ERROR.txt"), "w") as f:
                f.write(str(e))
            return False
    
    # clean copy with required columns
    _Δ = deltas.dropna(subset=["Delta_g"]).copy()
    
    # 1) Tukey across Genotype (if available and >=2 levels)
    if genotype_col and genotype_col in _Δ.columns:
        levs = _Δ[genotype_col].dropna().unique()
        if len(levs) >= 2:
            _save_tukey(_Δ["Delta_g"].values, _Δ[genotype_col].astype(str).values,
                        "delta_tukey_by_genotype")
    
    # 2) Tukey across Sex (if available and >=2 levels)
    if sex_col and sex_col in _Δ.columns:
        levs = _Δ[sex_col].dropna().unique()
        if len(levs) >= 2:
            _save_tukey(_Δ["Delta_g"].values, _Δ[sex_col].astype(str).values,
                        "delta_tukey_by_sex")
    
    # 3) Tukey across combined Genotype×Sex groups (if both present)
    if genotype_col and sex_col and (genotype_col in _Δ.columns) and (sex_col in _Δ.columns):
        combo = _Δ[genotype_col].astype(str) + "|" + _Δ[sex_col].astype(str)
        if combo.nunique() >= 2:
            _save_tukey(_Δ["Delta_g"].values, combo.values,
                        "delta_tukey_by_genotypeXsex")
    
        # 3a) Simple-effects: within each Sex, compare Genotypes
        for sex_level, sub in _Δ.groupby(sex_col):
            if sub[genotype_col].nunique() >= 2:
                _save_tukey(sub["Delta_g"].values,
                            sub[genotype_col].astype(str).values,
                            f"delta_tukey_genotype_within_sex_{str(sex_level)}".replace(" ", "_"))
    
        # 3b) Simple-effects: within each Genotype, compare Sex
        for geno_level, sub in _Δ.groupby(genotype_col):
            if sub[sex_col].nunique() >= 2:
                _save_tukey(sub["Delta_g"].values,
                            sub[sex_col].astype(str).values,
                            f"delta_tukey_sex_within_genotype_{str(geno_level)}".replace(" ", "_"))

    
    
    
    
    # ------------------ Diagnostics: MixedLM (longitudinal) ------------------
    import scipy.stats as stats
    
    try:
        # Residuals & fitted from the ML-fitted full model used in LRTs
        resid_m = np.asarray(fit_full.resid, dtype=float)
        fitted_m = np.asarray(fit_full.fittedvalues, dtype=float)
    
        # 1) Residuals vs Fitted
        plt.figure(figsize=(8,6))
        plt.scatter(fitted_m, resid_m, s=14, alpha=0.7)
        plt.axhline(0.0)
        plt.xlabel("Fitted values")
        plt.ylabel("Residuals")
        plt.title("MixedLM Residuals vs Fitted")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "mixedlm_resid_vs_fitted.png"), dpi=300)
        plt.close()
    
        # 2) Q-Q plot of residuals
        (osm, osr), (slope, intercept, r) = stats.probplot(resid_m, dist="norm")
        plt.figure(figsize=(8,6))
        plt.scatter(osm, osr, s=14, alpha=0.7)
        # reference line
        xline = np.linspace(np.nanmin(osm), np.nanmax(osm), 100)
        plt.plot(xline, intercept + slope * xline)
        plt.xlabel("Theoretical quantiles")
        plt.ylabel("Ordered residuals")
        plt.title("MixedLM Residuals Q–Q")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "mixedlm_resid_qq.png"), dpi=300)
        plt.close()
    
        # 3) Histogram of residuals
        plt.figure(figsize=(8,6))
        plt.hist(resid_m, bins=20)
        plt.xlabel("Residual")
        plt.ylabel("Count")
        plt.title("MixedLM Residuals Histogram")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "mixedlm_resid_hist.png"), dpi=300)
        plt.close()
    
        # Optional: random intercepts distribution (if present)
        try:
            re_df = fit_full.random_effects  # dict: id -> Series
            re_vals = []
            for k, v in re_df.items():
                # v can be array-like; take first element (intercept) if present
                try:
                    re_vals.append(float(np.asarray(v)[0]))
                except Exception:
                    pass
            if len(re_vals) > 0:
                plt.figure(figsize=(8,6))
                plt.hist(np.asarray(re_vals, dtype=float), bins=20)
                plt.xlabel("Random intercept estimate")
                plt.ylabel("Count")
                plt.title("MixedLM Random Intercepts Histogram")
                plt.tight_layout()
                plt.savefig(os.path.join(outdir, "mixedlm_random_intercepts_hist.png"), dpi=300)
                plt.close()
        except Exception:
            pass
    
    except Exception as e:
        with open(os.path.join(outdir, "mixedlm_diagnostics_ERROR.txt"), "w") as f:
            f.write(str(e))
    
    
    # ------------------ Diagnostics: Δ-weight OLS ------------------
    try:
        resid_o = np.asarray(delta_ols.resid, dtype=float)
        fitted_o = np.asarray(delta_ols.fittedvalues, dtype=float)
    
        # 1) Residuals vs Fitted
        plt.figure(figsize=(8,6))
        plt.scatter(fitted_o, resid_o, s=14, alpha=0.7)
        plt.axhline(0.0)
        plt.xlabel("Fitted values")
        plt.ylabel("Residuals")
        plt.title("Δ-weight OLS Residuals vs Fitted")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "delta_ols_resid_vs_fitted.png"), dpi=300)
        plt.close()
    
        # 2) Q-Q plot
        (osm, osr), (slope, intercept, r) = stats.probplot(resid_o, dist="norm")
        plt.figure(figsize=(8,6))
        plt.scatter(osm, osr, s=14, alpha=0.7)
        xline = np.linspace(np.nanmin(osm), np.nanmax(osm), 100)
        plt.plot(xline, intercept + slope * xline)
        plt.xlabel("Theoretical quantiles")
        plt.ylabel("Ordered residuals")
        plt.title("Δ-weight OLS Residuals Q–Q")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "delta_ols_resid_qq.png"), dpi=300)
        plt.close()
    
        # 3) Histogram
        plt.figure(figsize=(8,6))
        plt.hist(resid_o, bins=20)
        plt.xlabel("Residual")
        plt.ylabel("Count")
        plt.title("Δ-weight OLS Residuals Histogram")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "delta_ols_resid_hist.png"), dpi=300)
        plt.close()
    
    except Exception as e:
        with open(os.path.join(outdir, "delta_ols_diagnostics_ERROR.txt"), "w") as f:
            f.write(str(e))

    
    ##############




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

    # 2) Δ violin by Genotype (with raw points + median)
    if genotype_col and genotype_col in deltas.columns:
        groups = [g for g, _ in deltas.groupby(genotype_col)]
        data = [deltas.loc[deltas[genotype_col]==g, "Delta_g"].dropna().values for g in groups]

        plt.figure(figsize=(8, 6))
        plt.violinplot(data, showmeans=False, showmedians=False, showextrema=False)
        for i, vals in enumerate(data, start=1):
            if len(vals):
                x = np.full(len(vals), i, dtype=float)
                plt.scatter(x, vals, s=12, alpha=0.6)
                med = float(np.nanmedian(vals))
                plt.hlines(med, i-0.25, i+0.25)
        plt.xticks(range(1, len(groups)+1), [str(g) for g in groups], rotation=30)
        plt.ylabel("Δ Weight (g) (last − first)")
        plt.title("Weight Change by Genotype (Violin + raw points)")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "delta_violin_by_genotype.png"), dpi=300)
        plt.close()

    # 3) Δ violin by Sex (with raw points + median)
    if sex_col and sex_col in deltas.columns:
        groups = [s for s, _ in deltas.groupby(sex_col)]
        data = [deltas.loc[deltas[sex_col]==s, "Delta_g"].dropna().values for s in groups]

        plt.figure(figsize=(8, 6))
        plt.violinplot(data, showmeans=False, showmedians=False, showextrema=False)
        for i, vals in enumerate(data, start=1):
            if len(vals):
                x = np.full(len(vals), i, dtype=float)
                plt.scatter(x, vals, s=12, alpha=0.6)
                med = float(np.nanmedian(vals))
                plt.hlines(med, i-0.25, i+0.25)
        plt.xticks(range(1, len(groups)+1), [str(s) for s in groups], rotation=30)
        plt.ylabel("Δ Weight (g) (last − first)")
        plt.title("Weight Change by Sex (Violin + raw points)")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "delta_violin_by_sex.png"), dpi=300)
        plt.close()

    # 4) Longitudinal mean ± 95% CI (overall)
    agg = long_df.groupby("Months")["Weight_g"].agg(Mean="mean", SEM=_sem).reset_index()
    agg["CI"] = 1.96 * agg["SEM"]
    x = agg["Months"].astype(float).values
    mean = agg["Mean"].astype(float).values
    ci = agg["CI"].astype(float).values
    plt.figure(figsize=(8, 6))
    plt.plot(x, mean, marker="o")
    plt.fill_between(x, mean-ci, mean+ci, alpha=0.2)
    plt.xlabel("Months since baseline")
    plt.ylabel("Weight (g)")
    plt.title("Mean Weight Over Time with 95% CI")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "weights_over_time_mean_95ci_band.png"), dpi=300)
    plt.close()

    # 5) Longitudinal mean ± 95% CI (per genotype; one figure per genotype)
    if genotype_col:
        for g, sub in long_df.groupby(genotype_col):
            agg_g = sub.groupby("Months")["Weight_g"].agg(Mean="mean", SEM=_sem).reset_index()
            if agg_g.empty:
                continue
            agg_g["CI"] = 1.96 * agg_g["SEM"]
            xg = agg_g["Months"].astype(float).values
            meang = agg_g["Mean"].astype(float).values
            cig = agg_g["CI"].astype(float).values
            plt.figure(figsize=(8, 6))
            plt.plot(xg, meang, marker="o", label=str(g))
            plt.fill_between(xg, meang-cig, meang+cig, alpha=0.2)
            plt.xlabel("Months since baseline")
            plt.ylabel("Weight (g)")
            plt.title(f"Mean Weight Over Time with 95% CI — {g}")
            plt.tight_layout()
            fname = f"weights_over_time_mean_95ci_band_{str(g)}.png".replace(" ", "_")
            plt.savefig(os.path.join(outdir, fname), dpi=300)
            plt.close()

    # 6) Longitudinal mean ± SE (all genotypes on one figure)
    if genotype_col:
        plt.figure(figsize=(9, 6))
        for g, sub in long_df.groupby(genotype_col):
            agg_g = sub.groupby("Months")["Weight_g"].agg(Mean="mean", SEM=_sem).reset_index()
            if agg_g.empty:
                continue
            xg = agg_g["Months"].astype(float).values
            meang = agg_g["Mean"].astype(float).values
            seg = agg_g["SEM"].astype(float).values
            plt.errorbar(xg, meang, yerr=seg, marker="o", capsize=4, label=str(g))
        plt.xlabel("Months since baseline")
        plt.ylabel("Weight (g)")
        plt.title("Mean Weight Over Time with SE by Genotype")
        plt.legend(title="Genotype")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "weights_over_time_mean_se_by_genotype.png"), dpi=300)
        plt.close()

    # 7) Longitudinal mean ± SE (all sexes on one figure)
    if sex_col:
        plt.figure(figsize=(9, 6))
        for s, sub in long_df.groupby(sex_col):
            agg_s = sub.groupby("Months")["Weight_g"].agg(Mean="mean", SEM=_sem).reset_index()
            if agg_s.empty:
                continue
            xs = agg_s["Months"].astype(float).values
            means = agg_s["Mean"].astype(float).values
            ses = agg_s["SEM"].astype(float).values
            plt.errorbar(xs, means, yerr=ses, marker="o", capsize=4, label=str(s))
        plt.xlabel("Months since baseline")
        plt.ylabel("Weight (g)")
        plt.title("Mean Weight Over Time with SE by Sex")
        plt.legend(title="Sex")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "weights_over_time_mean_se_by_sex.png"), dpi=300)
        plt.close()

    # 8) Δ weight violins by Sex × Genotype (grouped + per-sex)
    if sex_col and genotype_col and (sex_col in deltas.columns) and (genotype_col in deltas.columns):
        sexes = sorted([s for s in deltas[sex_col].dropna().unique().tolist()], key=lambda x: str(x))
        genos  = sorted([g for g in deltas[genotype_col].dropna().unique().tolist()], key=lambda x: str(x))

        base_x = np.arange(len(genos))   # genotype centers
        offset = 0.18                    # half-offset for the two sexes
        jitter_width = 0.06              # small jitter for raw points
        rng = np.random.default_rng(42)  # reproducible jitter

        # (A) Grouped violins in one panel
        plt.figure(figsize=(10, 6))
        for j, sex in enumerate(sexes):
            x_positions = base_x + (-offset if j == 0 else offset)
            data = []
            for g in genos:
                vals = deltas.loc[(deltas[genotype_col] == g) & (deltas[sex_col] == sex), "Delta_g"] \
                              .dropna().values
                data.append(vals if len(vals) else np.array([]))
            plt.violinplot(data, positions=x_positions, widths=0.28,
                           showmeans=False, showmedians=False, showextrema=False)
            mstyle = 'o' if j == 0 else 's'
            for xi, vals in zip(x_positions, data):
                if vals.size:
                    xj = xi + jitter_width * rng.normal(size=vals.size)
                    plt.scatter(xj, vals, s=14, alpha=0.7, marker=mstyle)
                    med = float(np.nanmedian(vals))
                    plt.hlines(med, xi - 0.10, xi + 0.10, linewidth=2)

        plt.xticks(base_x, [str(g) for g in genos], rotation=30)
        plt.xlabel("Genotype")
        plt.ylabel("Δ Weight (g) (last − first)")
        plt.title("Δ Weight by Genotype and Sex (Violin + raw points + median)")
        from matplotlib.lines import Line2D
        legend_elems = [
            Line2D([0], [0], marker='o', linestyle='None', markersize=6, label=str(sexes[0]) if len(sexes) > 0 else "Sex A"),
            Line2D([0], [0], marker='s', linestyle='None', markersize=6, label=str(sexes[1]) if len(sexes) > 1 else "Sex B"),
        ]
        plt.legend(handles=legend_elems, title="Sex", loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "delta_violin_by_genotype_and_sex_grouped.png"), dpi=300)
        plt.close()

        # (B) Per-sex across genotypes
        for sex in sexes:
            data = [deltas.loc[(deltas[sex_col] == sex) & (deltas[genotype_col] == g), "Delta_g"]
                          .dropna().values for g in genos]
            plt.figure(figsize=(9, 6))
            plt.violinplot(data, showmeans=False, showmedians=False, showextrema=False)
            for i, vals in enumerate(data, start=1):
                if len(vals):
                    x = np.full(len(vals), i, dtype=float)
                    xj = x + jitter_width * rng.normal(size=len(vals))
                    plt.scatter(xj, vals, s=14, alpha=0.7, marker='o')
                    med = float(np.nanmedian(vals))
                    plt.hlines(med, i - 0.25, i + 0.25, linewidth=2)
            plt.xticks(range(1, len(genos) + 1), [str(g) for g in genos], rotation=30)
            plt.xlabel("Genotype")
            plt.ylabel("Δ Weight (g) (last − first)")
            plt.title(f"Δ Weight by Genotype — Sex: {sex}")
            plt.tight_layout()
            fname = f"delta_violin_by_genotype_sex_{str(sex)}.png".replace(" ", "_")
            plt.savefig(os.path.join(outdir, fname), dpi=300)
            plt.close()

    # -------------- Logs --------------
    with open(os.path.join(outdir, "coercion_log.txt"), "w") as f:
        f.write("Non-numeric -> NaN counts per weight column (after cleaning):\n")
        for k, v in nonnum_counts.items():
            f.write(f"{k}: {v}\n")

    print("Outputs written to:", outdir)
    return {
        "outdir": outdir,
        "tidy_path": tidy_path,
        "audit_path": audit_path,
        "deltas_path": deltas_path
    }


if __name__ == "__main__":
    main()
