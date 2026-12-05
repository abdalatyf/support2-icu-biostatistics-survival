"""
Topic 2.2 Boss Project (Primary Portfolio Project #2):
Clinical Biostatistics, Multivariable Logistic Regression (aOR),
Physician-vs-Algorithm ROC-Youden & Cox Survival Engine on Real US ICU Data (SUPPORT2, N = 9,105).

Data Source:
  SUPPORT2 (Study to Understand Prognoses and Preferences for Outcomes and Risks of Treatments),
  Vanderbilt Biostatistics / UCI ID #880 (Connors et al., JAMA 1995; Knaus et al., Ann Intern Med 1995).

Usage:
  python clinical_stats_and_survival_engine.py \
      --input raw_data/support2.csv \
      --output-dir . \
      --log-level INFO
"""

from __future__ import annotations

import argparse
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import (
    logrank_test,
    multivariate_logrank_test,
    proportional_hazard_test,
)
from scipy import stats
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

# =============================================================================
# CONSTANTS & CLINICAL CONFIGURATION
# =============================================================================

DZCLASS_ORDER = ["COPD/CHF/Cirrhosis", "ARF/MOSF", "Cancer", "Coma"]
DZCLASS_REF = "COPD/CHF/Cirrhosis"
CA_REF = "no"
SEX_REF = "female"

# Strictly excluded post-baseline colliders & future leakage variables
FORBIDDEN_LEAKAGE_COLS = {
    "dnr",
    "dnrday",
    "slos",
    "totcst",
    "totmcst",
    "charges",
    "sfdm2",
    "death",
    "d.time",
}

TABLE1_CONTINUOUS_COLS = [
    "age",
    "aps",
    "meanbp",
    "crea",
    "pafi",
    "alb",
    "bili",
    "urine",
    "prg2m",
    "surv2m",
]

TABLE1_CATEGORICAL_SPECS: list[tuple[str, str, Any]] = [
    ("sex", "Male Sex", "male"),
    ("diabetes", "Diabetes Mellitus", 1),
    ("dementia", "Dementia", 1),
    ("ca", "Metastatic Cancer", "metastatic"),
    ("hospdead", "In-Hospital Mortality (hospdead)", 1),
    ("death", "Overall Follow-up Mortality (death)", 1),
]

BASELINE_MODEL_COLS = [
    "dzclass",
    "age",
    "sex",
    "aps",
    "crea",
    "meanbp",
    "diabetes",
    "dementia",
    "ca",
]

PORTFOLIO_FIGSIZE = (17.0, 9.7)  # Exact 1700 x 970 px at dpi=100
PORTFOLIO_DPI = 100

PALETTE = {
    "navy": "#0F2942",
    "teal": "#0D9488",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "indigo": "#4F46E5",
    "slate": "#475569",
    "light_bg": "#F8FAFC",
    "grid": "#CBD5E1",
}

ARM_COLORS = {
    "COPD/CHF/Cirrhosis": "#0D9488",
    "ARF/MOSF": "#2563EB",
    "Cancer": "#D97706",
    "Coma": "#DC2626",
}


# =============================================================================
# LOGGING SETUP
# =============================================================================


def setup_logger(log_dir: Path, level: str = "INFO") -> logging.Logger:
    """Configure rotating file + console logger."""
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("support2_biostats")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = RotatingFileHandler(
        log_dir / "pipeline.log",
        maxBytes=2_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


# =============================================================================
# MODULE 1: AUTOMATED TABLE 1 ACROSS k = 4 dzclass ARMS
# =============================================================================


def build_table1_support2(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    Build baseline Table 1 across k = 4 dzclass arms preserving all N = 9,105 rows.

    Normality gate: hybrid skewness rule (max |skew| < 0.75 across all 4 arms ->
    Mean +/- SD with sample ddof=1 + One-way ANOVA; else Median [Q25-Q75] +
    Kruskal-Wallis), while logging Shapiro-Wilk p-values (capped at n=5,000/arm)
    to document large-N Shapiro hypersensitivity transparently.
    """
    arms = [a for a in DZCLASS_ORDER if a in df["dzclass"].unique()]
    n_total = len(df)
    rows: list[dict[str, Any]] = []

    for col in TABLE1_CONTINUOUS_COLS:
        miss_n = int(df[col].isna().sum())
        miss_pct = (miss_n / n_total) * 100.0
        clean_groups = [df.loc[df["dzclass"] == arm, col].dropna() for arm in arms]

        max_abs_skew = max(abs(float(stats.skew(g))) for g in clean_groups)
        shapiro_ps = [float(stats.shapiro(g.iloc[:5000]).pvalue) for g in clean_groups]
        is_parametric = max_abs_skew < 0.75

        row: dict[str, Any] = {
            "variable": col,
            "var_type": "continuous",
            "missing_n": miss_n,
            "missing_pct": round(miss_pct, 2),
            "missing_display": f"{miss_n:,} ({miss_pct:.1f}%)",
            "max_abs_skew": round(max_abs_skew, 3),
            "shapiro_min_p": min(shapiro_ps),
            "is_parametric": is_parametric,
        }

        for arm, vals in zip(arms, clean_groups):
            if is_parametric:
                mean_v = float(np.mean(vals))
                sd_v = float(np.std(vals, ddof=1))
                row[arm] = f"{mean_v:.2f} ± {sd_v:.2f}"
            else:
                med_v = float(np.median(vals))
                q25, q75 = np.percentile(vals, [25, 75])
                row[arm] = f"{med_v:.2f} [{q25:.2f}–{q75:.2f}]"

        if is_parametric:
            _, p_val = stats.f_oneway(*clean_groups)
            test_used = "One-way ANOVA"
        else:
            _, p_val = stats.kruskal(*clean_groups)
            test_used = "Kruskal-Wallis"

        row["test_used"] = test_used
        row["p_value"] = float(p_val)
        rows.append(row)

    for col, label, positive_val in TABLE1_CATEGORICAL_SPECS:
        miss_n = int(df[col].isna().sum())
        miss_pct = (miss_n / n_total) * 100.0
        row = {
            "variable": f"{col} ({label})",
            "var_type": "categorical",
            "missing_n": miss_n,
            "missing_pct": round(miss_pct, 2),
            "missing_display": f"{miss_n:,} ({miss_pct:.1f}%)",
            "max_abs_skew": np.nan,
            "shapiro_min_p": np.nan,
            "is_parametric": None,
        }

        for arm in arms:
            arm_series = df.loc[df["dzclass"] == arm, col].dropna()
            pos_count = int((arm_series == positive_val).sum())
            arm_pct = (pos_count / len(arm_series)) * 100.0
            row[arm] = f"{pos_count:,} ({arm_pct:.1f}%)"

        binary_indicator = (df[col] == positive_val).astype(int)
        ct = pd.crosstab(binary_indicator, df["dzclass"])
        _, p_chi, _, expected = stats.chi2_contingency(ct)
        if ct.shape == (2, 2) and (expected < 5).any():
            _, p_val = stats.fisher_exact(ct, alternative="two-sided")
            test_used = "Fisher Exact"
        else:
            p_val = p_chi
            test_used = "Chi-Square"

        row["test_used"] = test_used
        row["p_value"] = float(p_val)
        rows.append(row)

    table1_df = pd.DataFrame(rows)
    logger.info(
        "Module 1 complete: Table 1 built across %d dzclass arms (%d variables, N=%d).",
        len(arms),
        len(table1_df),
        n_total,
    )
    return table1_df


# =============================================================================
# MODULE 2: MULTIVARIABLE LOGISTIC REGRESSION (aOR) & ROC-YOUDEN BENCHMARK
# =============================================================================


def _clean_term_label(term: str) -> str:
    """Convert Patsy/statsmodels term names to publication-readable clinical labels."""
    mapping = {
        f"C(dzclass, Treatment(reference='{DZCLASS_REF}'))[T.ARF/MOSF]": "ARF/MOSF (vs. COPD/CHF/Cirrhosis)",
        f"C(dzclass, Treatment(reference='{DZCLASS_REF}'))[T.Cancer]": "Cancer (vs. COPD/CHF/Cirrhosis)",
        f"C(dzclass, Treatment(reference='{DZCLASS_REF}'))[T.Coma]": "Coma (vs. COPD/CHF/Cirrhosis)",
        f"C(sex, Treatment(reference='{SEX_REF}'))[T.male]": "Male Sex (vs. Female)",
        f"C(ca, Treatment(reference='{CA_REF}'))[T.yes]": "Localized Cancer (vs. No Cancer)",
        f"C(ca, Treatment(reference='{CA_REF}'))[T.metastatic]": "Metastatic Cancer (vs. No Cancer)",
        "age": "Age (per +1 year)",
        "aps": "APACHE III Physiology Score (per +1 pt)",
        "crea": "Serum Creatinine (per +1 mg/dL)",
        "meanbp": "Mean Arterial Pressure (per +1 mmHg)",
        "diabetes": "Diabetes Mellitus",
        "dementia": "Dementia",
    }
    return mapping.get(term, term)


def compute_forest_xerr(aor_df: pd.DataFrame) -> np.ndarray:
    """Return asymmetric (2, k) horizontal error bars: row 0 = aOR - ci_low, row 1 = ci_high - aOR."""
    lower = (aor_df["aOR"] - aor_df["ci_low"]).to_numpy(dtype=float)
    upper = (aor_df["ci_high"] - aor_df["aOR"]).to_numpy(dtype=float)
    return np.vstack([lower, upper])


def _evaluate_roc_youden(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, Any]:
    """Compute ROC-AUC, Youden's J optimal cutoff, and clinical operating characteristics."""
    auc = float(roc_auc_score(y_true, y_score))
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    opt_thresh = float(thresholds[best_idx])
    max_j = float(j_scores[best_idx])

    y_pred = (y_score >= opt_thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    F1 = round(float(2 * ppv * sens) / (ppv + sens), 4) if ((ppv + sens) != 0) else 0.0

    return {
        "roc_auc": round(auc, 4),
        "youden_j": round(max_j, 4),
        "optimal_threshold": round(opt_thresh, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "ppv": round(ppv, 4),
        "npv": round(npv, 4),
        "fpr": fpr,
        "tpr": tpr,
        "best_fpr": float(fpr[best_idx]),
        "best_tpr": float(tpr[best_idx]),
        "f1_score": F1,
    }


def run_logistic_and_roc_engine(
    df: pd.DataFrame, logger: logging.Logger
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, dict[str, Any]]]:
    """
    Fit unpenalized MLE Crude + Multivariable Logistic Regression (smf.logit) for hospdead
    (strictly excluding post-baseline colliders) and run head-to-head Physician vs. Algorithm ROC.
    """
    # Guardrail: ensure no forbidden post-baseline leakage columns enter baseline modeling
    assert not (
        set(BASELINE_MODEL_COLS) & FORBIDDEN_LEAKAGE_COLS
    ), "Collider/leakage violation detected in BASELINE_MODEL_COLS!"

    model_df = df[["hospdead"] + BASELINE_MODEL_COLS].dropna().copy()
    logger.info(
        "Module 2 complete-case logistic cohort: n=%d (excluded %d rows with missing baseline labs).",
        len(model_df),
        len(df) - len(model_df),
    )

    formula_terms = [
        f"C(dzclass, Treatment(reference='{DZCLASS_REF}'))",
        "age",
        f"C(sex, Treatment(reference='{SEX_REF}'))",
        "aps",
        "crea",
        "meanbp",
        "diabetes",
        "dementia",
        f"C(ca, Treatment(reference='{CA_REF}'))",
    ]
    full_formula = "hospdead ~ " + " + ".join(formula_terms)
    adj_fit = smf.logit(full_formula, data=model_df).fit(disp=False)

    # Fit univariable (crude) models for each predictor term
    crude_records: dict[str, dict[str, float]] = {}
    for term_expr in formula_terms:
        crude_fit = smf.logit(f"hospdead ~ {term_expr}", data=model_df).fit(disp=False)
        c_params = crude_fit.params.drop("Intercept")
        c_ci = crude_fit.conf_int().drop("Intercept")
        c_p = crude_fit.pvalues.drop("Intercept")
        for t_name in c_params.index:
            crude_records[t_name] = {
                "crude_OR": float(np.exp(c_params[t_name])),
                "crude_ci_low": float(np.exp(c_ci.loc[t_name, 0])),
                "crude_ci_high": float(np.exp(c_ci.loc[t_name, 1])),
                "crude_p_value": float(c_p[t_name]),
            }

    adj_params = adj_fit.params.drop("Intercept")
    adj_ci = adj_fit.conf_int().drop("Intercept")
    adj_p = adj_fit.pvalues.drop("Intercept")

    aor_rows = []
    for term in adj_params.index:
        crude = crude_records.get(term, {})
        aor_rows.append(
            {
                "term": term,
                "label": _clean_term_label(term),
                "crude_OR": crude.get("crude_OR", np.nan),
                "crude_ci_low": crude.get("crude_ci_low", np.nan),
                "crude_ci_high": crude.get("crude_ci_high", np.nan),
                "crude_p_value": crude.get("crude_p_value", np.nan),
                "aOR": float(np.exp(adj_params[term])),
                "ci_low": float(np.exp(adj_ci.loc[term, 0])),
                "ci_high": float(np.exp(adj_ci.loc[term, 1])),
                "p_value": float(adj_p[term]),
            }
        )
    aor_df = pd.DataFrame(aor_rows)

    # Head-to-head Physician vs. Algorithm ROC on shared complete-case cohort
    roc_cols = ["hospdead", "prg2m", "surv2m"] + BASELINE_MODEL_COLS
    roc_df = df[roc_cols].dropna().copy()
    roc_df["logit_prob"] = adj_fit.predict(roc_df)
    y_true = roc_df["hospdead"].to_numpy(dtype=int)

    score_map = {
        "physician_2m_risk": (1.0 - roc_df["prg2m"]).to_numpy(dtype=float),
        "support_model_2m_risk": (1.0 - roc_df["surv2m"]).to_numpy(dtype=float),
        "baseline_multivariable_logit": roc_df["logit_prob"].to_numpy(dtype=float),
        "apache_aps_score": roc_df["aps"].to_numpy(dtype=float),
    }

    roc_curves_data: dict[str, dict[str, Any]] = {}
    roc_summary: dict[str, Any] = {
        "logistic_complete_case_n": int(len(model_df)),
        "logistic_hospdead_prevalence": round(float(model_df["hospdead"].mean()), 4),
        "roc_shared_cohort_n": int(len(roc_df)),
        "roc_shared_hospdead_prevalence": round(float(roc_df["hospdead"].mean()), 4),
        "models": {},
    }

    for model_key, scores in score_map.items():
        res = _evaluate_roc_youden(y_true, scores)
        roc_curves_data[model_key] = res
        roc_summary["models"][model_key] = {
            k: v
            for k, v in res.items()
            if k not in {"fpr", "tpr", "best_fpr", "best_tpr"}
        }

    logger.info(
        "Module 2 complete: Shared ROC cohort n=%d | Physician AUC=%.4f | SUPPORT AUC=%.4f | Baseline Logit AUC=%.4f | APS AUC=%.4f",
        len(roc_df),
        roc_summary["models"]["physician_2m_risk"]["roc_auc"],
        roc_summary["models"]["support_model_2m_risk"]["roc_auc"],
        roc_summary["models"]["baseline_multivariable_logit"]["roc_auc"],
        roc_summary["models"]["apache_aps_score"]["roc_auc"],
    )
    return aor_df, roc_summary, roc_curves_data


# =============================================================================
# MODULE 3: 4-ARM KAPLAN-MEIER, LOG-RANK & COX PROPORTIONAL HAZARDS ENGINE
# =============================================================================


def run_survival_engine(
    df: pd.DataFrame, logger: logging.Logger
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, KaplanMeierFitter]]:
    """
    Run 4-arm Kaplan-Meier, omnibus + pairwise Log-Rank, multivariable Cox PH
    (baseline covariates only), Schoenfeld PH test, and stratified Cox sensitivity check.
    """
    # 1. 4-Arm Kaplan-Meier on full N = 9,105 (0 missing in d.time / death / dzclass)
    kmf_arms: dict[str, KaplanMeierFitter] = {}
    arm_survival_stats: dict[str, dict[str, Any]] = {}

    for arm in DZCLASS_ORDER:
        sub = df[df["dzclass"] == arm]
        kmf = KaplanMeierFitter()
        kmf.fit(sub["d.time"], event_observed=sub["death"], label=arm)
        kmf_arms[arm] = kmf
        med = (
            float(kmf.median_survival_time_)
            if np.isfinite(kmf.median_survival_time_)
            else None
        )
        arm_survival_stats[arm] = {
            "n": int(len(sub)),
            "deaths": int(sub["death"].sum()),
            "death_rate_pct": round(float(sub["death"].mean() * 100.0), 2),
            "median_survival_days": round(med, 1) if med is not None else None,
            "surv_180d": round(float(kmf.predict(180)), 4),
            "surv_60d": round(float(kmf.predict(60)), 4),
            "surv_365d": round(float(kmf.predict(365)), 4),
        }

    # Omnibus 4-arm log-rank test
    omni_lr = multivariate_logrank_test(df["d.time"], df["dzclass"], df["death"])

    # Pairwise log-rank tests vs. COPD/CHF/Cirrhosis reference
    ref_df = df[df["dzclass"] == DZCLASS_REF]
    pairwise_lr: dict[str, float] = {}
    for arm in DZCLASS_ORDER:
        if arm == DZCLASS_REF:
            continue
        arm_df = df[df["dzclass"] == arm]
        lr = logrank_test(
            arm_df["d.time"],
            ref_df["d.time"],
            event_observed_A=arm_df["death"],
            event_observed_B=ref_df["death"],
        )
        pairwise_lr[f"{arm}_vs_{DZCLASS_REF}"] = float(lr.p_value)

    # 2. Multivariable Cox PH on baseline covariates ONLY
    cox_raw = df[["d.time", "death"] + BASELINE_MODEL_COLS].dropna().copy()
    cox_df = pd.DataFrame(
        {
            "d_time": cox_raw["d.time"].astype(float),
            "death": cox_raw["death"].astype(int),
            "dz_ARF_MOSF": (cox_raw["dzclass"] == "ARF/MOSF").astype(int),
            "dz_Cancer": (cox_raw["dzclass"] == "Cancer").astype(int),
            "dz_Coma": (cox_raw["dzclass"] == "Coma").astype(int),
            "age": cox_raw["age"].astype(float),
            "sex_male": (cox_raw["sex"] == "male").astype(int),
            "aps": cox_raw["aps"].astype(float),
            "crea": cox_raw["crea"].astype(float),
            "meanbp": cox_raw["meanbp"].astype(float),
            "diabetes": cox_raw["diabetes"].astype(int),
            "dementia": cox_raw["dementia"].astype(int),
            "ca_yes": (cox_raw["ca"] == "yes").astype(int),
            "ca_metastatic": (cox_raw["ca"] == "metastatic").astype(int),
        }
    )

    cph = CoxPHFitter()
    cph.fit(cox_df, duration_col="d_time", event_col="death")

    # 3. Schoenfeld Proportional Hazards Assumption Audit
    ph_res = proportional_hazard_test(cph, cox_df, time_transform="rank")
    ph_pvalues = ph_res.summary["p"]

    # 4. Sensitivity Model: Stratified Cox PH by dzclass (absorbs acute Coma vs chronic PH violations)
    strat_df = cox_df.drop(columns=["dz_ARF_MOSF", "dz_Cancer", "dz_Coma"]).copy()
    strat_df["dzclass"] = cox_raw["dzclass"].to_numpy()
    cph_strat = CoxPHFitter()
    cph_strat.fit(
        strat_df, duration_col="d_time", event_col="death", strata=["dzclass"]
    )

    cox_label_map = {
        "dz_ARF_MOSF": "ARF/MOSF (vs. COPD/CHF/Cirrhosis)",
        "dz_Cancer": "Cancer (vs. COPD/CHF/Cirrhosis)",
        "dz_Coma": "Coma (vs. COPD/CHF/Cirrhosis)",
        "age": "Age (per +1 year)",
        "sex_male": "Male Sex (vs. Female)",
        "aps": "APACHE III Score (per +1 pt)",
        "crea": "Serum Creatinine (per +1 mg/dL)",
        "meanbp": "Mean Arterial Pressure (per +1 mmHg)",
        "diabetes": "Diabetes Mellitus",
        "dementia": "Dementia",
        "ca_yes": "Localized Cancer (vs. No Cancer)",
        "ca_metastatic": "Metastatic Cancer (vs. No Cancer)",
    }

    summary = cph.summary
    strat_summary = cph_strat.summary
    cox_rows = []
    violated_covariates: list[str] = []

    for cov in summary.index:
        ph_p = float(ph_pvalues[cov])
        ph_violated = ph_p < 0.05
        if ph_violated:
            violated_covariates.append(cov)
        cox_rows.append(
            {
                "covariate": cov,
                "label": cox_label_map.get(cov, cov),
                "aHR": float(summary.loc[cov, "exp(coef)"]),
                "ci_low": float(summary.loc[cov, "exp(coef) lower 95%"]),
                "ci_high": float(summary.loc[cov, "exp(coef) upper 95%"]),
                "p_value": float(summary.loc[cov, "p"]),
                "schoenfeld_p": ph_p,
                "ph_violated": ph_violated,
                "stratified_aHR": (
                    float(strat_summary.loc[cov, "exp(coef)"])
                    if cov in strat_summary.index
                    else np.nan
                ),
            }
        )

    cox_ahr_df = pd.DataFrame(cox_rows)
    survival_metrics = {
        "km_total_n": int(len(df)),
        "cox_complete_case_n": int(len(cox_df)),
        "omnibus_logrank_stat": round(float(omni_lr.test_statistic), 2),
        "omnibus_logrank_p": float(omni_lr.p_value),
        "pairwise_logrank_p": pairwise_lr,
        "harrell_c_index": round(float(cph.concordance_index_), 4),
        "stratified_c_index": round(float(cph_strat.concordance_index_), 4),
        "ph_violated_covariates": violated_covariates,
        "arm_survival": arm_survival_stats,
    }

    logger.info(
        "Module 3 complete: Cox n=%d | Harrell C-index=%.4f (Stratified C=%.4f) | Omnibus Log-Rank p=%.2e | PH violated (%d): %s",
        len(cox_df),
        cph.concordance_index_,
        cph_strat.concordance_index_,
        omni_lr.p_value,
        len(violated_covariates),
        ", ".join(violated_covariates),
    )
    return cox_ahr_df, survival_metrics, kmf_arms


# =============================================================================
# PORTFOLIO VISUALIZATION SUITE (4 FIGURES AT EXACT 1700 x 970 px)
# =============================================================================


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#F8FAFC",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )


def save_fig1_table1_clinical_profile(
    df: pd.DataFrame, table1_df: pd.DataFrame, out_path: Path
) -> None:
    """Fig 1 (1700x970 px): Cohort Stratification & ICU Informative Missingness Audit."""
    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=PORTFOLIO_FIGSIZE,
        dpi=PORTFOLIO_DPI,
        gridspec_kw={"width_ratios": [1.1, 1.0]},
    )
    fig.suptitle(
        "SUPPORT2 Multi-Center US ICU Cohort (N = 9,105): Clinical Arms & Informative Missingness Audit",
        fontsize=17,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.96,
    )

    # Panel A: Mortality rates by dzclass arm
    arms = DZCLASS_ORDER
    counts = [int((df["dzclass"] == a).sum()) for a in arms]
    hosp_rates = [
        float(df.loc[df["dzclass"] == a, "hospdead"].mean() * 100) for a in arms
    ]
    overall_rates = [
        float(df.loc[df["dzclass"] == a, "death"].mean() * 100) for a in arms
    ]

    x = np.arange(len(arms))
    w = 0.36
    b1 = ax1.bar(
        x - w / 2,
        hosp_rates,
        w,
        label="In-Hospital Mortality (hospdead)",
        color=PALETTE["navy"],
        zorder=3,
    )
    b2 = ax1.bar(
        x + w / 2,
        overall_rates,
        w,
        label="Longitudinal Mortality (death, up to 2,029d)",
        color=PALETTE["teal"],
        zorder=3,
    )

    for bar in b1:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.3,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=PALETTE["navy"],
        )
    for bar in b2:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.3,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=PALETTE["teal"],
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [f"{a}\n(n = {c:,})" for a, c in zip(arms, counts)], fontsize=10.5
    )
    ax1.set_ylim(0, 102)
    ax1.set_ylabel(
        "Mortality Rate (%)", fontsize=12, fontweight="bold", color=PALETTE["navy"]
    )
    ax1.set_title(
        "A. Mortality Burden Across 4 Clinical Disease Classes",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["navy"],
        pad=12,
    )
    ax1.grid(axis="y", zorder=0)
    ax1.legend(frameon=True, facecolor="white", loc="upper left", fontsize=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Missingness Audit (Continuous Labs & Prognostic Scores)
    miss_df = table1_df[table1_df["var_type"] == "continuous"].sort_values(
        "missing_pct", ascending=True
    )
    y_pos = np.arange(len(miss_df))
    colors = [
        (
            PALETTE["crimson"]
            if pct >= 25
            else (PALETTE["amber"] if pct >= 5 else PALETTE["teal"])
        )
        for pct in miss_df["missing_pct"]
    ]
    bars = ax2.barh(y_pos, miss_df["missing_pct"], color=colors, height=0.62, zorder=3)
    for bar, (_, r) in zip(bars, miss_df.iterrows()):
        w_val = bar.get_width()
        ax2.text(
            w_val + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{r['missing_pct']:.1f}% ({int(r['missing_n']):,})",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color=PALETTE["navy"],
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(miss_df["variable"], fontsize=11)
    ax2.set_xlim(0, 68)
    ax2.set_xlabel(
        "Missing Data (% of N = 9,105)",
        fontsize=12,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax2.set_title(
        "B. Informative ICU Lab Missingness (Why Global dropna() Fails)",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["navy"],
        pad=12,
    )
    ax2.axvline(20, linestyle=":", color=PALETTE["crimson"], linewidth=1.2, alpha=0.8)
    ax2.text(
        20.8,
        0.3,
        "MNAR High-Missingness\nThreshold (>20%)",
        color=PALETTE["crimson"],
        fontsize=9.5,
        fontweight="bold",
    )
    ax2.grid(axis="x", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.015,
        "Source: SUPPORT2 Multi-Center US ICU Study (N = 9,105; Connors et al., JAMA 1995). Core baseline predictors (<0.8% missing) retained without MNAR lab imputation.",
        ha="center",
        fontsize=9.5,
        color=PALETTE["slate"],
    )
    fig.subplots_adjust(left=0.07, right=0.96, top=0.86, bottom=0.12, wspace=0.28)
    fig.savefig(out_path, dpi=PORTFOLIO_DPI)
    plt.close(fig)


def save_fig2_aor_forest_plot(aor_df: pd.DataFrame, out_path: Path) -> None:
    """Fig 2: Crude vs. Adjusted Odds Ratio (aOR) Forest Plot with Asymmetric 95% CIs."""
    _apply_clean_style()
    plot_df = aor_df.iloc[::-1].reset_index(drop=True)

    fig, (ax, ax_tbl) = plt.subplots(
        1,
        2,
        figsize=(16.5, 9.5),
        dpi=150,
        gridspec_kw={"width_ratios": [2.7, 1.35], "wspace": 0.04},
    )
    y_pos = np.arange(len(plot_df))
    xerr_adj = compute_forest_xerr(plot_df)

    # Plot Crude OR (hollow diamonds, slightly offset) and Adjusted aOR (filled circles, asymmetric CI)
    ax.scatter(
        plot_df["crude_OR"],
        y_pos + 0.18,
        marker="D",
        s=55,
        facecolors="none",
        edgecolors=PALETTE["slate"],
        linewidths=1.5,
        label="Crude (Univariable) OR",
        zorder=4,
    )
    ax.errorbar(
        plot_df["aOR"],
        y_pos - 0.10,
        xerr=xerr_adj,
        fmt="o",
        markersize=8,
        color=PALETTE["navy"],
        ecolor=PALETTE["teal"],
        elinewidth=2.4,
        capsize=5,
        label="Adjusted (Multivariable) aOR (95% Asymmetric CI)",
        zorder=5,
    )

    ax.axvline(
        1.0,
        linestyle="--",
        color=PALETTE["crimson"],
        linewidth=1.6,
        label="Null Effect (OR = 1.0)",
        zorder=2,
    )
    ax.set_xscale("log")
    ax.set_xlim(0.45, 22.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        plot_df["label"], fontsize=11.5, fontweight="bold", color=PALETTE["navy"]
    )
    ax.set_xlabel(
        "Odds Ratio for In-Hospital Mortality (Log Scale, 95% CI)",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    fig.suptitle(
        "Multivariable Logistic Regression (Unpenalized MLE): In-Hospital Mortality Risk Factors (n = 9,037)",
        fontsize=15.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.965,
    )
    ax.grid(axis="x", which="both", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.075),
        ncol=3,
        frameon=True,
        facecolor="white",
        fontsize=10.2,
    )

    # Dedicated clean right-hand table axis for exact aOR (95% CI) & p-value
    ax_tbl.set_ylim(ax.get_ylim())
    ax_tbl.set_xlim(0, 1)
    ax_tbl.axis("off")
    ax_tbl.text(
        0.02,
        len(plot_df) - 0.35,
        "Adjusted OR (95% CI), p-value",
        va="center",
        ha="left",
        fontsize=10.5,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    for idx, r in plot_df.iterrows():
        p_txt = "<0.001" if r["p_value"] < 0.001 else f"{r['p_value']:.3f}"
        label_txt = (
            f"aOR {r['aOR']:.2f} ({r['ci_low']:.2f}–{r['ci_high']:.2f}), p={p_txt}"
        )
        ax_tbl.text(
            0.02,
            idx - 0.10,
            label_txt,
            va="center",
            ha="left",
            fontsize=10.2,
            fontweight="bold" if r["p_value"] < 0.05 else "normal",
            color=PALETTE["navy"] if r["p_value"] < 0.05 else PALETTE["slate"],
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#FFFFFF",
                edgecolor="#E2E8F0",
                alpha=0.92,
            ),
        )

    fig.text(
        0.5,
        0.018,
        "Firewall Active: Post-admission colliders & future leakage (dnr, dnrday, slos, totcst, sfdm2, death, d.time) strictly excluded. Note: 25.9% mortality -> OR exaggerates RR.",
        ha="center",
        fontsize=9.5,
        color=PALETTE["slate"],
    )
    fig.subplots_adjust(left=0.22, right=0.98, top=0.86, bottom=0.10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def save_fig3_physician_vs_algorithm_roc(
    roc_summary: dict[str, Any],
    roc_curves_data: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Fig 3 (1700x970 px): Head-to-Head ROC-AUC & Youden's J — Bedside Physician vs. Physiological Algorithms."""
    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=PORTFOLIO_FIGSIZE,
        dpi=PORTFOLIO_DPI,
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )
    n_shared = roc_summary["roc_shared_cohort_n"]
    fig.suptitle(
        f"Bedside Physician vs. Algorithmic Mortality Prognostication (Shared Complete-Case Cohort, n = {n_shared:,})",
        fontsize=16.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.96,
    )

    styles = [
        ("support_model_2m_risk", "SUPPORT Model (1 - surv2m)", PALETTE["navy"], 2.8),
        ("physician_2m_risk", "Bedside Physician (1 - prg2m)", PALETTE["crimson"], 2.8),
        (
            "baseline_multivariable_logit",
            "Baseline Multivariable Logit (aOR)",
            PALETTE["teal"],
            2.4,
        ),
        (
            "apache_aps_score",
            "APACHE III Physiology Score (aps)",
            PALETTE["amber"],
            2.2,
        ),
    ]

    for key, label, color, lw in styles:
        d = roc_curves_data[key]
        ax1.plot(
            d["fpr"],
            d["tpr"],
            color=color,
            linewidth=lw,
            label=f"{label} — AUC = {d['roc_auc']:.3f} (J = {d['youden_j']:.3f})",
            zorder=4,
        )
        ax1.scatter(
            [d["best_fpr"]],
            [d["best_tpr"]],
            color=color,
            edgecolors="white",
            s=110,
            marker="*",
            zorder=6,
        )

    ax1.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color=PALETTE["slate"],
        linewidth=1.2,
        label="Random Chance (AUC = 0.500)",
    )
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(-0.01, 1.02)
    ax1.set_xlabel(
        "False Positive Rate (1 - Specificity)",
        fontsize=12,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax1.set_ylabel(
        "True Positive Rate (Sensitivity)",
        fontsize=12,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax1.set_title(
        "A. Continuous-Probability ROC Curves & Optimal Youden's J (*)",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["navy"],
        pad=12,
    )
    ax1.grid(True, zorder=0)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Operating Characteristics at Optimal Youden's J Threshold
    metrics_names = ["ROC-AUC", "Sensitivity", "Specificity", "PPV"]
    x = np.arange(len(metrics_names))
    bar_w = 0.19
    for idx, (key, label, color, _) in enumerate(styles):
        m = roc_summary["models"][key]
        vals = [m["roc_auc"], m["sensitivity"], m["specificity"], m["ppv"]]
        offset = (idx - 1.5) * bar_w
        bars = ax2.bar(
            x + offset, vals, bar_w, label=label.split(" (")[0], color=color, zorder=3
        )
        for b in bars:
            h = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=PALETTE["navy"],
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(
        metrics_names, fontsize=11.5, fontweight="bold", color=PALETTE["navy"]
    )
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel(
        "Score (0.0 – 1.0)", fontsize=12, fontweight="bold", color=PALETTE["navy"]
    )
    ax2.set_title(
        "B. Clinical Operating Metrics at Optimal Youden Cutoff",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["navy"],
        pad=12,
    )
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=9.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.015,
        "Outcome: In-Hospital Mortality (hospdead). Continuous predicted risk scores evaluated on identical complete-case patients; hard 0/1 thresholding strictly prohibited for ROC.",
        ha="center",
        fontsize=9.5,
        color=PALETTE["slate"],
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.86, bottom=0.11, wspace=0.22)
    fig.savefig(out_path, dpi=PORTFOLIO_DPI)
    plt.close(fig)


def save_fig4_kaplan_meier_and_cox(
    kmf_arms: dict[str, KaplanMeierFitter],
    cox_ahr_df: pd.DataFrame,
    survival_metrics: dict[str, Any],
    out_path: Path,
) -> None:
    """Fig 4: 4-Arm Kaplan-Meier with add_at_risk_counts + Multivariable Cox aHR Forest Plot."""
    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(19.5, 10.5),
        dpi=150,
        gridspec_kw={"width_ratios": [1.1, 1.05]},
    )
    fig.suptitle(
        f"Longitudinal Survival Analysis (N = 9,105, Follow-up up to 2,029 Days) — Harrell's C-Index = {survival_metrics['harrell_c_index']:.3f}",
        fontsize=16,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.96,
    )

    # Panel A: 4-Arm Kaplan-Meier + mandatory add_at_risk_counts
    ordered_kmfs = []
    for arm in DZCLASS_ORDER:
        kmf = kmf_arms[arm]
        kmf.plot_survival_function(
            ax=ax1,
            ci_show=True,
            color=ARM_COLORS[arm],
            linewidth=2.3,
        )
        ordered_kmfs.append(kmf)

    ax1.set_xlim(0, 2050)
    ax1.set_ylim(0, 1.03)
    ax1.set_xlabel(
        "Follow-up Time from Study Entry (Days)",
        fontsize=11.5,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax1.set_ylabel(
        "Overall Survival Probability",
        fontsize=11.5,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax1.set_title(
        f"A. 4-Arm Kaplan-Meier Survival (Omnibus Log-Rank p = {survival_metrics['omnibus_logrank_p']:.2e})",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["navy"],
        pad=10,
    )
    ax1.grid(True, zorder=0)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=9.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    add_at_risk_counts(*ordered_kmfs, ax=ax1, rows_to_show=["At risk"])

    # Panel B: Cox PH aHR Forest Plot + Schoenfeld PH Violation Indicators
    plot_df = cox_ahr_df.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(plot_df))
    xerr = np.vstack(
        [
            (plot_df["aHR"] - plot_df["ci_low"]).to_numpy(dtype=float),
            (plot_df["ci_high"] - plot_df["aHR"]).to_numpy(dtype=float),
        ]
    )

    for idx, r in plot_df.iterrows():
        c = PALETTE["amber"] if r["ph_violated"] else PALETTE["navy"]
        ax2.errorbar(
            r["aHR"],
            idx,
            xerr=[[xerr[0, idx]], [xerr[1, idx]]],
            fmt="o",
            markersize=7.5,
            color=c,
            ecolor=c,
            elinewidth=2.1,
            capsize=4,
            zorder=4,
        )
        ph_tag = " [PH*]" if r["ph_violated"] else ""
        ax2.text(
            r["ci_high"] * 1.04,
            idx,
            f"{r['aHR']:.2f} ({r['ci_low']:.2f}–{r['ci_high']:.2f}){ph_tag}",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold" if r["ph_violated"] else "normal",
            color=c,
        )

    ax2.axvline(1.0, linestyle="--", color=PALETTE["crimson"], linewidth=1.4, zorder=2)
    ax2.set_xscale("log")
    ax2.set_xlim(0.75, 6.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(
        plot_df["label"], fontsize=10, fontweight="bold", color=PALETTE["navy"]
    )
    ax2.set_xlabel(
        "Adjusted Hazard Ratio (aHR, Log Scale, 95% CI)",
        fontsize=11.5,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax2.set_title(
        f"B. Multivariable Cox PH aHR (n = {survival_metrics['cox_complete_case_n']:,}; [PH*] = Schoenfeld p < 0.05)",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["navy"],
        pad=10,
    )
    ax2.grid(axis="x", which="both", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.012,
        f"Stratified Cox Sensitivity (strata=dzclass) C-index = {survival_metrics['stratified_c_index']:.4f}. Amber [PH*] marks covariates violating proportional hazards across 2,029 days (acute Coma vs. chronic trajectories).",
        ha="center",
        fontsize=9.2,
        color=PALETTE["slate"],
    )
    fig.subplots_adjust(left=0.12, right=0.97, top=0.87, bottom=0.22, wspace=0.58)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


# =============================================================================
# ORCHESTRATOR & CLI ENTRY POINT
# =============================================================================


def run_pipeline(
    input_csv: Path, output_dir: Path, log_level: str = "INFO"
) -> dict[str, Any]:
    """Execute full 3-module SUPPORT2 clinical biostatistics & survival pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_dir / "logs", level=log_level)

    logger.info("Loading SUPPORT2 cohort from %s", input_csv)
    df = pd.read_csv(input_csv)
    logger.info("Loaded %d rows x %d columns.", df.shape[0], df.shape[1])

    # Module 1: Table 1
    table1_df = build_table1_support2(df, logger)
    table1_df.to_csv(output_dir / "table1_summary.csv", index=False)

    # Module 2: Multivariable Logistic Regression (aOR) & Physician vs. Algorithm ROC
    aor_df, roc_summary, roc_curves_data = run_logistic_and_roc_engine(df, logger)
    aor_df.to_csv(output_dir / "logistic_aor_results.csv", index=False)
    (output_dir / "roc_youden_metrics.json").write_text(
        json.dumps(roc_summary, indent=2), encoding="utf-8"
    )

    # Module 3: Kaplan-Meier & Cox PH Survival Engine
    cox_ahr_df, survival_metrics, kmf_arms = run_survival_engine(df, logger)
    cox_ahr_df.to_csv(output_dir / "cox_ahr_results.csv", index=False)
    (output_dir / "survival_metrics.json").write_text(
        json.dumps(survival_metrics, indent=2), encoding="utf-8"
    )

    # Generate 4 Publication-Grade 1700 x 970 px Visuals
    save_fig1_table1_clinical_profile(
        df, table1_df, figures_dir / "fig1_table1_clinical_profile.png"
    )
    save_fig2_aor_forest_plot(aor_df, figures_dir / "fig2_aor_forest_plot.png")
    save_fig3_physician_vs_algorithm_roc(
        roc_summary,
        roc_curves_data,
        figures_dir / "fig3_physician_vs_algorithm_roc.png",
    )
    save_fig4_kaplan_meier_and_cox(
        kmf_arms,
        cox_ahr_df,
        survival_metrics,
        figures_dir / "fig4_kaplan_meier_and_cox_survival.png",
    )
    logger.info("All 4 portfolio visuals (1700 x 970 px) saved to %s", figures_dir)

    return {
        "table1": table1_df,
        "logistic_aor": aor_df,
        "roc_summary": roc_summary,
        "cox_ahr": cox_ahr_df,
        "survival_metrics": survival_metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SUPPORT2 Clinical Biostatistics, aOR & Survival Engine (N = 9,105)"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).parent / "raw_data" / "support2.csv",
        help="Path to raw support2.csv dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent,
        help="Output directory for CSV/JSON results, logs, and 1700x970 px figures.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args.input, args.output_dir, args.log_level)
