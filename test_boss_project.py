"""
Automated Verification Suite for Topic 2.2 Boss Project (Primary Portfolio Project #2):
SUPPORT2 Clinical Biostatistics, Logistic Regression (aOR), ROC-Youden & Cox Survival Engine.

Run with:
    python Track_02_Milestones/Topic_2_2/project/test_boss_project.py
  or:
    pytest Track_02_Milestones/Topic_2_2/project/test_boss_project.py -v
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

PROJECT_DIR = Path(__file__).parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import clinical_stats_and_survival_engine as engine


@pytest.fixture(scope="module")
def pipeline_outputs(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Ensure pipeline executes cleanly end-to-end on real SUPPORT2 data."""
    raw_csv = PROJECT_DIR / "raw_data" / "support2.csv"
    assert raw_csv.exists(), "Real SUPPORT2 dataset raw_data/support2.csv must exist."
    out_dir = tmp_path_factory.mktemp("boss_verify")
    res = engine.run_pipeline(raw_csv, out_dir, log_level="WARNING")
    res["_out_dir"] = out_dir
    return res


def test_01_real_support2_cohort_integrity(pipeline_outputs: dict) -> None:
    """Verify 100% real N = 9,105 cohort preserved in Table 1 with explicit Missing n (%)."""
    t1: pd.DataFrame = pipeline_outputs["table1"]
    assert (PROJECT_DIR / "table1_summary.csv").exists()
    assert len(t1) == 16
    for arm in engine.DZCLASS_ORDER:
        assert arm in t1.columns, f"Missing dzclass arm column: {arm}"

    # Verify high-missingness ICU labs preserved (not globally dropped!)
    urine_row = t1.loc[t1["variable"] == "urine"].iloc[0]
    assert int(urine_row["missing_n"]) == 4862
    assert urine_row["test_used"] == "Kruskal-Wallis"

    # Verify symmetric continuous variable routes to One-way ANOVA with Mean +/- SD
    age_row = t1.loc[t1["variable"] == "age"].iloc[0]
    assert age_row["test_used"] == "One-way ANOVA"
    assert "±" in str(age_row["Coma"])

    # Verify column-wise categorical percentages (hospdead in Coma = 60.7%, not cohort-wide ~4.0%)
    hd_row = t1.loc[t1["variable"].str.startswith("hospdead")].iloc[0]
    coma_pct = float(str(hd_row["Coma"]).split("(")[1].replace("%)", ""))
    assert 58.0 <= coma_pct <= 63.0, f"Coma hospdead % should be column-wise (~60.7%), got {coma_pct}"


def test_02_collider_firewall_and_unpenalized_mle_aor(pipeline_outputs: dict) -> None:
    """Verify post-baseline colliders excluded and exact unpenalized MLE aOR + asymmetric xerr."""
    aor_df: pd.DataFrame = pipeline_outputs["logistic_aor"]
    assert (PROJECT_DIR / "logistic_aor_results.csv").exists()

    # Zero post-baseline leakage/collider terms
    terms_joined = " ".join(aor_df["term"].tolist()).lower()
    for forbidden in engine.FORBIDDEN_LEAKAGE_COLS:
        assert forbidden not in terms_joined, f"Forbidden post-baseline column leaked: {forbidden}"

    # Verify Intercept excluded and all CIs strictly bracket aOR (ci_low < aOR < ci_high)
    assert "Intercept" not in aor_df["term"].tolist()
    assert (aor_df["ci_low"] < aor_df["aOR"]).all()
    assert (aor_df["aOR"] < aor_df["ci_high"]).all()
    assert aor_df["p_value"].notna().all()

    # Verify asymmetric Forest plot xerr
    xerr = engine.compute_forest_xerr(aor_df)
    assert xerr.shape == (2, len(aor_df))
    assert np.allclose(xerr[0], (aor_df["aOR"] - aor_df["ci_low"]).to_numpy())
    assert np.allclose(xerr[1], (aor_df["ci_high"] - aor_df["aOR"]).to_numpy())
    assert not np.allclose(xerr[0], xerr[1]), "OR confidence intervals must be asymmetric."


def test_03_physician_vs_algorithm_roc_youden(pipeline_outputs: dict) -> None:
    """Verify fair shared-cohort continuous ROC-AUC & Youden's J across all 4 prognostic models."""
    roc_path = PROJECT_DIR / "roc_youden_metrics.json"
    assert roc_path.exists()
    roc_data = json.loads(roc_path.read_text(encoding="utf-8"))

    assert roc_data["logistic_complete_case_n"] == 9037
    assert roc_data["roc_shared_cohort_n"] == 7400

    for key in [
        "physician_2m_risk",
        "support_model_2m_risk",
        "baseline_multivariable_logit",
        "apache_aps_score",
    ]:
        m = roc_data["models"][key]
        assert 0.75 < m["roc_auc"] < 0.90, f"Unexpected AUC for {key}: {m['roc_auc']}"
        assert 0.35 < m["youden_j"] < 0.70, f"Unexpected Youden's J for {key}: {m['youden_j']}"
        assert 0.0 < m["sensitivity"] < 1.0
        assert 0.0 < m["specificity"] < 1.0
        assert 0.50 < m["f1_score"] < 0.70, f"Live tweak f1_score check failed for {key}: {m}"


def test_04_survival_km_cox_schoenfeld_and_at_risk(pipeline_outputs: dict) -> None:
    """Verify 4-arm KM, Cox PH C-index, Schoenfeld PH audit, stratified sensitivity & add_at_risk_counts."""
    cox_df: pd.DataFrame = pipeline_outputs["cox_ahr"]
    surv_metrics: dict = pipeline_outputs["survival_metrics"]

    assert (PROJECT_DIR / "cox_ahr_results.csv").exists()
    assert (PROJECT_DIR / "survival_metrics.json").exists()

    assert surv_metrics["km_total_n"] == 9105
    assert surv_metrics["cox_complete_case_n"] == 9037
    assert surv_metrics["omnibus_logrank_p"] < 1e-50
    assert 0.65 < surv_metrics["harrell_c_index"] < 0.80
    assert 0.65 < surv_metrics["stratified_c_index"] < 0.80
    assert len(surv_metrics["ph_violated_covariates"]) >= 1, (
        "Schoenfeld PH audit must transparently detect PH violations across 2,029-day follow-up."
    )
    assert "schoenfeld_p" in cox_df.columns
    assert "stratified_aHR" in cox_df.columns
    for arm, a_stats in surv_metrics["arm_survival"].items():
        assert 0.20 < a_stats["surv_60d"] < 0.90, f"Live tweak surv_60d check failed for {arm}"

    # Verify add_at_risk_counts is called in Figure 4 plotting function
    src = inspect.getsource(engine.save_fig4_kaplan_meier_and_cox)
    assert "add_at_risk_counts" in src


def test_05_four_portfolio_visuals_publication_resolution(pipeline_outputs: dict) -> None:
    """Verify all 4 publication PNG figures exist and meet high-resolution bounds."""
    expected_figs = [
        "fig1_table1_clinical_profile.png",
        "fig2_aor_forest_plot.png",
        "fig3_physician_vs_algorithm_roc.png",
        "fig4_kaplan_meier_and_cox_survival.png",
    ]
    for fname in expected_figs:
        fpath = PROJECT_DIR / "figures" / fname
        assert fpath.exists(), f"Missing portfolio visual: {fpath}"
        assert fpath.stat().st_size > 20_000, f"Figure too small / blank: {fpath}"
        with Image.open(fpath) as img:
            w, h = img.size
            assert w >= 1400 and h >= 700, (
                f"{fname} has dimensions {img.size}, expected at least 1400x700."
            )


def test_06_rotating_log_artifact_exists(pipeline_outputs: dict) -> None:
    """Verify rotating pipeline log file was written."""
    log_file = PROJECT_DIR / "logs" / "pipeline.log"
    assert log_file.exists() and log_file.stat().st_size > 200


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "--tb=short"]))
