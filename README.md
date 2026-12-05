# SUPPORT2 Clinical Biostatistics, Multivariable Logistic Regression ($aOR$), Physician-vs-Algorithm ROC & Survival Engine

[![CI](https://github.com/abdalatyf/support2-icu-biostatistics-survival/actions/workflows/ci.yml/badge.svg)](https://github.com/abdalatyf/support2-icu-biostatistics-survival/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Author:** [Abdalatyf Ahmed](https://abdalatyf.com) — Healthcare Data Analyst & Clinical Biostatistician  
**Dataset:** 100% Real Multi-Center US ICU Cohort — `SUPPORT2` (`N = 9,105` critically ill hospitalized adults across 5 academic medical centers: Duke, Beth Israel Boston, UCLA, Case Western, Marshfield Clinic; Vanderbilt Biostatistics / UCI ID #880). **Zero synthetic data.**

---

## Executive Clinical Summary

Using 100% real multi-center US critical-care records (`N = 9,105`), this production Python pipeline executes three end-to-end clinical biostatistics modules under strict epidemiological guardrails (`SPEC.md`):

1. **Module 1 — Automated Table 1 Across $k = 4$ Disease Classes (`table1_summary.csv`):** Preserves all `9,105` patients without destructive global `dropna()`, explicitly auditing high-missingness ICU labs (`urine`: `53.4%`, `alb`: `37.0%`, `bili`: `28.6%`, `pafi`: `25.5%`, `prg2m`: `18.1%`). Applies a hybrid skewness gate (`|skew| < 0.75` → `Mean ± SD` with sample `ddof=1` + One-Way ANOVA; skewed labs → `Median [Q25–Q75]` + Kruskal-Wallis) while logging Shapiro-Wilk $p$-values alongside to prevent large-$N$ hypersensitivity.
2. **Module 2 — Unpenalized MLE Logistic Regression (`logistic_aor_results.csv`) & Physician-vs-Algorithm ROC-Youden (`roc_youden_metrics.json`):**
   - Models in-hospital mortality (`hospdead`, `25.92%` prevalence; complete-case `n = 9,037`) using unpenalized `statsmodels.formula.api.logit` with a strict **post-baseline collider firewall** excluding `dnr`, `dnrday`, `slos`, `totcst`, `sfdm2`, `death`, and `d.time`.
   - **Confounding Reversal Exposed:** Unadjusted `Metastatic Cancer` appears falsely protective (`Crude OR = 0.62`, $p < 0.001$) due to lower acute admission severity compared to `Coma` (`aOR = 13.25`, 95% CI: `10.58–16.58`) and `ARF/MOSF` (`aOR = 2.36`, 95% CI: `2.03–2.75`); after multivariable adjustment, metastatic cancer reverses to a **75% higher odds of in-hospital death (`aOR = 1.75`, 95% CI: `1.38–2.20`, $p = 2.5 \times 10^{-6}$)**.
   - **Head-to-Head Prognostic Benchmark (`n = 7,400` shared complete-case cohort):**
     - **SUPPORT Physiological Model (`1 - surv2m`):** `ROC-AUC = 0.8288`, `Youden J = 0.5002`
     - **Baseline Multivariable Logit (`smf.logit`):** `ROC-AUC = 0.8250`, `Youden J = 0.5030` *(outperforms bedside physicians using only 9 baseline variables)*
     - **Bedside Physician (`1 - prg2m`):** `ROC-AUC = 0.8136`, `Youden J = 0.4873`
     - **APACHE III Physiology Score (`aps`):** `ROC-AUC = 0.7826`, `Youden J = 0.4255`
3. **Module 3 — 4-Arm Kaplan-Meier & Multivariable Cox PH Survival Engine (`cox_ahr_results.csv`, `survival_metrics.json`):**
   - Tracks `6,201` deaths (`68.11%`) over `3`–`2,029` follow-up days across `COPD/CHF/Cirrhosis` (median `634.0d`), `ARF/MOSF` (`187.0d`), `Cancer` (`140.0d`), and `Coma` (`12.0d`) — **Omnibus Log-Rank $\chi^2 = 650.15$, $p = 1.35 \times 10^{-140}$**.
   - Multivariable Cox PH (`n = 9,037`) achieves **Harrell's C-index = `0.7004`** (`Coma aHR = 2.82`, `Metastatic Cancer aHR = 2.41`, `Cancer dzclass aHR = 1.46`, `Dementia aHR = 1.36`), with a **Stratified Cox sensitivity model (`strata=["dzclass"]`, C-index = `0.6820`)** confirming covariate stability across disease strata.

---

## Publication-Grade Statistical Visuals

### 1. 4-Arm Mortality Burden & Informative ICU Lab Missingness (`Table 1` Profile)
![Table 1 & Missingness Profile](figures/fig1_table1_clinical_profile.png)

### 2. Crude vs. Multivariable Adjusted Odds Ratio (`aOR`) Forest Plot (`Statsmodels` MLE)
![Adjusted Odds Ratio Forest Plot](figures/fig2_aor_forest_plot.png)

### 3. Head-to-Head ROC-AUC & Youden's $J$ — Bedside Attending Physicians vs. Statistical Models
![Physician vs Algorithm ROC Curves](figures/fig3_physician_vs_algorithm_roc.png)

### 4. 5.5-Year Stratified Kaplan-Meier (`add_at_risk_counts`) & Multivariable Cox PH (`aHR`)
![Kaplan-Meier & Cox Survival Suite](figures/fig4_kaplan_meier_and_cox_survival.png)

---

## Clinical Assumptions & Methodological Limitations

1. **Odds Ratio ($OR$) vs. Relative Risk ($RR$) Divergence at `25.92%` Mortality:** Because in-hospital mortality exceeds the `10%` rare-disease threshold (`25.92%`), adjusted Odds Ratios **systematically exaggerate Relative Risks away from `1.0`**. Reported `aOR`s (e.g., `Coma aOR = 13.25`) must be interpreted strictly as *odds* ratios, not multiplicative probability ratios; future extensions estimating direct adjusted $RR$ should apply modified Poisson regression with robust sandwich standard errors.
2. **Informative ICU Missingness (MNAR) in Arterial Blood Gases & Labs:** Labs such as `urine` (`53.4%` missing), `alb` (`37.0%`), `bili` (`28.6%`), and `pafi` (`25.5%`) are **Missing Not At Random (MNAR)** — arterial blood gases (`pafi`) and Foley urine outputs are ordered selectively for more unstable ICU patients. Both global `dropna()` and naive median imputation would introduce severe selection/attenuation bias; therefore, these variables are audited transparently in Table 1 and excluded from the primary baseline regression models (`<0.8%` missingness in core baseline covariates).
3. **Non-Proportional Hazards Across 5.5-Year Follow-Up (`Schoenfeld p < 0.05`):** Our Schoenfeld residual audit transparently flagged `9` covariates (`dz_Coma`, `dz_ARF_MOSF`, `dz_Cancer`, `aps`, `ca_metastatic`, `ca_yes`, `diabetes`, `meanbp`, `sex_male`) violating constant proportional hazards over `2,029` days. Clinically, `Coma` and `ARF/MOSF` inflict extreme acute hazard in days `3–30` that flattens among ICU survivors, whereas `Cancer` and `COPD/CHF/Cirrhosis` carry sustained chronic hazard (causing KM curves to converge/cross). Consequently, primary Cox `aHR`s represent time-averaged hazard ratios over follow-up, corroborated by our **Stratified Cox (`strata=["dzclass"]`)** sensitivity check (`age aHR`: `1.015` → `1.014`; `aps aHR`: `1.033` → `1.032`; `dementia aHR`: `1.365` → `1.357`).
4. **Post-Admission Collider & Immortal-Time Bias (`dnr` / `dnrday`):** In `SUPPORT2`, `2,956` of `3,195` DNR orders (`92.5%`) were placed *after* study admission (`dnr == "dnr after sadm"`). Adjusting for `dnr` or `dnrday` in a baseline mortality model introduces severe post-treatment collider bias (DNR orders are triggered by clinical deterioration/imminent death) and Immortal Time Bias if treated as a fixed baseline exposure. Both are strictly excluded by our collider firewall; modeling DNR timing causally requires time-varying Cox regression.
5. **Historical Multi-Center Generalizability (1989–1994 US ICU Cohort):** While `SUPPORT2` remains a benchmark dataset for prognostic modeling and clinical biostatistics, modern sepsis bundles, targeted oncology therapies, and ICU organ support have shifted baseline mortality hazards since the original study period.

---

## Reproducibility & Automated Verification

```bash
# Run full production pipeline
python clinical_stats_and_survival_engine.py --input raw_data/support2.csv --output-dir .

# Run 100% automated verification suite (6 test groups)
python test_boss_project.py
```

---

## Clinical Literature References
- **Connors AF Jr, Dawson NV, Desbiens NA, et al.** *A Controlled Trial to Improve Care for Seriously Ill Hospitalized Patients: The Study to Understand Prognoses and Preferences for Outcomes and Risks of Treatments (SUPPORT).* **JAMA.** 1995;274(20):1591–1598. doi:10.1001/jama.1995.03530200027032
- **Knaus WA, Harrell FE Jr, Lynn J, et al.** *The SUPPORT Prognostic Model: Objective Estimates of Survival for Seriously Ill Hospitalized Adults.* **Annals of Internal Medicine.** 1995;122(3):191–203. doi:10.7326/0003-4819-122-3-199502010-00007
