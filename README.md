# Estimating Unreported Crime and Underreporting Drivers in South-East Nigeria with Machine Learning

An end-to-end R pipeline for estimating the **dark figure of crime** and identifying the causal drivers of crime non-reporting across the five states of South-East Nigeria (**Abia, Anambra, Ebonyi, Enugu, and Imo**).

This repository implements the full computational workflow accompanying the manuscript:
> **Estimating Unreported Crime and Underreporting Drivers in South-East Nigeria with Machine Learning**  
> Okechukwu J. Obulezi, Chinyere P. Okechukwu, and Alhagie Hydara

---

## Methodological Pipeline

The script (`script for unreported crimes.R`) executes an automated 9-step analytical workflow that integrates causal inference, tabular machine learning, deep learning, explainable AI, Bayesian nonparametrics, and distribution-free uncertainty quantification:

1. **Macro-Governance & Incident Corpus Ingestion:** Pulls live World Bank API indicators for Nigeria (2010–2025: Rule of Law, Control of Corruption, Government Effectiveness, Youth Unemployment) and loads an external empirical dataset if provided, or generates a calibrated $N = 20{,}000$ synthetic crime corpus (2015–2025) across six offence categories.
2. **Double Machine Learning (`DoubleML` + `mlr3`):** 5-fold cross-fitted Partially Linear Regression (PLR) and Interactive Regression Model (IRM) estimators with `ranger` nuisance learners to isolate debiased causal effects of low police trust, perceived corruption, station distance, informal justice substitution, and rural residence on non-reporting.
3. **Honest Causal Forests (`grf`):** Estimates Conditional Average Treatment Effects (CATEs) of low police trust ($B = 1{,}000$ trees, honesty enabled) with best linear projection calibration diagnostics and split-weighted variable importance.
4. **Gradient Boosting & Exact TreeSHAP (`lightgbm`, `xgboost`, `shapviz`):** Trains LightGBM and XGBoost reporting-propensity classifiers and computes exact TreeSHAP attributions and interaction dependence plots on held-out incidents.
5. **Deep Tabular Residual Network (`torch`):** PyTorch/LibTorch residual network (LayerNorm, SiLU, Dropout, AdamW, BCE-with-logits) trained for 25 epochs with full convergence tracking.
6. **Bayesian Additive Regression Trees (`dbarts`):** Models posterior predictive uncertainty and variable-inclusion split counts for log economic loss across 80 trees (100 burn-in, 300 posterior draws)[cite: 39].
7. **IPRW Dark Figure Estimation & Split Conformal Prediction:** Reconstructs latent crime incidence using clipped Inverse Probability of Reporting Weighting (IPRW) and constructs finite-sample 90% prediction bands ($\alpha = 0.10$) to flag unexpectedly unreported high-probability anomalies[cite: 39].
8. **Automated Exports:** Generates **36 summary CSV tables** and **36 high-resolution publication figures (300 DPI)**[cite: 39].

---

## Repository Structure

When executed, the pipeline automatically creates the following directory layout[cite: 39]:

```text
├── script for unreported crimes.R
└── se_nga_crime_mldl_outputs/
    ├── tables/    # 36 exported CSV summary tables (Table_01 to Table_36)
    └── figures/   # 36 high-resolution 300 DPI PNG figures (Fig_01 to Fig_36)
data/
├── 01_nga_macro_surveillance/
│   └── nga_macro_governance_2010_2025.csv
└── 02_se_nga_crime_corpus/
    ├── se_nigeria_crime_big_data_20k.csv
    └── se_nigeria_real_crime.csv  # (Optional) Place real survey/ACLED data here
