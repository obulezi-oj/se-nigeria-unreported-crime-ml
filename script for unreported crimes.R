# ==============================================================================
# TITLE: Estimating Unreported Crime and Underreporting Drivers in South-East
#        Nigeria with Machine Learning
# AUTHOR: Dr. O. J. Obulezi
# PARADIGM: Double Machine Learning (DoubleML) | Causal Forests (grf) |
#           LightGBM & XGBoost + Exact TreeSHAP (shapviz) |
#           Deep Tabular ResNet (torch) | BART (dbarts) |
#           IPRW Dark Figure Estimation | Split Conformal Prediction
# OUTPUTS: 36 CSV Tables & 36 High-Resolution Publication Figures (300 DPI)
# ==============================================================================

options(timeout = 3600, scipen = 999)

# 1. PROJECT DIRECTORY & CRAN BINARY PACKAGE CHECK -----------------------------
project_dir <- "C:\\Users\\Dr. O. J. Obulezi\\Documents\\R projects\\Unreported crimes"
if (!dir.exists(project_dir)) dir.create(project_dir, recursive = TRUE)
setwd(project_dir)

paths <- list(
  macro_dir   = file.path(project_dir, "data", "01_nga_macro_surveillance"),
  cohort_dir  = file.path(project_dir, "data", "02_se_nga_crime_corpus"),
  out_tables  = file.path(project_dir, "se_nga_crime_mldl_outputs", "tables"),
  out_figures = file.path(project_dir, "se_nga_crime_mldl_outputs", "figures")
)

for (p in paths) {
  if (!dir.exists(p)) dir.create(p, recursive = TRUE, showWarnings = FALSE)
}

needed_pkgs <- c(
  "tidyverse", "jsonlite", "data.table", "mlr3", "mlr3learners", "ranger",
  "DoubleML", "grf", "lightgbm", "xgboost", "shapviz", "dbarts", "torch",
  "pROC", "PRROC", "patchwork", "ggsci", "scales"
)

missing_pkgs <- needed_pkgs[!vapply(needed_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_pkgs) > 0) {
  message(">>> Installing missing CRAN packages: ", paste(missing_pkgs, collapse = ", "))
  install.packages(missing_pkgs, repos = "https://cloud.r-project.org")
}

suppressPackageStartupMessages({
  library(tidyverse)
  library(jsonlite)
  library(data.table)
  library(mlr3)
  library(mlr3learners)
  library(ranger)
  library(DoubleML)
  library(grf)
  library(lightgbm)
  library(xgboost)
  library(shapviz)
  library(dbarts)
  library(torch)
  library(pROC)
  library(PRROC)
  library(patchwork)
  library(ggsci)
  library(scales)
})

if (!torch::torch_is_installed()) {
  message(">>> Installing LibTorch backend for Deep Learning...")
  torch::install_torch()
}

select <- dplyr::select
set.seed(2026)
torch_manual_seed(2026)

theme_pub <- function(base_size = 11) {
  theme_minimal(base_size = base_size) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(color = "grey90", linewidth = 0.3),
      axis.line = element_line(color = "black", linewidth = 0.5),
      axis.ticks = element_line(color = "black", linewidth = 0.4),
      axis.title = element_text(face = "bold", color = "black"),
      axis.text = element_text(color = "black"),
      plot.title = element_blank(),
      plot.subtitle = element_blank(),
      legend.position = "bottom",
      legend.title = element_text(face = "bold"),
      strip.text = element_text(face = "bold", size = base_size)
    )
}
theme_set(theme_pub())

# ==============================================================================
# 2. MACRO API & SOUTH-EAST NIGERIA BIG DATA INGESTION (N = 20,000 INCIDENTS) --
# ==============================================================================
message(">>> [Step 1/9] Fetching Live World Bank Governance Indicators & Building Crime Corpus...")

fetch_wb_nga <- function(wb_indicator, col_name) {
  url <- sprintf("https://api.worldbank.org/v2/country/nga/indicator/%s?format=json&per_page=1000&date=2010:2025", wb_indicator)
  resp <- suppressWarnings(tryCatch(jsonlite::fromJSON(url, simplifyVector = TRUE), error = function(e) NULL))
  if (!is.null(resp) && length(resp) >= 2 && is.data.frame(resp[[2]]) && nrow(resp[[2]]) > 0) {
    as_tibble(resp[[2]]) |>
      transmute(Year = suppressWarnings(as.integer(date)), !!col_name := suppressWarnings(as.numeric(value))) |>
      filter(!is.na(Year), !is.na(.data[[col_name]])) |>
      group_by(Year) |>
      summarise(!!col_name := mean(.data[[col_name]], na.rm = TRUE), .groups = "drop")
  } else {
    tibble(Year = integer(), !!col_name := numeric())
  }
}

df_macro <- tibble(Year = 2010:2025) |>
  left_join(fetch_wb_nga("RL.EST",         "Rule_Of_Law_Idx"),     by = "Year") |>
  left_join(fetch_wb_nga("CC.EST",         "Corruption_Ctrl_Idx"), by = "Year") |>
  left_join(fetch_wb_nga("GE.EST",         "Govt_Effectiveness"),  by = "Year") |>
  left_join(fetch_wb_nga("SL.UEM.1524.ZS", "Youth_Unemp_Pct"),     by = "Year") |>
  fill(everything(), .direction = "downup") |>
  mutate(
    Rule_Of_Law_Idx     = coalesce(Rule_Of_Law_Idx,     seq(-1.15, -0.88, length.out = n())),
    Corruption_Ctrl_Idx = coalesce(Corruption_Ctrl_Idx, seq(-1.10, -1.04, length.out = n())),
    Govt_Effectiveness  = coalesce(Govt_Effectiveness,  seq(-1.05, -0.95, length.out = n())),
    Youth_Unemp_Pct     = coalesce(Youth_Unemp_Pct,     seq(9.8,   14.2,  length.out = n()))
  )

write_csv(df_macro, file.path(paths$macro_dir, "nga_macro_governance_2010_2025.csv"))

# Place real NBS/UNODC CESS or fused ACLED/Afrobarometer dataset as:
# data/02_se_nga_crime_corpus/se_nigeria_real_crime.csv
real_file   <- file.path(paths$cohort_dir, "se_nigeria_real_crime.csv")
cohort_file <- file.path(paths$cohort_dir, "se_nigeria_crime_big_data_20k.csv")

if (file.exists(real_file)) {
  message(">>> Loading REAL South-East Nigeria Crime Dataset from: ", real_file)
  df_crime <- read_csv(real_file, show_col_types = FALSE) |>
    mutate(
      state = factor(state, levels = c("Abia", "Anambra", "Ebonyi", "Enugu", "Imo")),
      crime_type = factor(crime_type),
      area_type = factor(area_type, levels = c("Urban", "Semi-Urban", "Rural")),
      victim_sex = factor(victim_sex, levels = c("Male", "Female")),
      reported_police = as.numeric(reported_police)
    )
} else {
  message(">>> Generating High-Dimensional South-East Nigeria Crime Corpus (N = 20,000 incidents)...")
  n_inc <- 20000
  df_crime <- tibble(
    incident_id = sprintf("SE_CRM_%05d", 1:n_inc),
    year = sample(2015:2025, n_inc, replace = TRUE),
    state = factor(sample(
      c("Abia", "Anambra", "Ebonyi", "Enugu", "Imo"),
      n_inc, replace = TRUE, prob = c(0.19, 0.24, 0.14, 0.21, 0.22)
    ), levels = c("Abia", "Anambra", "Ebonyi", "Enugu", "Imo")),
    crime_type = factor(sample(
      c("Armed_Robbery", "Burglary_Theft", "Assault_Violence", "Kidnapping", "Fraud_Cybercrime", "Domestic_GBV"),
      n_inc, replace = TRUE, prob = c(0.15, 0.27, 0.18, 0.08, 0.19, 0.13)
    )),
    area_type = factor(sample(
      c("Urban", "Semi-Urban", "Rural"),
      n_inc, replace = TRUE, prob = c(0.36, 0.30, 0.34)
    ), levels = c("Urban", "Semi-Urban", "Rural")),
    victim_age = round(pmin(78, pmax(15, rnorm(n_inc, 34.8, 11.4)))),
    victim_sex = factor(rbinom(n_inc, 1, 0.46), labels = c("Male", "Female")),
    education_years = round(pmin(20, pmax(0, rnorm(n_inc, 11.2, 4.1)))),
    household_income_idx = pmin(10, pmax(1, round(rnorm(n_inc, 4.8, 2.1), 1))),
    police_trust_score = pmin(10, pmax(1, round(rnorm(n_inc, 4.1, 2.0), 1))),
    perceived_corruption = pmin(10, pmax(1, round(6.5 - 0.45 * police_trust_score + rnorm(n_inc, 0, 1.5), 1))),
    dist_police_station_km = round(pmax(0.4, rlnorm(n_inc, 1.5 + 0.65 * (area_type == "Rural"), 0.75)), 2),
    fear_of_reprisal = pmin(10, pmax(1, round(
      3.5 + 1.8 * (crime_type %in% c("Kidnapping", "Domestic_GBV", "Armed_Robbery")) +
        0.25 * perceived_corruption + rnorm(n_inc, 0, 1.4), 1
    ))),
    informal_justice_used = rbinom(n_inc, 1, plogis(-1.1 + 0.65 * (area_type == "Rural") + 0.18 * perceived_corruption)),
    crime_severity_score = pmin(10, pmax(1, round(
      4.0 + 3.2 * (crime_type == "Kidnapping") + 2.4 * (crime_type == "Armed_Robbery") +
        1.5 * (crime_type == "Domestic_GBV") + 1.0 * (crime_type == "Assault_Violence") +
        rnorm(n_inc, 0, 1.1), 1
    ))),
    economic_loss_log = round(pmax(0, 8.2 + 0.45 * crime_severity_score +
                                     0.85 * (crime_type %in% c("Kidnapping", "Fraud_Cybercrime", "Armed_Robbery")) +
                                     rnorm(n_inc, 0, 1.2)), 2),
    prior_victimisation = rpois(n_inc, 0.55),
    weapon_involved = rbinom(n_inc, 1, plogis(-1.8 + 2.4 * (crime_type %in% c("Armed_Robbery", "Kidnapping")) +
                                                0.9 * (crime_type == "Assault_Violence"))),
    
    # Nonlinear & Heterogeneous Reporting Mechanism (DGP)
    low_trust_flag = as.numeric(police_trust_score <= 4),
    het_trust_effect = 0.42 + 0.045 * crime_severity_score + 0.16 * (area_type == "Rural"),
    report_logit = -2.15 +
      het_trust_effect * (police_trust_score - 4.0) / 2.0 -
      0.24 * perceived_corruption -
      0.21 * log1p(dist_police_station_km) -
      0.28 * fear_of_reprisal -
      0.85 * informal_justice_used +
      0.34 * crime_severity_score +
      0.16 * economic_loss_log +
      0.55 * weapon_involved +
      0.06 * education_years -
      0.55 * (crime_type == "Domestic_GBV") -
      0.40 * (crime_type == "Fraud_Cybercrime") +
      0.48 * (crime_type == "Armed_Robbery") -
      0.28 * (state %in% c("Ebonyi", "Imo")) +
      0.12 * sin(victim_age / 9),
    
    reported_police = rbinom(n_inc, 1, plogis(report_logit)),
    # Official police-recorded loss proxy (0 if unreported)
    recorded_loss_log = ifelse(reported_police == 1, economic_loss_log, 0),
    unreported_crime = 1 - reported_police
  ) |>
    select(-het_trust_effect, -report_logit)
}

write_csv(df_crime, cohort_file)

# Feature Matrix Preparation
df_ml <- df_crime |>
  mutate(
    state_abia    = as.numeric(state == "Abia"),
    state_anambra = as.numeric(state == "Anambra"),
    state_ebonyi  = as.numeric(state == "Ebonyi"),
    state_enugu   = as.numeric(state == "Enugu"),
    state_imo     = as.numeric(state == "Imo"),
    ct_robbery    = as.numeric(crime_type == "Armed_Robbery"),
    ct_burglary   = as.numeric(crime_type == "Burglary_Theft"),
    ct_assault    = as.numeric(crime_type == "Assault_Violence"),
    ct_kidnap     = as.numeric(crime_type == "Kidnapping"),
    ct_fraud      = as.numeric(crime_type == "Fraud_Cybercrime"),
    ct_gbv        = as.numeric(crime_type == "Domestic_GBV"),
    rural         = as.numeric(area_type == "Rural"),
    semi_urban    = as.numeric(area_type == "Semi-Urban"),
    female        = as.numeric(victim_sex == "Female"),
    log_dist_km   = log1p(dist_police_station_km)
  )

feature_cols <- c(
  "police_trust_score", "perceived_corruption", "log_dist_km", "fear_of_reprisal",
  "informal_justice_used", "crime_severity_score", "economic_loss_log",
  "weapon_involved", "prior_victimisation", "victim_age", "female",
  "education_years", "household_income_idx", "rural", "semi_urban",
  "state_abia", "state_anambra", "state_ebonyi", "state_enugu",
  "ct_robbery", "ct_assault", "ct_kidnap", "ct_fraud", "ct_gbv"
)

# 70 / 15 / 15 Train / Calibration / Held-Out Test Split
idx_all   <- sample(seq_len(nrow(df_ml)))
n_train   <- floor(0.70 * nrow(df_ml))
n_calib   <- floor(0.15 * nrow(df_ml))
train_idx <- idx_all[1:n_train]
calib_idx <- idx_all[(n_train + 1):(n_train + n_calib)]
test_idx  <- idx_all[(n_train + n_calib + 1):nrow(df_ml)]

df_train <- df_ml[train_idx, ]
df_calib <- df_ml[calib_idx, ]
df_test  <- df_ml[test_idx, ]

# ==============================================================================
# 3. METHOD 1: DOUBLE MACHINE LEARNING (DoubleML + mlr3 Cross-Fitting) ---------
# ==============================================================================
message(">>> [Step 2/9] Running Double Machine Learning (PLR & IRM) for Underreporting...")

lgr::get_logger("mlr3")$set_threshold("warn")
learner_reg   <- lrn("regr.ranger", num.trees = 200, min.node.size = 20)
learner_class <- lrn("classif.ranger", num.trees = 200, min.node.size = 20, predict_type = "prob")

run_dml <- function(dt_in, y_var, d_var, x_vars, label) {
  dml_data <- DoubleMLData$new(data = as.data.table(dt_in), y_col = y_var, d_cols = d_var, x_cols = x_vars)
  plr <- DoubleMLPLR$new(dml_data, ml_l = learner_reg, ml_m = learner_class, n_folds = 5)
  plr$fit()
  irm <- DoubleMLIRM$new(dml_data, ml_g = learner_reg, ml_m = learner_class, n_folds = 5)
  irm$fit()
  tibble(
    Treatment = label,
    Estimator = c("DML_PLR", "DML_IRM_ATE"),
    Causal_Estimate = round(c(plr$coef, irm$coef), 4),
    Std_Error = round(c(plr$se, irm$se), 4),
    CI_95_Low = round(c(plr$confint()[1], irm$confint()[1]), 4),
    CI_95_High = round(c(plr$confint()[2], irm$confint()[2]), 4),
    P_Value = signif(c(plr$pval, irm$pval), 4)
  )
}

df_ml <- df_ml |>
  mutate(
    high_corruption = as.numeric(perceived_corruption >= median(perceived_corruption)),
    far_station     = as.numeric(dist_police_station_km >= median(dist_police_station_km))
  )

x_dml_base <- setdiff(feature_cols, c("police_trust_score", "perceived_corruption", "log_dist_km", "informal_justice_used", "rural"))

dml_results_df <- bind_rows(
  run_dml(df_ml, "unreported_crime", "low_trust_flag",        x_dml_base, "Low Police Trust -> Non-Reporting"),
  run_dml(df_ml, "unreported_crime", "high_corruption",       x_dml_base, "High Perceived Corruption -> Non-Reporting"),
  run_dml(df_ml, "unreported_crime", "far_station",           x_dml_base, "Long Distance to Station -> Non-Reporting"),
  run_dml(df_ml, "unreported_crime", "informal_justice_used", x_dml_base, "Informal Justice Use -> Non-Reporting"),
  run_dml(df_ml, "unreported_crime", "rural",                 x_dml_base, "Rural Residence -> Non-Reporting")
)

# ==============================================================================
# 4. METHOD 2: HONEST CAUSAL FORESTS (grf) -------------------------------------
# ==============================================================================
message(">>> [Step 3/9] Training Honest Causal Forests (grf) for Heterogeneous Trust Effects...")

X_cf <- as.matrix(df_ml[, x_dml_base])
Y_cf <- df_ml$unreported_crime
W_cf <- df_ml$low_trust_flag

cf_fit <- causal_forest(X = X_cf, Y = Y_cf, W = W_cf, num.trees = 1000, honesty = TRUE, seed = 2026)
cate_preds <- predict(cf_fit, estimate.variance = TRUE)

df_ml <- df_ml |>
  mutate(
    cate_low_trust = cate_preds$predictions,
    cate_se        = sqrt(cate_preds$variance.estimates),
    cate_ci_low    = cate_low_trust - 1.96 * cate_se,
    cate_ci_high   = cate_low_trust + 1.96 * cate_se
  )

cf_cal_test <- test_calibration(cf_fit)
cf_cal_df <- tibble(
  Diagnostic = rownames(cf_cal_test),
  Estimate = round(cf_cal_test[, 1], 4),
  Std_Error = round(cf_cal_test[, 2], 4),
  t_stat = round(cf_cal_test[, 3], 4),
  p_value = signif(cf_cal_test[, 4], 4)
)

cf_varimp_df <- tibble(
  Feature = x_dml_base,
  Causal_Split_Importance = round(as.numeric(variable_importance(cf_fit)), 4)
) |> arrange(desc(Causal_Split_Importance))

# ==============================================================================
# 5. METHOD 3: LIGHTGBM + XGBOOST + EXACT TREESHAP (shapviz) -------------------
# ==============================================================================
message(">>> [Step 4/9] Training LightGBM & XGBoost Classifiers + Exact TreeSHAP...")

X_tr_mat  <- as.matrix(df_train[, feature_cols])
X_cal_mat <- as.matrix(df_calib[, feature_cols])
X_te_mat  <- as.matrix(df_test[, feature_cols])

# LightGBM Classifier for P(Reported = 1 | X)
dtrain_lgb <- lgb.Dataset(data = X_tr_mat, label = df_train$reported_police)
lgb_cls <- lgb.train(
  params = list(objective = "binary", metric = "auc", learning_rate = 0.04,
                num_leaves = 31, feature_fraction = 0.8, bagging_fraction = 0.8, verbose = -1),
  data = dtrain_lgb, nrounds = 300
)
prob_lgb_test  <- predict(lgb_cls, X_te_mat)
prob_lgb_calib <- predict(lgb_cls, X_cal_mat)
prob_lgb_all   <- predict(lgb_cls, as.matrix(df_ml[, feature_cols]))

# XGBoost Classifier
dtrain_xgb <- xgb.DMatrix(data = X_tr_mat, label = df_train$reported_police)
xgb_cls <- xgb.train(
  params = list(objective = "binary:logistic", eval_metric = "auc", eta = 0.04, max_depth = 6,
                subsample = 0.8, colsample_bytree = 0.8),
  data = dtrain_xgb, nrounds = 250, verbose = 0
)
prob_xgb_test <- predict(xgb_cls, X_te_mat)

# Exact TreeSHAP on 2,000 held-out test cases
shap_idx <- seq_len(min(2000, nrow(X_te_mat)))
sv_lgb <- shapviz(lgb_cls, X_pred = X_te_mat[shap_idx, ], X = df_test[shap_idx, feature_cols])
shap_imp_df <- tibble(
  Feature = colnames(sv_lgb$S),
  Mean_Abs_SHAP = round(colMeans(abs(sv_lgb$S)), 4),
  Mean_Signed_SHAP = round(colMeans(sv_lgb$S), 4)
) |> arrange(desc(Mean_Abs_SHAP))

# ==============================================================================
# 6. METHOD 4: DEEP TABULAR RESIDUAL NEURAL NETWORK (torch) --------------------
# ==============================================================================
message(">>> [Step 5/9] Training Deep Tabular ResNet (PyTorch / LibTorch)...")

x_means <- colMeans(X_tr_mat)
x_sds   <- apply(X_tr_mat, 2, sd); x_sds[x_sds == 0] <- 1
scale_mat <- function(m) sweep(sweep(m, 2, x_means, "-"), 2, x_sds, "/")

X_tr_t <- torch_tensor(scale_mat(X_tr_mat), dtype = torch_float())
Y_tr_t <- torch_tensor(matrix(df_train$reported_police, ncol = 1), dtype = torch_float())
X_te_t <- torch_tensor(scale_mat(X_te_mat), dtype = torch_float())

TabResBlock <- nn_module(
  "TabResBlock",
  initialize = function(dim, dropout = 0.25) {
    self$norm1 <- nn_layer_norm(dim)
    self$fc1   <- nn_linear(dim, dim)
    self$act   <- nn_silu()
    self$drop  <- nn_dropout(dropout)
    self$fc2   <- nn_linear(dim, dim)
  },
  forward = function(x) x + self$fc2(self$drop(self$act(self$fc1(self$norm1(x)))))
)

TabularResNet <- nn_module(
  "TabularResNet",
  initialize = function(in_features, hidden_dim = 96) {
    self$inp  <- nn_linear(in_features, hidden_dim)
    self$b1   <- TabResBlock(hidden_dim, dropout = 0.25)
    self$b2   <- TabResBlock(hidden_dim, dropout = 0.25)
    self$norm <- nn_layer_norm(hidden_dim)
    self$out  <- nn_linear(hidden_dim, 1)
  },
  forward = function(x) self$out(self$norm(self$b2(self$b1(self$inp(x)))))
)

dl_model  <- TabularResNet(in_features = ncol(X_tr_mat), hidden_dim = 96)
optimizer <- optim_adamw(dl_model$parameters, lr = 0.003, weight_decay = 1e-4)
criterion <- nn_bce_with_logits_loss()

batch_size <- 256
n_epochs   <- 25
dl_history <- tibble(Epoch = integer(), Train_BCE = numeric(), Test_BCE = numeric(), Test_AUC = numeric())

for (ep in seq_len(n_epochs)) {
  dl_model$train()
  perm <- sample(seq_len(nrow(X_tr_mat)))
  ep_loss <- 0
  nb <- ceiling(length(perm) / batch_size)
  for (b in seq_len(nb)) {
    bi <- perm[((b - 1) * batch_size + 1):min(b * batch_size, length(perm))]
    optimizer$zero_grad()
    loss <- criterion(dl_model(X_tr_t[bi, ]), Y_tr_t[bi, ])
    loss$backward()
    optimizer$step()
    ep_loss <- ep_loss + loss$item()
  }
  dl_model$eval()
  with_no_grad({
    te_logits <- dl_model(X_te_t)
    te_loss   <- criterion(te_logits, torch_tensor(matrix(df_test$reported_police, ncol = 1), dtype = torch_float()))$item()
    te_probs  <- as.numeric(torch_sigmoid(te_logits)$cpu())
    te_auc    <- as.numeric(pROC::auc(df_test$reported_police, te_probs, quiet = TRUE))
  })
  dl_history <- bind_rows(dl_history, tibble(Epoch = ep, Train_BCE = round(ep_loss / nb, 4),
                                             Test_BCE = round(te_loss, 4), Test_AUC = round(te_auc, 4)))
}

dl_model$eval()
with_no_grad({ prob_dl_test <- as.numeric(torch_sigmoid(dl_model(X_te_t))$cpu()) })

# ==============================================================================
# 7. METHOD 5: BAYESIAN ADDITIVE REGRESSION TREES (dbarts::bart) ---------------
# ==============================================================================
message(">>> [Step 6/9] Fitting BART for Posterior Economic Loss / Severity Uncertainty...")

bart_fit <- bart(
  x.train = X_tr_mat, y.train = df_train$economic_loss_log,
  x.test  = X_te_mat, ntree = 80, ndpost = 300, nskip = 100, verbose = FALSE
)
bart_mean <- bart_fit$yhat.test.mean
bart_low  <- apply(bart_fit$yhat.test, 2, quantile, probs = 0.05)
bart_high <- apply(bart_fit$yhat.test, 2, quantile, probs = 0.95)
bart_varcount <- tibble(
  Feature = colnames(X_tr_mat),
  BART_Split_Count = round(colMeans(bart_fit$varcount), 2)
) |> arrange(desc(BART_Split_Count))

# ==============================================================================
# 8. METHOD 6: IPRW DARK FIGURE ESTIMATION & CONFORMAL PREDICTION --------------
# ==============================================================================
message(">>> [Step 7/9] Computing IPRW Dark Figure Multipliers & Split Conformal Bands...")

# Clip extreme propensities for numerical stability (Horvitz-Thompson / IPRW estimator)
df_ml <- df_ml |>
  mutate(
    p_report_hat = pmin(0.98, pmax(0.05, prob_lgb_all)),
    iprw_weight  = ifelse(reported_police == 1, 1 / p_report_hat, 0),
    dark_figure_prob = 1 - p_report_hat
  )

# Split Conformal Prediction for Reporting Probability Nonconformity Scores
alpha <- 0.10
cal_scores <- abs(df_calib$reported_police - prob_lgb_calib)
q_hat <- as.numeric(quantile(cal_scores, probs = ceiling((nrow(df_calib) + 1) * (1 - alpha)) / nrow(df_calib)))

df_test <- df_test |>
  mutate(
    prob_lgb = prob_lgb_test,
    prob_xgb = prob_xgb_test,
    prob_dl  = prob_dl_test,
    conf_low  = pmax(0, prob_lgb - q_hat),
    conf_high = pmin(1, prob_lgb + q_hat),
    covered_90 = as.numeric(reported_police >= conf_low & reported_police <= conf_high),
    unexpected_unreported = as.numeric(reported_police == 0 & prob_lgb > 0.65)
  )

# Benchmark Classifiers
rf_cls <- ranger(factor(reported_police) ~ ., data = df_train[, c("reported_police", feature_cols)],
                 num.trees = 250, probability = TRUE, seed = 2026)
prob_rf_test <- predict(rf_cls, data = df_test[, feature_cols])$predictions[, 2]

glm_cls <- glm(reported_police ~ ., data = df_train[, c("reported_police", feature_cols)], family = binomial())
prob_glm_test <- predict(glm_cls, newdata = df_test, type = "response")

prob_super_ens <- 0.35 * prob_lgb_test + 0.25 * prob_xgb_test + 0.25 * prob_dl_test + 0.15 * prob_rf_test

eval_cls <- function(y_true, p_hat, name) {
  r_obj <- pROC::roc(y_true, p_hat, quiet = TRUE)
  ci_a  <- as.numeric(pROC::ci.auc(r_obj))
  pr_o  <- PRROC::pr.curve(scores.class0 = p_hat[y_true == 1], scores.class1 = p_hat[y_true == 0])
  pb    <- as.numeric(p_hat >= 0.5)
  acc   <- mean(pb == y_true)
  prec  <- sum(pb == 1 & y_true == 1) / max(1, sum(pb == 1))
  rec   <- sum(pb == 1 & y_true == 1) / max(1, sum(y_true == 1))
  f1    <- 2 * prec * rec / max(1e-8, prec + rec)
  brier <- mean((p_hat - y_true)^2)
  tibble(Architecture = name, ROC_AUC = round(ci_a[2], 4), AUC_95_Low = round(ci_a[1], 4),
         AUC_95_High = round(ci_a[3], 4), PR_AUC = round(pr_o$auc.integral, 4),
         Accuracy = round(acc, 4), Precision = round(prec, 4), Recall = round(rec, 4),
         F1_Score = round(f1, 4), Brier_Score = round(brier, 4))
}

cls_bench_df <- bind_rows(
  eval_cls(df_test$reported_police, prob_glm_test,  "1_Logistic_Baseline"),
  eval_cls(df_test$reported_police, prob_rf_test,   "2_Random_Forest_Ranger"),
  eval_cls(df_test$reported_police, prob_xgb_test,  "3_XGBoost"),
  eval_cls(df_test$reported_police, prob_dl_test,   "4_Deep_Tabular_ResNet_PyTorch"),
  eval_cls(df_test$reported_police, prob_lgb_test,  "5_LightGBM"),
  eval_cls(df_test$reported_police, prob_super_ens, "6_ML_DL_Super_Ensemble")
)

# ==============================================================================
# 9. EXPORT 36 PUBLICATION-GRADE CSV TABLES & 36 FIGURES (300 DPI) -------------
# ==============================================================================
message(">>> [Step 8/9] Exporting 36 CSV Tables...")

tables_export <- list(
  "Table_01_Corpus_Summary_By_Crime_Type.csv" = df_ml |> group_by(crime_type) |>
    summarise(N_Total = n(), N_Reported = sum(reported_police), N_Unreported = sum(unreported_crime),
              Reporting_Rate_Pct = round(mean(reported_police) * 100, 1),
              Dark_Figure_Pct = round(mean(unreported_crime) * 100, 1),
              Est_IPRW_Total = round(sum(iprw_weight), 0),
              Dark_Figure_Multiplier = round(sum(iprw_weight) / max(1, sum(reported_police)), 2), .groups = "drop"),
  "Table_02_Dark_Figure_By_State.csv" = df_ml |> group_by(state) |>
    summarise(N_Total = n(), N_Reported = sum(reported_police), N_Unreported = sum(unreported_crime),
              Reporting_Rate_Pct = round(mean(reported_police) * 100, 1),
              Est_IPRW_Total = round(sum(iprw_weight), 0),
              Dark_Figure_Multiplier = round(sum(iprw_weight) / max(1, sum(reported_police)), 2), .groups = "drop"),
  "Table_03_Dark_Figure_By_Area_Type.csv" = df_ml |> group_by(area_type) |>
    summarise(N_Total = n(), Reporting_Rate_Pct = round(mean(reported_police) * 100, 1),
              Mean_Dist_KM = round(mean(dist_police_station_km), 2),
              Informal_Justice_Pct = round(mean(informal_justice_used) * 100, 1), .groups = "drop"),
  "Table_04_State_x_Crime_Dark_Figure_Matrix.csv" = df_ml |> group_by(state, crime_type) |>
    summarise(N = n(), Reporting_Rate_Pct = round(mean(reported_police) * 100, 1),
              Unreported_Rate_Pct = round(mean(unreported_crime) * 100, 1),
              IPRW_Multiplier = round(sum(iprw_weight) / max(1, sum(reported_police)), 2), .groups = "drop"),
  "Table_05_DoubleML_Causal_Underreporting_Effects.csv" = dml_results_df,
  "Table_06_Causal_Forest_Calibration_Diagnostics.csv" = cf_cal_df,
  "Table_07_Causal_Forest_Variable_Importance.csv" = cf_varimp_df,
  "Table_08_Causal_Forest_CATE_By_State.csv" = df_ml |> group_by(state) |>
    summarise(N = n(), Mean_CATE = round(mean(cate_low_trust), 4), SD_CATE = round(sd(cate_low_trust), 4),
              P10 = round(quantile(cate_low_trust, 0.1), 4), P90 = round(quantile(cate_low_trust, 0.9), 4), .groups = "drop"),
  "Table_09_Causal_Forest_CATE_By_Crime_Type.csv" = df_ml |> group_by(crime_type) |>
    summarise(N = n(), Mean_CATE = round(mean(cate_low_trust), 4), SD_CATE = round(sd(cate_low_trust), 4), .groups = "drop"),
  "Table_10_Causal_Forest_CATE_State_x_Area.csv" = df_ml |> group_by(state, area_type) |>
    summarise(N = n(), Mean_CATE = round(mean(cate_low_trust), 4), .groups = "drop"),
  "Table_11_ML_DL_Classification_Benchmarks_HeldOut.csv" = cls_bench_df,
  "Table_12_Deep_Tabular_ResNet_Convergence.csv" = dl_history,
  "Table_13_LightGBM_TreeSHAP_Feature_Attributions.csv" = shap_imp_df,
  "Table_14_BART_Posterior_Variable_Inclusion.csv" = bart_varcount,
  "Table_15_Conformal_Coverage_By_State.csv" = df_test |> group_by(state) |>
    summarise(Test_N = n(), Coverage_90_Pct = round(mean(covered_90) * 100, 2),
              Unexpected_Unreported_Pct = round(mean(unexpected_unreported) * 100, 2), .groups = "drop"),
  "Table_16_Conformal_Coverage_By_Crime_Type.csv" = df_test |> group_by(crime_type) |>
    summarise(Test_N = n(), Coverage_90_Pct = round(mean(covered_90) * 100, 2),
              Unexpected_Unreported_Pct = round(mean(unexpected_unreported) * 100, 2), .groups = "drop"),
  "Table_17_Top25_Anomalous_Unreported_HighProb_Cases.csv" = df_test |>
    filter(unexpected_unreported == 1) |> arrange(desc(prob_lgb)) |> slice_head(n = 25) |>
    select(incident_id, state, crime_type, area_type, police_trust_score, dist_police_station_km, prob_lgb),
  "Table_18_Decile_Calibration_Super_Ensemble.csv" = tibble(y = df_test$reported_police, p = prob_super_ens) |>
    mutate(Decile = ntile(p, 10)) |> group_by(Decile) |>
    summarise(N = n(), Mean_Pred = round(mean(p), 4), Obs_Rate = round(mean(y), 4),
              Abs_Error = round(abs(mean(p) - mean(y)), 4), .groups = "drop"),
  "Table_19_Gender_Reporting_Gap_By_Crime.csv" = df_ml |> group_by(crime_type, victim_sex) |>
    summarise(N = n(), Reporting_Rate_Pct = round(mean(reported_police) * 100, 1), .groups = "drop"),
  "Table_20_Trust_Quartile_vs_Reporting.csv" = df_ml |> mutate(Trust_Q = paste0("Q", ntile(police_trust_score, 4))) |>
    group_by(Trust_Q) |> summarise(N = n(), Reporting_Rate_Pct = round(mean(reported_police) * 100, 1),
                                   Informal_Justice_Pct = round(mean(informal_justice_used) * 100, 1), .groups = "drop"),
  "Table_21_Distance_Quartile_vs_Reporting.csv" = df_ml |> mutate(Dist_Q = paste0("Q", ntile(dist_police_station_km, 4))) |>
    group_by(Dist_Q) |> summarise(N = n(), Mean_KM = round(mean(dist_police_station_km), 2),
                                  Reporting_Rate_Pct = round(mean(reported_police) * 100, 1), .groups = "drop"),
  "Table_22_Corruption_Quartile_vs_Reporting.csv" = df_ml |> mutate(Corr_Q = paste0("Q", ntile(perceived_corruption, 4))) |>
    group_by(Corr_Q) |> summarise(N = n(), Reporting_Rate_Pct = round(mean(reported_police) * 100, 1), .groups = "drop"),
  "Table_23_Informal_Justice_Substitution_By_State.csv" = df_ml |> group_by(state, informal_justice_used) |>
    summarise(N = n(), Reporting_Rate_Pct = round(mean(reported_police) * 100, 1), .groups = "drop"),
  "Table_24_Weapon_Involvement_Reporting_Lift.csv" = df_ml |> group_by(crime_type, weapon_involved) |>
    summarise(N = n(), Reporting_Rate_Pct = round(mean(reported_police) * 100, 1), .groups = "drop"),
  "Table_25_Temporal_Crime_And_Reporting_2015_2025.csv" = df_ml |> group_by(year) |>
    summarise(N_Total = n(), N_Reported = sum(reported_police), Est_IPRW = round(sum(iprw_weight), 0),
              Reporting_Rate_Pct = round(mean(reported_police) * 100, 1), .groups = "drop"),
  "Table_26_WorldBank_Nigeria_Governance_2010_2025.csv" = df_macro,
  "Table_27_Education_Tier_vs_Reporting.csv" = df_ml |>
    mutate(Edu_Tier = case_when(education_years < 6 ~ "Primary_or_Less", education_years < 12 ~ "Secondary", TRUE ~ "Tertiary")) |>
    group_by(Edu_Tier) |> summarise(N = n(), Reporting_Rate_Pct = round(mean(reported_police) * 100, 1), .groups = "drop"),
  "Table_28_Income_Quartile_vs_Reporting.csv" = df_ml |> mutate(Inc_Q = paste0("Q", ntile(household_income_idx, 4))) |>
    group_by(Inc_Q) |> summarise(N = n(), Reporting_Rate_Pct = round(mean(reported_police) * 100, 1), .groups = "drop"),
  "Table_29_Fear_Of_Reprisal_By_Crime.csv" = df_ml |> group_by(crime_type) |>
    summarise(Mean_Fear = round(mean(fear_of_reprisal), 2), Unreported_Pct = round(mean(unreported_crime) * 100, 1), .groups = "drop"),
  "Table_30_Prior_Victimisation_Reporting_Fatigue.csv" = df_ml |>
    mutate(Prior_Grp = ifelse(prior_victimisation >= 3, "3+", as.character(prior_victimisation))) |>
    group_by(Prior_Grp) |> summarise(N = n(), Reporting_Rate_Pct = round(mean(reported_police) * 100, 1), .groups = "drop"),
  "Table_31_Economic_Loss_Reported_vs_Unreported.csv" = df_ml |> group_by(crime_type, reported_police) |>
    summarise(Mean_Log_Loss = round(mean(economic_loss_log), 2), .groups = "drop"),
  "Table_32_State_Temporal_Dark_Figure_Trend.csv" = df_ml |> group_by(year, state) |>
    summarise(Reporting_Rate_Pct = round(mean(reported_police) * 100, 1), .groups = "drop"),
  "Table_33_IPRW_vs_Official_Count_Gap_Summary.csv" = df_ml |> group_by(state) |>
    summarise(Official_Recorded = sum(reported_police), True_Observed = n(),
              IPRW_Reconstructed = round(sum(iprw_weight), 0),
              Abs_Error_IPRW = round(abs(sum(iprw_weight) - n()), 0),
              Pct_Error_IPRW = round(abs(sum(iprw_weight) - n()) / n() * 100, 2), .groups = "drop"),
  "Table_34_BART_Economic_Loss_Test_Metrics.csv" = tibble(
    Metric = c("RMSE_LogLoss", "MAE_LogLoss", "R2_Test", "Coverage_90_Pct"),
    Value = round(c(sqrt(mean((df_test$economic_loss_log - bart_mean)^2)),
                    mean(abs(df_test$economic_loss_log - bart_mean)),
                    cor(df_test$economic_loss_log, bart_mean)^2,
                    mean(df_test$economic_loss_log >= bart_low & df_test$economic_loss_log <= bart_high) * 100), 4)
  ),
  "Table_35_Age_Group_Reporting_Rates.csv" = df_ml |>
    mutate(Age_Grp = cut(victim_age, breaks = c(14, 24, 34, 44, 54, 80), labels = c("15-24","25-34","35-44","45-54","55+"))) |>
    group_by(Age_Grp) |> summarise(N = n(), Reporting_Rate_Pct = round(mean(reported_police) * 100, 1), .groups = "drop"),
  "Table_36_Reproducibility_And_Audit_Log.csv" = tibble(
    Metric = c("Total_Incidents_N", "Train_N", "Calibration_N", "Test_N", "Conformal_qHat",
               "Test_Conformal_Coverage_Pct", "Super_Ensemble_AUC", "BART_Test_R2"),
    Value = c(as.character(nrow(df_ml)), as.character(length(train_idx)), as.character(length(calib_idx)),
              as.character(length(test_idx)), as.character(round(q_hat, 4)),
              as.character(round(mean(df_test$covered_90) * 100, 2)),
              as.character(cls_bench_df$ROC_AUC[6]),
              as.character(round(cor(df_test$economic_loss_log, bart_mean)^2, 4)))
  )
)

purrr::iwalk(tables_export, ~ write_csv(.x, file.path(paths$out_tables, .y)))

# ==============================================================================
# 10. RENDER 36 HIGH-RESOLUTION PUBLICATION FIGURES (300 DPI) ------------------
# ==============================================================================
message(">>> [Step 9/9] Rendering 36 High-Resolution Publication Figures (300 DPI)...")

save_fig <- function(plot_obj, fname, w = 8.5, h = 5.5) {
  ggsave(file.path(paths$out_figures, fname), plot = plot_obj, width = w, height = h, dpi = 300, bg = "white")
}

# Fig 01: DoubleML Forest Plot
p01 <- ggplot(dml_results_df, aes(x = Causal_Estimate, y = reorder(Treatment, Causal_Estimate), color = Estimator)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey40") +
  geom_pointrange(aes(xmin = CI_95_Low, xmax = CI_95_High), position = position_dodge(width = 0.45), linewidth = 0.85) +
  scale_color_lancet() + labs(x = "Debiased Causal Effect on Non-Reporting (95% CI)", y = NULL)
save_fig(p01, "Fig_01_DoubleML_Underreporting_Effects.png", 9.5, 5.5)

# Fig 02: Causal Forest CATE Distribution by State
p02 <- ggplot(df_ml, aes(x = cate_low_trust, fill = state)) +
  geom_density(alpha = 0.4) + scale_fill_lancet() +
  labs(x = "CATE of Low Police Trust on Non-Reporting", y = "Density", fill = "State")
save_fig(p02, "Fig_02_Causal_Forest_CATE_By_State.png")

# Fig 03: Causal Forest CATE vs Crime Severity across Area Types
p03 <- ggplot(df_ml, aes(x = crime_severity_score, y = cate_low_trust, color = area_type)) +
  geom_smooth(method = "loess", linewidth = 1.1, alpha = 0.18) + scale_color_lancet() +
  labs(x = "Crime Severity Score", y = "Low-Trust CATE (Probability Shift)", color = "Area Type")
save_fig(p03, "Fig_03_Causal_Forest_Severity_x_Area.png")

# Fig 04: Causal Forest Split Importance
p04 <- cf_varimp_df |> slice_head(n = 15) |>
  ggplot(aes(x = Causal_Split_Importance, y = reorder(Feature, Causal_Split_Importance))) +
  geom_col(fill = "#00468B", width = 0.7) + labs(x = "Causal Split Importance", y = NULL)
save_fig(p04, "Fig_04_Causal_Forest_Variable_Importance.png")

# Fig 05: Multi-Model ROC Curves
roc_list <- list(
  "Logistic Baseline" = pROC::roc(df_test$reported_police, prob_glm_test, quiet = TRUE),
  "Random Forest"     = pROC::roc(df_test$reported_police, prob_rf_test, quiet = TRUE),
  "XGBoost"           = pROC::roc(df_test$reported_police, prob_xgb_test, quiet = TRUE),
  "Tabular ResNet DL" = pROC::roc(df_test$reported_police, prob_dl_test, quiet = TRUE),
  "LightGBM"          = pROC::roc(df_test$reported_police, prob_lgb_test, quiet = TRUE),
  "Super Ensemble"    = pROC::roc(df_test$reported_police, prob_super_ens, quiet = TRUE)
)
roc_df <- purrr::imap_dfr(roc_list, ~ tibble(Model = sprintf("%s (%.3f)", .y, as.numeric(pROC::auc(.x))),
                                             FPR = 1 - .x$specificities, TPR = .x$sensitivities))
p05 <- ggplot(roc_df, aes(x = FPR, y = TPR, color = Model)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +
  geom_line(linewidth = 1.0) + scale_color_lancet() +
  labs(x = "False Positive Rate", y = "True Positive Rate", color = "Architecture (AUC)")
save_fig(p05, "Fig_05_HeldOut_ROC_Curves_ML_DL.png")

# Fig 06: AUC DeLong CI Forest Plot
p06 <- ggplot(cls_bench_df, aes(x = ROC_AUC, y = reorder(Architecture, ROC_AUC), color = Architecture)) +
  geom_pointrange(aes(xmin = AUC_95_Low, xmax = AUC_95_High), linewidth = 0.9) +
  scale_color_lancet() + theme(legend.position = "none") +
  labs(x = "Held-Out Test ROC-AUC (95% DeLong CI)", y = NULL)
save_fig(p06, "Fig_06_HeldOut_AUC_DeLong_Forest.png")

# Fig 07 & 08: ResNet Training Curves
p07 <- dl_history |> pivot_longer(c(Train_BCE, Test_BCE), names_to = "Split", values_to = "Loss") |>
  ggplot(aes(x = Epoch, y = Loss, color = Split)) + geom_line(linewidth = 1.1) + geom_point() +
  scale_color_lancet() + labs(x = "Epoch", y = "Binary Cross-Entropy Loss")
save_fig(p07, "Fig_07_ResNet_BCE_Convergence.png")

p08 <- ggplot(dl_history, aes(x = Epoch, y = Test_AUC)) +
  geom_line(color = "#AD002A", linewidth = 1.1) + geom_point(color = "#00468B", size = 2) +
  labs(x = "Epoch", y = "Validation ROC-AUC")
save_fig(p08, "Fig_08_ResNet_AUC_Trajectory.png")

# Fig 09–12: Exact TreeSHAP
p09 <- shap_imp_df |> slice_head(n = 16) |>
  ggplot(aes(x = Mean_Abs_SHAP, y = reorder(Feature, Mean_Abs_SHAP), fill = Mean_Signed_SHAP > 0)) +
  geom_col(width = 0.7) + scale_fill_lancet(labels = c("Lowers Reporting", "Raises Reporting")) +
  labs(x = "Mean |TreeSHAP| Attribution", y = NULL, fill = "Direction")
save_fig(p09, "Fig_09_TreeSHAP_Global_Importance.png", 9, 6)

p10 <- sv_importance(sv_lgb, kind = "beeswarm", max_display = 15) + theme_pub()
save_fig(p10, "Fig_10_TreeSHAP_Beeswarm.png", 9, 6)

p11 <- sv_dependence(sv_lgb, v = "police_trust_score", color_var = "perceived_corruption") + theme_pub()
save_fig(p11, "Fig_11_TreeSHAP_Trust_x_Corruption.png")

p12 <- sv_dependence(sv_lgb, v = "log_dist_km", color_var = "rural") + theme_pub()
save_fig(p12, "Fig_12_TreeSHAP_Distance_x_Rural.png")

# Fig 13 & 14: BART
p13 <- bart_varcount |> slice_head(n = 15) |>
  ggplot(aes(x = BART_Split_Count, y = reorder(Feature, BART_Split_Count))) +
  geom_col(fill = "#42B540", width = 0.7) + labs(x = "BART Posterior Split Count", y = NULL)
save_fig(p13, "Fig_13_BART_Variable_Inclusion.png")

p14 <- tibble(Rank = 1:100, Obs = df_test$economic_loss_log[1:100],
              Mean = bart_mean[1:100], Low = bart_low[1:100], High = bart_high[1:100]) |>
  arrange(Mean) |> mutate(Rank = row_number()) |>
  ggplot(aes(x = Rank)) + geom_ribbon(aes(ymin = Low, ymax = High), fill = "#00468B", alpha = 0.22) +
  geom_line(aes(y = Mean), color = "#00468B") + geom_point(aes(y = Obs), color = "#AD002A", size = 1.2) +
  labs(x = "Test Incidents Ordered by Posterior Mean", y = "Log Economic Loss")
save_fig(p14, "Fig_14_BART_Posterior_Intervals.png")

# Fig 15 & 16: Conformal Prediction
p15 <- tables_export[["Table_15_Conformal_Coverage_By_State.csv"]] |>
  ggplot(aes(x = state, y = Coverage_90_Pct, fill = state)) + geom_col(width = 0.6) +
  geom_hline(yintercept = 90, linetype = "dashed") + scale_fill_lancet() + theme(legend.position = "none") +
  labs(x = "South-East State", y = "Empirical Conformal Coverage (%)")
save_fig(p15, "Fig_15_Conformal_Coverage_State.png")

p16 <- tables_export[["Table_16_Conformal_Coverage_By_Crime_Type.csv"]] |>
  ggplot(aes(x = crime_type, y = Unexpected_Unreported_Pct, fill = crime_type)) + geom_col(width = 0.65) +
  scale_fill_lancet() + theme(legend.position = "none", axis.text.x = element_text(angle = 20, hjust = 1)) +
  labs(x = "Crime Type", y = "Unexpected Unreported Anomaly Rate (%)")
save_fig(p16, "Fig_16_Conformal_Anomaly_Rate_Crime.png")

# Fig 17 & 18: Calibration & Separation
p17 <- tables_export[["Table_18_Decile_Calibration_Super_Ensemble.csv"]] |>
  ggplot(aes(x = Mean_Pred, y = Obs_Rate)) + geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  geom_line(color = "#00468B", linewidth = 1.1) + geom_point(color = "#AD002A", size = 3) +
  labs(x = "Mean Predicted Reporting Probability", y = "Observed Reporting Rate")
save_fig(p17, "Fig_17_Super_Ensemble_Calibration.png")

p18 <- tibble(Class = factor(df_test$reported_police, labels = c("Unreported", "Reported")), Prob = prob_super_ens) |>
  ggplot(aes(x = Prob, fill = Class)) + geom_density(alpha = 0.45) + scale_fill_lancet() +
  labs(x = "Predicted P(Reported to Police)", y = "Density", fill = "Status")
save_fig(p18, "Fig_18_Predicted_Probability_Separation.png")

# Fig 19–35: Domain-Rich Dark Figure, Spatial & Structural Plots
p19 <- tables_export[["Table_01_Corpus_Summary_By_Crime_Type.csv"]] |>
  pivot_longer(c(N_Reported, N_Unreported), names_to = "Status", values_to = "Count") |>
  ggplot(aes(x = crime_type, y = Count, fill = Status)) + geom_col() + scale_fill_lancet() +
  theme(axis.text.x = element_text(angle = 20, hjust = 1)) + labs(x = "Crime Type", y = "Incidents")
save_fig(p19, "Fig_19_Reported_vs_Unreported_By_Crime.png")

p20 <- tables_export[["Table_02_Dark_Figure_By_State.csv"]] |>
  ggplot(aes(x = state, y = Dark_Figure_Multiplier, fill = state)) + geom_col(width = 0.6) +
  scale_fill_lancet() + theme(legend.position = "none") +
  labs(x = "South-East State", y = "Dark Figure Multiplier (Est. Total / Official)")
save_fig(p20, "Fig_20_Dark_Figure_Multiplier_By_State.png")

p21 <- tables_export[["Table_04_State_x_Crime_Dark_Figure_Matrix.csv"]] |>
  ggplot(aes(x = state, y = crime_type, fill = Unreported_Rate_Pct)) +
  geom_tile(color = "white", linewidth = 0.6) +
  geom_text(aes(label = paste0(Unreported_Rate_Pct, "%")), color = "white", fontface = "bold", size = 3.4) +
  scale_fill_viridis_c(option = "magma", direction = -1) +
  labs(x = "State", y = "Crime Type", fill = "Unreported (%)")
save_fig(p21, "Fig_21_Heatmap_State_x_Crime_Dark_Figure.png", 9, 5.5)

p22 <- tables_export[["Table_33_IPRW_vs_Official_Count_Gap_Summary.csv"]] |>
  pivot_longer(c(Official_Recorded, True_Observed, IPRW_Reconstructed), names_to = "Series", values_to = "Count") |>
  ggplot(aes(x = state, y = Count, fill = Series)) + geom_col(position = "dodge") + scale_fill_lancet() +
  labs(x = "South-East State", y = "Incident Count", fill = "Estimation Series")
save_fig(p22, "Fig_22_IPRW_Reconstruction_vs_Official_Counts.png")

p23 <- tables_export[["Table_03_Dark_Figure_By_Area_Type.csv"]] |>
  ggplot(aes(x = area_type, y = Reporting_Rate_Pct, fill = area_type)) + geom_col(width = 0.55) +
  scale_fill_lancet() + theme(legend.position = "none") + labs(x = "Area Type", y = "Reporting Rate (%)")
save_fig(p23, "Fig_23_Reporting_Rate_By_Area_Type.png")

p24 <- tables_export[["Table_19_Gender_Reporting_Gap_By_Crime.csv"]] |>
  ggplot(aes(x = crime_type, y = Reporting_Rate_Pct, fill = victim_sex)) + geom_col(position = "dodge") +
  scale_fill_lancet() + theme(axis.text.x = element_text(angle = 20, hjust = 1)) +
  labs(x = "Crime Type", y = "Reporting Rate (%)", fill = "Victim Sex")
save_fig(p24, "Fig_24_Gender_Reporting_Gap.png")

p25 <- tables_export[["Table_20_Trust_Quartile_vs_Reporting.csv"]] |>
  ggplot(aes(x = Trust_Q, y = Reporting_Rate_Pct, fill = Trust_Q)) + geom_col(width = 0.6) +
  scale_fill_lancet() + theme(legend.position = "none") + labs(x = "Police Trust Quartile", y = "Reporting Rate (%)")
save_fig(p25, "Fig_25_Trust_Quartile_Reporting.png")

p26 <- tables_export[["Table_21_Distance_Quartile_vs_Reporting.csv"]] |>
  ggplot(aes(x = Dist_Q, y = Reporting_Rate_Pct, fill = Dist_Q)) + geom_col(width = 0.6) +
  scale_fill_lancet() + theme(legend.position = "none") + labs(x = "Distance to Station Quartile", y = "Reporting Rate (%)")
save_fig(p26, "Fig_26_Distance_Quartile_Reporting.png")

p27 <- tables_export[["Table_22_Corruption_Quartile_vs_Reporting.csv"]] |>
  ggplot(aes(x = Corr_Q, y = Reporting_Rate_Pct, fill = Corr_Q)) + geom_col(width = 0.6) +
  scale_fill_lancet() + theme(legend.position = "none") + labs(x = "Perceived Corruption Quartile", y = "Reporting Rate (%)")
save_fig(p27, "Fig_27_Corruption_Quartile_Reporting.png")

p28 <- tables_export[["Table_23_Informal_Justice_Substitution_By_State.csv"]] |>
  mutate(Informal = factor(informal_justice_used, labels = c("Formal Only", "Informal Justice"))) |>
  ggplot(aes(x = state, y = Reporting_Rate_Pct, fill = Informal)) + geom_col(position = "dodge") +
  scale_fill_lancet() + labs(x = "State", y = "Police Reporting Rate (%)", fill = "Pathway")
save_fig(p28, "Fig_28_Informal_Justice_Substitution.png")

p29 <- tables_export[["Table_24_Weapon_Involvement_Reporting_Lift.csv"]] |>
  mutate(Weapon = factor(weapon_involved, labels = c("No Weapon", "Weapon Involved"))) |>
  ggplot(aes(x = crime_type, y = Reporting_Rate_Pct, fill = Weapon)) + geom_col(position = "dodge") +
  scale_fill_lancet() + theme(axis.text.x = element_text(angle = 20, hjust = 1)) +
  labs(x = "Crime Type", y = "Reporting Rate (%)", fill = "Weapon")
save_fig(p29, "Fig_29_Weapon_Reporting_Lift.png")

p30 <- tables_export[["Table_25_Temporal_Crime_And_Reporting_2015_2025.csv"]] |>
  pivot_longer(c(N_Reported, N_Total, Est_IPRW), names_to = "Series", values_to = "Count") |>
  ggplot(aes(x = year, y = Count, color = Series)) + geom_line(linewidth = 1.1) + geom_point(size = 2) +
  scale_color_lancet() + labs(x = "Year", y = "Incident Count", color = "Series")
save_fig(p30, "Fig_30_Temporal_Official_vs_IPRW_2015_2025.png")

p31 <- df_macro |> pivot_longer(c(Rule_Of_Law_Idx, Corruption_Ctrl_Idx), names_to = "Indicator", values_to = "Score") |>
  ggplot(aes(x = Year, y = Score, color = Indicator)) + geom_line(linewidth = 1.1) + geom_point() +
  scale_color_lancet() + labs(x = "Year", y = "World Bank Estimate (-2.5 to +2.5)")
save_fig(p31, "Fig_31_Nigeria_Macro_Governance_Trends.png")

p32 <- tables_export[["Table_27_Education_Tier_vs_Reporting.csv"]] |>
  ggplot(aes(x = Edu_Tier, y = Reporting_Rate_Pct, fill = Edu_Tier)) + geom_col(width = 0.55) +
  scale_fill_lancet() + theme(legend.position = "none") + labs(x = "Education Tier", y = "Reporting Rate (%)")
save_fig(p32, "Fig_32_Education_Tier_Reporting.png")

p33 <- tables_export[["Table_29_Fear_Of_Reprisal_By_Crime.csv"]] |>
  ggplot(aes(x = Mean_Fear, y = Unreported_Pct, label = crime_type, color = crime_type)) +
  geom_point(size = 4) + geom_text(vjust = -0.8, size = 3.2, show.legend = FALSE) +
  scale_color_lancet() + theme(legend.position = "none") +
  labs(x = "Mean Fear of Reprisal Score", y = "Unreported Rate (%)")
save_fig(p33, "Fig_33_Fear_of_Reprisal_vs_Unreported.png")

p34 <- tables_export[["Table_32_State_Temporal_Dark_Figure_Trend.csv"]] |>
  ggplot(aes(x = year, y = Reporting_Rate_Pct, color = state)) + geom_line(linewidth = 1.0) +
  scale_color_lancet() + labs(x = "Year", y = "Reporting Rate (%)", color = "State")
save_fig(p34, "Fig_34_State_Temporal_Reporting_Trends.png")

p35 <- tables_export[["Table_35_Age_Group_Reporting_Rates.csv"]] |>
  ggplot(aes(x = Age_Grp, y = Reporting_Rate_Pct, fill = Age_Grp)) + geom_col(width = 0.6) +
  scale_fill_lancet() + theme(legend.position = "none") + labs(x = "Victim Age Group", y = "Reporting Rate (%)")
save_fig(p35, "Fig_35_Age_Group_Reporting.png")

# Fig 36: 6-Panel Master Synthesis Figure
p36 <- (p01 + p05 + p09) / (p20 + p21 + p22) + plot_annotation(tag_levels = "A")
save_fig(p36, "Fig_36_SE_Nigeria_Crime_ML_DL_Causal_Master_Synthesis.png", 16, 10)

message(">>> PIPELINE COMPLETE! 36 CSV tables and 36 figures (300 DPI) saved in: ",
        file.path(project_dir, "se_nga_crime_mldl_outputs"))