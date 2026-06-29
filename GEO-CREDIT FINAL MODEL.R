# =============================================================================
# CREDIT SCORING MODEL - AGRICULTURAL FARMERS
# Logistic Regression + WoE/IV → FICO Score (300-850)
# =============================================================================
# Required packages:
#   install.packages(c("readxl","scorecard","ROCR","caret","ggplot2","dplyr","writexl","ResourceSelection"))# =============================================================================

library(readxl)
library(scorecard)
library(ROCR)
library(caret)
library(ggplot2)
library(dplyr)
library(writexl)
library(ResourceSelection)
# =============================================================================
# 1. DATA LOADING
# =============================================================================

df <- MODEL_DATA_integrated_EO

# Rename target variable for scorecard package compatibility
df <- df %>% rename(target = Default_Flag)

# Define ID variables to be excluded from modelling
id_vars <- c("Farmer_ID", "Loan_ID")

cat("=== DATASET ===\n")
cat("Observations:", nrow(df), "\n")
cat("Variables:", ncol(df), "\n")
cat("Default rate:", round(mean(df$target), 3), "\n")
cat("Good:", sum(df$target == 0), "| Bad:", sum(df$target == 1), "\n\n")

# =============================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================

# Target variable distribution
cat("=== TARGET DISTRIBUTION ===\n")
print(table(df$target))

# Default rate by categorical variable
cat_vars <- c("Sub_County", "Crop_Type", "Irrigation_Status",
              "Loan_Type", "Age_Bracket", "Gender")

cat("\n=== DEFAULT RATE BY CATEGORICAL VARIABLE ===\n")
for (v in cat_vars) {
  cat("\n---", v, "---\n")
  tab <- df %>%
    group_by(!!sym(v)) %>%
    summarise(N = n(),
              Bads = sum(target),
              DR = round(mean(target), 3)) %>%
    arrange(desc(DR))
  print(as.data.frame(tab))
}

# Numeric variable means stratified by target
num_vars <- c("Farm_Size_acres", "Loan_KES", "Years_Farming",
              "rainfall_mean", "rainfall_max_10day", "rainfall_anomaly",
              "lai_mean", "lai_peak", "lai_min",
              "ndvi_mean", "ndvi_peak", "ndvi_min", "ndvi_std",
              "evi_mean", "evi_peak")

cat("\n=== NUMERIC VARIABLE MEANS BY TARGET CLASS ===\n")
for (v in num_vars) {
  m0 <- round(mean(df[[v]][df$target == 0]), 4)
  m1 <- round(mean(df[[v]][df$target == 1]), 4)
  cat(sprintf("%-25s Good=%.4f  Bad=%.4f  Diff=%.4f\n", v, m0, m1, m1 - m0))
}

# =============================================================================
# 3. WoE BINNING AND INFORMATION VALUE
# =============================================================================

# Remove ID variables before feeding into the scorecard pipeline
df_model <- df %>%
  dplyr::select(-all_of(id_vars))

# Automatic fine classing via decision-tree-based binning
bins_all <- woebin(df_model, y = "target",
                   method = "tree",
                   min_perc_fine_bin = 0.05,
                   min_perc_coarse_bin = 0.05,
                   stop_limit = 0.1)

# Compute Information Value for all candidate variables
iv_all <- iv(df_model, y = "target")
iv_all <- iv_all %>% arrange(desc(info_value))

cat("\n=== INFORMATION VALUE ===\n")
iv_all$strength <- cut(iv_all$info_value,
                       breaks = c(-Inf, 0.02, 0.1, 0.3, 0.5, Inf),
                       labels = c("Useless", "Weak", "Medium", "Strong", "Too Strong"))
print(as.data.frame(iv_all), row.names = FALSE)


# =============================================================================
# 3B. BASELINE MODEL (NO EO VARIABLES)
# =============================================================================

cat("\n╔═══════════════════════════════════════════════════════════════╗\n")
cat("║          BASELINE MODEL - NO SATELLITE VARIABLES              ║\n")
cat("╚═══════════════════════════════════════════════════════════════╝\n\n")

# Select only traditional credit variables
selected_vars_noEO <- c("Age_Bracket", "Years_Farming", "Loan_KES", 
                        "Sub_County", "Crop_Type", "Loan_Type", "target")

df_sel_noEO <- df_model %>% dplyr::select(all_of(selected_vars_noEO))

# WoE binning for baseline
bins_sel_noEO <- woebin(df_sel_noEO, y = "target", method = "tree",
                        min_perc_fine_bin = 0.05, 
                        min_perc_coarse_bin = 0.05,
                        stop_limit = 0.1)

df_woe_noEO <- woebin_ply(df_sel_noEO, bins_sel_noEO)

# Logistic regression baseline
X_vars_noEO <- names(df_woe_noEO)[names(df_woe_noEO) != "target"]
formula_noEO <- as.formula(paste("target ~", paste(X_vars_noEO, collapse = " + ")))

set.seed(42)
logit_noEO <- glm(formula_noEO, data = df_woe_noEO, family = binomial)

cat("=== BASELINE MODEL SUMMARY ===\n")
print(summary(logit_noEO))

# 5-Fold CV for baseline
set.seed(42)
folds <- createFolds(df_woe_noEO$target, k = 5, list = TRUE, returnTrain = FALSE)
auc_folds_noEO <- numeric(5)

for (i in seq_along(folds)) {
  idx_test  <- folds[[i]]
  idx_train <- setdiff(seq_len(nrow(df_woe_noEO)), idx_test)
  
  train_fold <- df_woe_noEO[idx_train, ]
  test_fold  <- df_woe_noEO[idx_test, ]
  
  mod_cv <- glm(formula_noEO, data = train_fold, family = binomial)
  pred_cv <- predict(mod_cv, newdata = test_fold, type = "response")
  
  pred_obj <- prediction(pred_cv, test_fold$target)
  auc_folds_noEO[i] <- performance(pred_obj, "auc")@y.values[[1]]
}

cat("\n=== BASELINE 5-FOLD CV RESULTS ===\n")
cat(sprintf("Mean AUC:  %.4f\n", mean(auc_folds_noEO)))
cat(sprintf("Std AUC:   %.4f\n", sd(auc_folds_noEO)))
cat("Fold AUCs:", paste(round(auc_folds_noEO, 4), collapse = " | "), "\n")

# Predictions and FICO scores for baseline
df_woe_noEO$PD_noEO <- predict(logit_noEO, type = "response")
df_woe_noEO$log_odds_noEO <- log(df_woe_noEO$PD_noEO / (1 - df_woe_noEO$PD_noEO))

# FICO transformation baseline
pdo <- 20
base_score <- 600
base_odds <- 50

factor <- pdo / log(2)
offset <- base_score - factor * log(base_odds)

df_woe_noEO$FICO_raw_noEO <- offset - factor * df_woe_noEO$log_odds_noEO
df_woe_noEO$FICO_score_noEO <- pmax(300, pmin(850, round(df_woe_noEO$FICO_raw_noEO)))

# Store baseline results for later comparison
baseline_results <- list(
  model = logit_noEO,
  auc_cv = auc_folds_noEO,
  df_scored = df_woe_noEO
)

cat("\n✓ Baseline model completed and stored\n\n")








# =============================================================================
# 4. VARIABLE SELECTION
# =============================================================================
# Selection criteria applied:
#   - IV >= 0.02: minimum predictive utility threshold
#   - IV <= 0.50: exclusion of "too strong" variables exhibiting non-monotonic patterns
#   - Multicollinearity pruning:
#       evi_mean, ndvi_min, lai_peak are highly correlated → retain evi_mean (highest IV)
#       ndvi_std: non-monotonic U-shaped relationship with target → excluded
#       lai_min: near-perfect collinearity with ndvi_min (r = 0.97) → excluded
#   - ID variables excluded by construction

# Final variable set selected after IV analysis and collinearity assessment
selected_vars <- c("Age_Bracket",     # IV = 0.40  Strong
                   "Years_Farming",   # IV = 0.21  Medium
                   "evi_mean",        # IV = 0.21  Medium  (proxy for EO vegetation group)
                   "Loan_KES",        # IV = 0.16  Medium
                   "Sub_County",      # IV = 0.13  Medium
                   "ndvi_min",        # IV = 0.26  Medium
                   "Crop_Type",       # IV = 0.08  Weak
                   "Loan_Type",       # IV = 0.07  Weak
                   "target")

df_sel <- df_model %>%
  dplyr::select(all_of(selected_vars))

cat("\n=== SELECTED VARIABLES ===\n")
cat(paste(selected_vars[-length(selected_vars)], collapse = "\n"), "\n")

# Pairwise correlation check among selected numeric predictors
num_sel <- c("Years_Farming", "evi_mean", "Loan_KES", "ndvi_min")
cat("\n=== CORRELATION MATRIX (SELECTED NUMERIC VARIABLES) ===\n")
print(round(cor(df_sel[, num_sel]), 2))

# =============================================================================
# 5. WoE BINNING ON SELECTED VARIABLES
# =============================================================================

bins_sel <- woebin(df_sel, y = "target",
                   method = "tree",
                   min_perc_fine_bin = 0.05,
                   min_perc_coarse_bin = 0.05,
                   stop_limit = 0.1)

# Display WoE bin details for each selected variable
cat("\n=== WoE BINS BY VARIABLE ===\n")
cols <- c("bin", "count", "count_distr", "good", "bad", "badprob", "woe", "bin_iv")

for (v in names(bins_sel)) {
  cat("\n---", v, "---\n")
  x <- bins_sel[[v]]
  existing <- intersect(cols, names(x))
  print(x[, ..existing], row.names = FALSE)
}

# Apply WoE transformation to the full dataset
df_woe <- woebin_ply(df_sel, bins_sel)

cat("\n=== WoE-TRANSFORMED DATASET (first 5 rows) ===\n")
print(head(df_woe, 5))

# =============================================================================
# 6. LOGISTIC REGRESSION
# =============================================================================

# Build model formula dynamically from WoE-transformed feature names
X_vars <- names(df_woe)[names(df_woe) != "target"]
formula_logit <- as.formula(paste("target ~", paste(X_vars, collapse = " + ")))

# Fit logistic regression on the full dataset
# Note: with n = 95, cross-validation is the primary validation strategy;
# a train/test split would result in an excessively small test set.
set.seed(42)
logit_model <- glm(formula_logit,
                   data = df_woe,
                   family = binomial(link = "logit"))

cat("\n=== LOGISTIC REGRESSION SUMMARY ===\n")
print(summary(logit_model))

# Exponentiated coefficients (odds ratios) with 95% confidence intervals
cat("\n=== ODDS RATIOS ===\n")
or_table <- exp(cbind(
  OR = coef(logit_model),
  confint.default(logit_model)
))
print(round(or_table, 4))

# =============================================================================
# 7. MODEL VALIDATION: STRATIFIED 5-FOLD CROSS-VALIDATION
# =============================================================================

set.seed(42)
k <- 5
folds <- createFolds(df_woe$target, k = k, list = TRUE, returnTrain = FALSE)

auc_folds <- numeric(k)

for (i in seq_along(folds)) {
  idx_test  <- folds[[i]]
  idx_train <- setdiff(seq_len(nrow(df_woe)), idx_test)
  
  train_fold <- df_woe[idx_train, ]
  test_fold  <- df_woe[idx_test, ]
  
  # Drop any score/output columns that may have been appended in prior steps
  train_fold <- dplyr::select(train_fold, -any_of(c("PD","log_odds","FICO_raw","FICO_score","FICO_band","score_card")))
  test_fold  <- dplyr::select(test_fold,  -any_of(c("PD","log_odds","FICO_raw","FICO_score","FICO_band","score_card")))
  
  fit  <- glm(target ~ ., data = train_fold, family = binomial(link = "logit"))
  prob <- predict(fit, newdata = test_fold, type = "response")
  
  pred_cv    <- prediction(prob, test_fold$target)
  auc_folds[i] <- performance(pred_cv, "auc")@y.values[[1]]
}

cat("\n=== CROSS-VALIDATION RESULTS (5-Fold Stratified) ===\n")
cat(sprintf("AUC per fold: %s\n", paste(round(auc_folds, 4), collapse = " | ")))
cat(sprintf("Mean CV AUC:  %.4f\n", mean(auc_folds)))
cat(sprintf("Std CV AUC:   %.4f\n", sd(auc_folds)))

# =============================================================================
# 7B. MODEL COMPARISON: BASELINE vs FULL
# =============================================================================

cat("\n╔═══════════════════════════════════════════════════════════════╗\n")
cat("║              BASELINE vs FULL MODEL COMPARISON                ║\n")
cat("╚═══════════════════════════════════════════════════════════════╝\n\n")

cat("=== CROSS-VALIDATION AUC ===\n")
cat(sprintf("Baseline (no EO):   %.4f ± %.4f\n", 
            mean(baseline_results$auc_cv), sd(baseline_results$auc_cv)))
cat(sprintf("Full (with EO):     %.4f ± %.4f\n", 
            mean(auc_folds), sd(auc_folds)))
cat(sprintf("Δ AUC:              %.4f (%.1f%% improvement)\n", 
            mean(auc_folds) - mean(baseline_results$auc_cv),
            (mean(auc_folds) / mean(baseline_results$auc_cv) - 1) * 100))

# Paired t-test
t_test <- t.test(auc_folds, baseline_results$auc_cv, paired = TRUE)
cat(sprintf("Paired t-test p:    %.4f %s\n", 
            t_test$p.value, 
            ifelse(t_test$p.value < 0.05, "✓ Significant", "✗ Not significant")))


# =============================================================================
# 8. IN-SAMPLE MODEL PERFORMANCE
# =============================================================================

# Generate predicted default probabilities on the full dataset
df_woe$PD <- predict(logit_model, newdata = df_woe, type = "response")

# Compute AUC and Gini coefficient
pred_obj <- prediction(df_woe$PD, df_woe$target)
auc_val  <- performance(pred_obj, "auc")@y.values[[1]]
gini_val <- 2 * auc_val - 1

# Compute KS statistic (maximum separation between cumulative good and bad distributions)
ks_perf  <- performance(pred_obj, "tpr", "fpr")
ks_stat  <- max(abs(ks_perf@y.values[[1]] - ks_perf@x.values[[1]]))

cat("\n=== MODEL PERFORMANCE ===\n")
cat(sprintf("AUC:  %.4f\n", auc_val))
cat(sprintf("Gini: %.4f\n", gini_val))
cat(sprintf("KS:   %.4f (%.1f%%)\n", ks_stat, ks_stat * 100))


# Test for FULL model
hoslem_full <- hoslem.test(df_woe$target, df_woe$PD, g = 10)
cat(sprintf("\n=== CALIBRATION (Hosmer-Lemeshow) ===\n"))
cat(sprintf("Full model:\n"))
cat(sprintf("  χ² = %.4f, df = %d, p = %.4f %s\n",
            hoslem_full$statistic,
            hoslem_full$parameter,
            hoslem_full$p.value,
            ifelse(hoslem_full$p.value > 0.05, "✓ Well calibrated", "✗ Miscalibrated")))

# Test for BASELINE model
hoslem_base <- hoslem.test(baseline_results$df_scored$target, 
                           baseline_results$df_scored$PD_noEO, 
                           g = 10)
cat(sprintf("Baseline model:\n"))
cat(sprintf("  χ² = %.4f, df = %d, p = %.4f %s\n",
            hoslem_base$statistic,
            hoslem_base$parameter,
            hoslem_base$p.value,
            ifelse(hoslem_base$p.value > 0.05, "✓ Well calibrated", "✗ Miscalibrated")))





# Plot ROC curve
roc_perf <- performance(pred_obj, "tpr", "fpr")
plot(roc_perf,
     col = "steelblue", lwd = 2,
     main = sprintf("ROC Curve - AUC = %.3f | Gini = %.3f", auc_val, gini_val),
     xlab = "False Positive Rate",
     ylab = "True Positive Rate")
abline(a = 0, b = 1, lty = 2, col = "gray")

# =============================================================================
# 9. FICO SCORE CONVERSION - RANK-BASED NORMALIZATION
# =============================================================================
# The raw PDO-based score range produced by the model is approximately 461-573,
# which would map all observations into the POOR/FAIR bands under the standard
# FICO scale. To address this, a rank-based normalization is applied that:
#   1. Preserves the model's ordinal ranking (lower PD → higher score)
#   2. Maps empirical percentiles onto a N(700, 80) distribution centred on GOOD
#   3. Ensures full coverage of the 300-850 scale with meaningful differentiation

# Step 1: compute raw PDO-based log-odds score (retained for audit/reference)
PDO    <- 20
Score0 <- 600
Odds0  <- 50
Factor <- PDO / log(2)
Offset <- Score0 - Factor * log(Odds0)

df_woe$log_odds <- log((1 - df_woe$PD) / df_woe$PD)
df_woe$FICO_raw <- Offset + Factor * df_woe$log_odds

# Step 2: rank-based normalization onto N(700, 80)
n <- nrow(df_woe)
ranks <- rank(df_woe$FICO_raw, ties.method = "average") / (n + 1)
df_woe$FICO_score <- round(qnorm(ranks, mean = 700, sd = 80))
df_woe$FICO_score <- pmax(pmin(df_woe$FICO_score, 850), 300)

cat("\n=== FICO CONVERSION PARAMETERS ===\n")
cat(sprintf("Method:        Rank-based normalization -> N(700, 80)\n"))
cat(sprintf("PDO (raw):     %d | Score0: %d | Odds0: %d:1\n", PDO, Score0, Odds0))
cat(sprintf("Score range:   %d - %d\n", min(df_woe$FICO_score), max(df_woe$FICO_score)))
cat(sprintf("Mean:          %.1f\n", mean(df_woe$FICO_score)))
cat(sprintf("Median:        %.0f\n", median(df_woe$FICO_score)))

cat("\n=== FICO SCORE BY DEFAULT FLAG ===\n")
fico_summary <- df_woe %>%
  group_by(target) %>%
  summarise(N         = n(),
            Mean_FICO = round(mean(FICO_score), 1),
            SD_FICO   = round(sd(FICO_score), 1),
            Min_FICO  = min(FICO_score),
            Max_FICO  = max(FICO_score))
print(as.data.frame(fico_summary))

# =============================================================================
# 10. SCORECARD TABLE (POINTS PER BIN)
# =============================================================================
# The scorecard() function from the scorecard package automatically maps
# model coefficients and WoE values into additive point contributions per bin,
# following the standard PDO-based scorecard scaling methodology.

card <- scorecard(bins_sel, logit_model,
                  points0 = Score0,
                  odds0   = Odds0,
                  pdo     = PDO)

cat("\n=== SCORECARD - POINTS PER BIN ===\n")
for (v in names(card)) {
  cat("\n---", v, "---\n")
  print(card[[v]], row.names = FALSE)
}

# Compute scorecard scores as an independent cross-check against FICO scores
score_from_card <- scorecard_ply(df_sel, card)
df_woe$score_card <- score_from_card$score

cat("\n=== RANK CORRELATION: FICO vs SCORECARD SCORE ===\n")
cat(sprintf("Correlation: %.4f\n", cor(df_woe$FICO_score, df_woe$score_card)))

# =============================================================================
# 11. RISK BANDING - STANDARD FICO SCALE
# =============================================================================

df_woe$FICO_band <- cut(df_woe$FICO_score,
                        breaks = c(300, 580, 669, 739, 799, 850),
                        labels = c("POOR", "FAIR", "GOOD", "VERY GOOD", "EXCEPTIONAL"),
                        include.lowest = TRUE,
                        right = TRUE)

band_table <- df_woe %>%
  group_by(FICO_band) %>%
  summarise(N        = n(),
            Defaults = sum(target),
            Goods    = sum(target == 0),
            DR_pct   = round(mean(target) * 100, 1),
            Avg_PD   = round(mean(PD), 3),
            Avg_FICO = round(mean(FICO_score), 0)) %>%
  arrange(FICO_band)

cat("\n=== RISK BANDING (STANDARD FICO SCALE) ===\n")
print(as.data.frame(band_table))

# =============================================================================
# 12. VISUALISATIONS
# =============================================================================

# Plot 1: FICO score distribution by default status
df_plot <- df_woe
df_plot$Status <- ifelse(df_plot$target == 0, "Good (No Default)", "Bad (Default)")

p1 <- ggplot(df_plot, aes(x = FICO_score, fill = Status)) +
  geom_histogram(bins = 20, alpha = 0.7, position = "identity") +
  scale_fill_manual(values = c("Good (No Default)" = "#2196F3",
                               "Bad (Default)"      = "#F44336")) +
  labs(title = "FICO Score Distribution by Default Status",
       x = "FICO Score", y = "Count", fill = "") +
  theme_minimal() +
  theme(legend.position = "top")
print(p1)

# Plot 2: Default rate by FICO risk band
p2 <- ggplot(band_table, aes(x = FICO_band, y = DR_pct, fill = DR_pct)) +
  geom_col() +
  geom_text(aes(label = paste0(DR_pct, "%")), vjust = -0.5, size = 3.5) +
  scale_fill_gradient(low = "#4CAF50", high = "#F44336") +
  labs(title = "Default Rate by FICO Band",
       x = "FICO Band", y = "Default Rate (%)", fill = "DR%") +
  theme_minimal()
print(p2)

# Plot 3: ROC curve with key performance metrics
ks_df <- data.frame(
  pct_pop  = seq_along(pred_obj@predictions[[1]]) / length(pred_obj@predictions[[1]]),
  cum_bad  = ks_perf@y.values[[1]],
  cum_good = ks_perf@x.values[[1]]
)

p3 <- ggplot(ks_df) +
  geom_line(aes(x = cum_good, y = cum_bad), color = "steelblue", size = 1) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray") +
  labs(title = sprintf("ROC Curve | AUC=%.3f | Gini=%.3f | KS=%.1f%%",
                       auc_val, gini_val, ks_stat * 100),
       x = "False Positive Rate (1 - Specificity)",
       y = "True Positive Rate (Sensitivity)") +
  theme_minimal()
print(p3)

# =============================================================================
# 13. FINAL OUTPUT
# =============================================================================

# Reconstruct output table by joining original identifiers with model scores
output_final <- df %>%
  dplyr::select(Farmer_ID, Loan_ID, target) %>%
  mutate(PD_predicted = round(df_woe$PD, 4),
         Log_Odds     = round(df_woe$log_odds, 4),
         FICO_score   = df_woe$FICO_score,
         FICO_band    = df_woe$FICO_band,
         Risk_Label   = case_when(
           FICO_score > 800  ~ "EXCEPTIONAL",
           FICO_score > 739  ~ "VERY GOOD",
           FICO_score > 669  ~ "GOOD",
           FICO_score >= 580 ~ "FAIR",
           TRUE              ~ "POOR"
         )) %>%
  rename(Default_Flag = target)

cat("\n=== FINAL OUTPUT (first 10 rows) ===\n")
print(head(output_final, 10), row.names = FALSE)

# =============================================================================
# 13B. BASELINE MODEL OUTPUT (for comparison)
# =============================================================================

output_noEO <- df %>%
  dplyr::select(Farmer_ID, Loan_ID, target) %>%
  mutate(
    PD_predicted = round(baseline_results$df_scored$PD_noEO, 4),
    Log_Odds     = round(baseline_results$df_scored$log_odds_noEO, 4),
    FICO_score   = baseline_results$df_scored$FICO_score_noEO,
    FICO_band    = cut(
      baseline_results$df_scored$FICO_score_noEO,
      breaks = c(-Inf, 579, 669, 739, 800, Inf),
      labels = c("POOR", "FAIR", "GOOD", "VERY GOOD", "EXCEPTIONAL")
    ),
    Risk_Label   = case_when(
      baseline_results$df_scored$FICO_score_noEO > 800  ~ "EXCEPTIONAL",
      baseline_results$df_scored$FICO_score_noEO > 739  ~ "VERY GOOD",
      baseline_results$df_scored$FICO_score_noEO > 669  ~ "GOOD",
      baseline_results$df_scored$FICO_score_noEO >= 580 ~ "FAIR",
      TRUE                                              ~ "POOR"
    )
  ) %>%
  rename(Default_Flag = target)

cat("\n=== BASELINE OUTPUT (first 10 rows) ===\n")
print(head(output_noEO, 10), row.names = FALSE)


# =============================================================================
# ROC CURVE COMPARISON
# =============================================================================

# Full model ROC
pred_full <- prediction(df_woe$PD, df_woe$target)
perf_full <- performance(pred_full, "tpr", "fpr")
auc_full <- performance(pred_full, "auc")@y.values[[1]]

# Baseline ROC
pred_base <- prediction(baseline_results$df_scored$PD_noEO, 
                        baseline_results$df_scored$target)
perf_base <- performance(pred_base, "tpr", "fpr")
auc_base <- performance(pred_base, "auc")@y.values[[1]]

# Prepare data
roc_data <- bind_rows(
  data.frame(FPR = perf_full@x.values[[1]], 
             TPR = perf_full@y.values[[1]], 
             Model = sprintf("Full (AUC=%.3f)", auc_full)),
  data.frame(FPR = perf_base@x.values[[1]], 
             TPR = perf_base@y.values[[1]], 
             Model = sprintf("Baseline (AUC=%.3f)", auc_base))
)

ggplot(roc_data, aes(x = FPR, y = TPR, color = Model)) +
  geom_line(linewidth = 1) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray50") +
  scale_color_manual(values = c("#2196F3", "#FFA726")) +
  labs(title = "ROC Curve Comparison",
       subtitle = sprintf("ΔAUC = %.3f | Gini improvement = %.3f", 
                          auc_full - auc_base, 
                          2*(auc_full - auc_base)),
       x = "False Positive Rate (1 - Specificity)",
       y = "True Positive Rate (Sensitivity)") +
  theme_minimal() +
  theme(legend.position = c(0.7, 0.2),
        legend.background = element_rect(fill = "white", color = "gray80"))









# FICO Score per farmer - ordinato per score
df_plot_farmers <- output_final %>%       # sostituire con output_reduced per il modello ridotto
  arrange(FICO_score) %>%
  mutate(
    Farmer_ID     = factor(Farmer_ID, levels = Farmer_ID),
    Default_Label = ifelse(Default_Flag == 1, "Default", "No Default"),
    FICO_band     = factor(FICO_band,
                           levels = c("POOR","FAIR","GOOD","VERY GOOD","EXCEPTIONAL"))
  )

p_farmers <- ggplot(df_plot_farmers, aes(x = Farmer_ID, y = FICO_score, fill = FICO_band)) +
  geom_col(width = 0.8, alpha = 0.9) +
  geom_point(aes(shape = Default_Label, y = FICO_score + 10),
             size = 2, color = "gray20") +
  scale_fill_manual(values = c(
    "POOR"        = "#EF5350",
    "FAIR"        = "#FFA726",
    "GOOD"        = "#66BB6A",
    "VERY GOOD"   = "#42A5F5",
    "EXCEPTIONAL" = "#1565C0"
  )) +
  scale_shape_manual(values = c("Default" = 4, "No Default" = 1)) +
  scale_y_continuous(limits = c(0, 900), breaks = seq(300, 850, 100)) +
  labs(
    title    = "FICO Score Classification — Full Model (with EO)",  # cambiare titolo per ridotto
    subtitle = "Farmers sorted by score | ✕ = Default  ○ = No Default",
    x = "Farmer ID", y = "FICO Score",
    fill = "FICO Band", shape = "Loan Status"
  ) +
  theme_minimal() +
  theme(
    axis.text.x        = element_text(angle = 90, vjust = 0.5, hjust = 1, size = 6),
    legend.position    = "top",
    panel.grid.major.x = element_blank()
  )

print(p_farmers)







# Combine datasets for comparison
band_comparison <- bind_rows(
  output_final %>% mutate(Model = "Full (with EO)"),
  output_noEO %>% mutate(Model = "Baseline (no EO)")
)

ggplot(band_comparison, aes(x = FICO_band, fill = FICO_band)) +
  geom_bar(width = 0.6) +
  geom_text(stat = "count", aes(label = after_stat(count)),
            vjust = -0.4, size = 3) +
  facet_wrap(~Model) +
  scale_fill_manual(values = c(
    "POOR"        = "#EF5350",
    "FAIR"        = "#FFA726",
    "GOOD"        = "#66BB6A",
    "VERY GOOD"   = "#42A5F5",
    "EXCEPTIONAL" = "#1565C0"
  )) +
  labs(title = "FICO Band Distribution Comparison",
       subtitle = "Distribution shift from EO variable integration",
       x = "FICO Band", y = "Number of Farmers") +
  theme_minimal() +
  theme(legend.position = "none")




# output_final → output_reduced nell'altro script
# titolo: aggiorna modello
output_final %>%
  mutate(Status = ifelse(Default_Flag == 1, "Default", "No Default")) %>%
  ggplot(aes(x = PD_predicted, fill = Status)) +
  geom_density(alpha = 0.6) +
  scale_fill_manual(values = c("No Default" = "#2196F3", "Default" = "#EF5350")) +
  labs(title    = "Predicted PD Distribution — Full Model (with EO)",
       subtitle = "Better separation = less overlap between curves",
       x = "Predicted Probability of Default (PD)", y = "Density", fill = "") +
  theme_minimal() +
  theme(legend.position = "top")


pd_comparison <- bind_rows(
  output_final %>% 
    mutate(Status = ifelse(Default_Flag == 1, "Default", "No Default"),
           Model = "Full (with EO)"),
  output_noEO %>% 
    mutate(Status = ifelse(Default_Flag == 1, "Default", "No Default"),
           Model = "Baseline (no EO)")
)

ggplot(pd_comparison, aes(x = PD_predicted, fill = Status, linetype = Model)) +
  geom_density(alpha = 0.4, linewidth = 0.8) +
  scale_fill_manual(values = c("No Default" = "#2196F3", "Default" = "#EF5350")) +
  scale_linetype_manual(values = c("Full (with EO)" = "solid", 
                                   "Baseline (no EO)" = "dashed")) +
  labs(title = "Predicted PD Distribution - Model Comparison",
       subtitle = "Dashed = Baseline | Solid = Full | Better separation indicates improved discrimination",
       x = "Predicted Probability of Default (PD)", 
       y = "Density", 
       fill = "Status",
       linetype = "Model") +
  theme_minimal() +
  theme(legend.position = "top")

# output_final → output_reduced nell'altro script
# titolo: aggiorna modello
output_final %>%
  mutate(Status = ifelse(Default_Flag == 1, "Default", "No Default")) %>%
  ggplot(aes(x = PD_predicted, fill = Status)) +
  geom_density(alpha = 0.6) +
  scale_fill_manual(values = c("No Default" = "#2196F3", "Default" = "#EF5350")) +
  labs(title    = "Predicted PD Distribution — Full Model (with EO)",
       subtitle = "Better separation = less overlap between curves",
       x = "Predicted Probability of Default (PD)", y = "Density", fill = "") +
  theme_minimal() +
  theme(legend.position = "top")




# output_final → output_reduced nell'altro script
# titolo: aggiorna modello
output_final %>%
  group_by(FICO_band) %>%
  summarise(DR = round(mean(Default_Flag) * 100, 1), N = n()) %>%
  ggplot(aes(x = FICO_band, y = DR, fill = FICO_band)) +
  geom_col(width = 0.6) +
  geom_text(aes(label = paste0(DR, "%\n(n=", N, ")")), vjust = -0.3, size = 3.5) +
  scale_fill_manual(values = c(
    "POOR"        = "#EF5350",
    "FAIR"        = "#FFA726",
    "GOOD"        = "#66BB6A",
    "VERY GOOD"   = "#42A5F5",
    "EXCEPTIONAL" = "#1565C0")) +
  scale_y_continuous(limits = c(0, 100)) +
  labs(title    = "Observed Default Rate by FICO Band — Full Model (with EO)",
       subtitle = "Monotonic decrease = good model calibration",
       x = "FICO Band", y = "Default Rate (%)") +
  theme_minimal() +
  theme(legend.position = "none")



auc_comparison <- data.frame(
  Model = c("Full (with EO)", "Baseline (no EO)"),
  AUC = c(mean(auc_folds), mean(auc_folds_noEO)),
  SD = c(sd(auc_folds), sd(auc_folds_noEO))
)

ggplot(auc_comparison, aes(x = Model, y = AUC, fill = Model)) +
  geom_col(width = 0.5) +
  geom_errorbar(aes(ymin = AUC - SD, ymax = AUC + SD), width = 0.2) +
  geom_text(aes(label = sprintf("%.3f ± %.3f", AUC, SD)), 
            vjust = -0.5, size = 4) +
  scale_fill_manual(values = c("#4CAF50", "#FFC107")) +
  ylim(0, 1) +
  labs(title = "Model Performance: Impact of EO Variables on AUC",
       y = "AUC (5-Fold CV)", x = "") +
  theme_minimal() +
  theme(legend.position = "none")


df_calib <- df_woe %>%
  mutate(PD_bin = cut(PD, breaks = 10)) %>%
  group_by(PD_bin) %>%
  summarise(pred = mean(PD), obs = mean(target), n = n())

ggplot(df_calib, aes(x = pred, y = obs)) +
  geom_point(aes(size = n), color = "#2196F3", alpha = 0.6) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  labs(title = "Calibration Plot: Predicted vs Observed Default Rate",
       x = "Predicted PD", y = "Observed DR", size = "N") +
  theme_minimal()


iv_top <- iv_all %>% 
  filter(info_value >= 0.02) %>%
  arrange(desc(info_value)) %>%
  mutate(Type = ifelse(
    grepl("evi_|ndvi_|lai_|rainfall_", variable), 
    "EO Variable", 
    "Traditional"
  ))

ggplot(iv_top, aes(x = reorder(variable, info_value), y = info_value, fill = Type)) +
  geom_col(width = 0.7) +
  scale_fill_manual(values = c("EO Variable" = "#66BB6A", "Traditional" = "#90A4AE")) +
  coord_flip() +
  labs(title = "Information Value by Variable Type",
       x = "", y = "Information Value (IV)") +
  theme_minimal()



# Dopo aver calcolato FICO per entrambi modelli:
shift_data <- data.frame(
  Farmer_ID = df$Farmer_ID,
  FICO_full = output_final$FICO_score,
  FICO_noEO = output_noEO$FICO_score
) %>%
  mutate(Shift = FICO_full - FICO_noEO,
         Default = df$target)

ggplot(shift_data, aes(x = Shift, fill = factor(Default))) +
  geom_histogram(bins = 20, alpha = 0.7, position = "identity") +
  scale_fill_manual(values = c("0" = "#2196F3", "1" = "#EF5350"),
                    labels = c("No Default", "Default")) +
  labs(title = "FICO Score Change from Adding EO Variables",
       subtitle = "Positive shift = improved reputation",
       x = "FICO Shift (Full - Baseline)", y = "Count", fill = "") +
  theme_minimal()




library(ggplot2)
coef_data <- data.frame(
  Variable = names(coef(logit_model))[-1],
  Coefficient = coef(logit_model)[-1]
) %>%
  mutate(Type = ifelse(grepl("evi|ndvi|lai|rainfall", Variable), "EO", "Traditional"),
         Contribution = abs(Coefficient))

ggplot(coef_data, aes(x = reorder(Variable, Contribution), 
                      y = Coefficient, fill = Type)) +
  geom_col(width = 0.6) +
  coord_flip() +
  scale_fill_manual(values = c("EO" = "#4CAF50", "Traditional" = "#9E9E9E")) +
  labs(title = "Logistic Regression Coefficients (WoE-transformed)",
       x = "", y = "Coefficient Value") +
  theme_minimal()









