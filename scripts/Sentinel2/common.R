# Shared helpers for scripts/Sentinel2/0[2-6]_*.R. Same definitions as common.py.
# usage of every script: Rscript scripts/Sentinel2/0X_*.R [stratum|species]   (default stratum)

suppressPackageStartupMessages({
  library(here)
  library(yaml)
  library(dplyr)
  library(readr)
})

cfg <- read_yaml(here("scripts/Sentinel2/config.yaml"))
target <- commandArgs(trailingOnly = TRUE)[1]
if (is.na(target)) target <- "stratum"
pred <- unlist(cfg$predictors)
set.seed(cfg$seed)

out_dir <- function(lang = "R") {
  d <- here(cfg$results, lang, target)
  dir.create(d, recursive = TRUE, showWarnings = FALSE)
  d
}

# Config order for stratum (map codes 1..K); code-point order for species, like Python sorted().
classes_of <- function(labels) {
  cl <- unlist(cfg$targets[[target]]$classes)
  if (is.null(cl)) sort(unique(labels), method = "radix") else cl
}

read_training <- function(lang = "R") {
  d <- read_csv(file.path(out_dir(lang), "training.csv"), show_col_types = FALSE,
                col_types = cols(id = "c", label = "c", source = "c", .default = "d"))
  list(d = d, classes = classes_of(d$label))
}

# One-vs-rest ROC AUC as the Mann-Whitney statistic (average ranks for ties). Scores rounded to 1e-10 first,
# so 1-ulp differences from summation order or CSV parsing do not break ties differently in each language.
auc <- function(pos, score) {
  n1 <- sum(pos)
  n0 <- sum(!pos)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  (sum(rank(round(score, 10))[pos]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

# Overall and per-class metrics. Confusion matrix rows = predicted, columns = reference.
metrics <- function(ref, pred, prob, classes) {
  cm <- table(factor(pred, classes), factor(ref, classes))
  n <- sum(cm); tp <- diag(cm); rs <- rowSums(cm); cs <- colSums(cm)
  ua <- tp / rs; pa <- tp / cs                    # user's acc. = precision; producer's acc. = recall = sensitivity
  spec <- (n - rs - cs + tp) / (n - cs)
  f1 <- 2 * tp / (rs + cs)
  oa <- sum(tp) / n
  pe <- sum(rs * cs) / n^2
  per <- unlist(lapply(seq_along(classes), \(j) setNames(
    c(ua[j], pa[j], spec[j], f1[j], auc(ref == classes[j], prob[, j])),
    paste0(c("UA_", "PA_", "spec_", "F1_", "AUC_"), classes[j]))))
  c(OA = oa, kappa = (oa - pe) / (1 - pe), balanced_accuracy = mean(pa, na.rm = TRUE),
    macro_F1 = mean(f1, na.rm = TRUE), per)
}

# 95 % percentile intervals from resampling whole spatial blocks (pixels of a block are not independent).
block_bootstrap <- function(o, prob, classes, B) {
  groups <- split(seq_len(nrow(o)), o$block)
  reps <- t(replicate(B, {
    i <- unlist(groups[sample.int(length(groups), replace = TRUE)], use.names = FALSE)
    metrics(o$label[i], o$pred[i], prob[i, , drop = FALSE], classes)
  }))
  list(lo = apply(reps, 2, quantile, 0.025, na.rm = TRUE), hi = apply(reps, 2, quantile, 0.975, na.rm = TRUE))
}
