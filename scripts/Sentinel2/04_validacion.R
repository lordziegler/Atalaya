# 04 - Validation metrics from spatial cross-validation. Same models, metrics and outputs as 04_validacion.py
# (see its docstring): rf (nested, from 03), rf_confident, rf_spatial, rf_random (row-wise CV, optimistic when
# neighbours leak), logreg baseline (nnet multinomial, decay = 0.5 ~ sklearn C = 1), block-bootstrap 95 % intervals,
# per-fold OA, calibration and learning curve. Agreement with reference labels, not map accuracy (Olofsson et al. 2014).
# outputs: data/Sentinel2/results/R/<target>/{metrics.csv, confusion.csv, calibration.csv, learning_curve.csv}

source(here::here("scripts/Sentinel2/common.R"))
suppressPackageStartupMessages(library(tidymodels))

tr <- read_training()
classes <- tr$classes
d <- mutate(tr$d, label = factor(label, levels = classes))
P <- paste0("prob_", classes)
best <- read_csv(file.path(out_dir(), "tuning.csv"), show_col_types = FALSE) |> filter(search == "final") |> slice(1)
rf <- workflow() |>
  add_variables(outcomes = label, predictors = all_of(pred)) |>
  add_model(rand_forest(mtry = best$mtry, min_n = best$min_n, trees = cfg$rf$trees) |>
              set_engine("ranger", seed = cfg$seed, num.threads = parallel::detectCores()) |>
              set_mode("classification"))
logreg <- workflow() |>
  add_recipe(recipe(d[c("label", pred)], label ~ .) |> step_normalize(all_predictors())) |>
  add_model(multinom_reg(penalty = 0.5) |> set_engine("nnet", maxit = 5000))
spatial <- group_vfold_cv(d, group = fold, v = n_distinct(d$fold))

cv <- function(wf, folds) {
  p <- fit_resamples(wf, folds, control = control_resamples(save_pred = TRUE)) |>
    collect_predictions() |>
    arrange(.row)
  prob <- setNames(as.data.frame(p[paste0(".pred_", classes)]), P)
  bind_cols(select(d, id, block, fold, label), prob) |>
    mutate(pred = classes[max.col(as.matrix(prob), ties.method = "first")])
}

o <- read_csv(file.path(out_dir(), "oof.csv"), show_col_types = FALSE, col_types = cols(id = "c")) |>
  inner_join(select(d, id, confidence), by = "id", relationship = "one-to-one")
stopifnot(nrow(o) == nrow(d))
runs <- list(rf = o, rf_confident = filter(o, confidence == 1), rf_spatial = cv(rf, spatial),
             rf_random = cv(rf, vfold_cv(d, v = cfg$cv$folds)), logreg = cv(logreg, spatial))
m <- bind_rows(lapply(names(runs), \(name) {
  r <- runs[[name]]
  prob <- as.matrix(r[P])
  est <- metrics(as.character(r$label), r$pred, prob, classes)
  ci <- block_bootstrap(mutate(r, label = as.character(label)), prob, classes, cfg$bootstrap)
  out <- tibble(model = name, metric = names(est), estimate = unname(est), lo = ci$lo[names(est)], hi = ci$hi[names(est)])
  if (name == "rf") out <- bind_rows(out, r |> group_by(fold) |>
    summarise(estimate = mean(pred == label)) |> transmute(model = name, metric = paste0("OA_fold_", fold), estimate))
  out
}))
write_csv(m, file.path(out_dir(), "metrics.csv"))

cm <- table(pred = factor(o$pred, classes), ref = factor(o$label, classes))
write_csv(as.data.frame(cm, responseName = "n"), file.path(out_dir(), "confusion.csv"))

bins <- c(0, .4, .5, .6, .7, .8, .9, 1)
pmax <- apply(as.matrix(o[P]), 1, max)
tibble(bin = as.character(cut(pmax, bins, labels = sprintf("%.1f-%.1f", head(bins, -1), bins[-1]), include.lowest = TRUE)),
       p = pmax, hit = o$pred == o$label) |>
  group_by(bin) |>
  summarise(n = n(), mean_prob = mean(p), accuracy = mean(hit)) |>
  write_csv(file.path(out_dir(), "calibration.csv"))

lc <- list()
for (k in sort(unique(d$fold))) for (f in c(.2, .4, .6, .8, 1)) {
  trn <- slice_sample(filter(d, fold != k), prop = f)
  fit1 <- fit(rf, trn)
  acc <- \(x) mean(predict(fit1, x)$.pred_class == x$label)
  lc[[length(lc) + 1]] <- tibble(fraction = f, n_train = nrow(trn), fold = k,
                                 train_acc = acc(trn), test_acc = acc(filter(d, fold == k)))
}
write_csv(bind_rows(lc), file.path(out_dir(), "learning_curve.csv"))

m |>
  filter(metric %in% c("OA", "kappa", "balanced_accuracy", "macro_F1")) |>
  mutate(v = sprintf("%.3f (%.3f-%.3f)", estimate, lo, hi)) |>
  select(model, metric, v) |>
  pivot_wider(names_from = metric, values_from = v) |>
  print(width = 200)
print(cm)
