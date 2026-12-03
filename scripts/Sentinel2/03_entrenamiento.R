# 03 - Tuning and training with nested spatial CV (tidymodels + ranger). Same design as 03_entrenamiento.py:
# outer = spatial block folds of 02; inner = leave-one-fold-out over the other folds, full config grid;
# best = highest inner accuracy, ties -> larger min_n, then smaller mtry. parsnip fits ranger with
# probability = TRUE (leaf class frequencies averaged over trees, like sklearn predict_proba); class = argmax.
# Importance = drop in held-out accuracy when one predictor is permuted, mean over outer folds (not ranger's OOB
# permutation importance, so both languages measure the same thing).
# outputs: data/Sentinel2/results/R/<target>/{oof.csv, tuning.csv, importance.csv, model.rds}

source(here::here("scripts/Sentinel2/common.R"))
suppressPackageStartupMessages(library(tidymodels))

tr <- read_training()
classes <- tr$classes
d <- mutate(tr$d, label = factor(label, levels = classes))
spec <- rand_forest(mtry = tune(), min_n = tune(), trees = cfg$rf$trees) |>
  set_engine("ranger", seed = cfg$seed, num.threads = parallel::detectCores()) |>
  set_mode("classification")
wf <- workflow() |> add_variables(outcomes = label, predictors = all_of(pred)) |> add_model(spec)
grid <- expand_grid(mtry = unlist(cfg$rf$mtry), min_n = unlist(cfg$rf$min_n))

tune_on <- function(dd) {
  res <- tune_grid(wf, resamples = group_vfold_cv(dd, group = fold, v = n_distinct(dd$fold)), grid = grid,
                   metrics = metric_set(accuracy)) |>
    collect_metrics() |>
    transmute(mtry, min_n, accuracy = mean, sd = std_err * sqrt(n)) |>
    arrange(desc(accuracy), desc(min_n), mtry)
  list(res = res, fit = fit(finalize_workflow(wf, res[1, ]), dd))
}
prob_of <- function(fit, x) as.matrix(predict(fit, x, type = "prob")[paste0(".pred_", classes)])
acc_of <- function(fit, x) mean(classes[max.col(prob_of(fit, x), ties.method = "first")] == x$label)

oof <- matrix(0, nrow(d), length(classes), dimnames = list(NULL, paste0("prob_", classes)))
rows <- list()
imp <- list()
for (k in sort(unique(d$fold))) {
  te <- d$fold == k
  t <- tune_on(d[!te, ])
  oof[te, ] <- prob_of(t$fit, d[te, ])
  rows[[k]] <- mutate(t$res[1, ], search = paste0("outer_", k))
  base <- acc_of(t$fit, d[te, ])
  imp[[k]] <- sapply(pred, \(v) base - mean(replicate(cfg$rf$perm_repeats, {
    x <- d[te, ]
    x[[v]] <- sample(x[[v]])
    acc_of(t$fit, x)
  })))
  cat(sprintf("outer fold %d: n_test %d, best mtry %d / min_n %d, inner acc %.3f, test acc %.3f\n",
              k, sum(te), t$res$mtry[1], t$res$min_n[1], t$res$accuracy[1], base))
}

t <- tune_on(d)
saveRDS(t$fit, file.path(out_dir(), "model.rds"))
write_csv(bind_rows(rows, mutate(t$res, search = "final")), file.path(out_dir(), "tuning.csv"))
o <- d |>
  select(id, block, fold, label) |>
  mutate(pred = classes[max.col(oof, ties.method = "first")]) |>
  bind_cols(as_tibble(oof))
write_csv(o, file.path(out_dir(), "oof.csv"))
imp <- do.call(rbind, imp)
tibble(variable = pred, importance = colMeans(imp), sd = apply(imp, 2, sd)) |>
  arrange(desc(importance)) |>
  write_csv(file.path(out_dir(), "importance.csv"))
cat(sprintf("final: mtry %d / min_n %d | inner acc %.3f (default mtry 4 / min_n 2: %.3f) | nested OOF acc %.3f\n",
            t$res$mtry[1], t$res$min_n[1], t$res$accuracy[1],
            filter(t$res, mtry == 4, min_n == 2)$accuracy, mean(o$pred == o$label)))
