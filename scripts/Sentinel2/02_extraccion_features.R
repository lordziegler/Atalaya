# 02 - Training table: one row per labelled 10 m pixel with its predictors, spatial block and CV fold.
# Same rules as 02_extraccion_features.py (see its docstring); 06_reporte.py checks both tables are identical.
# Validation plots (V###) are never read: they are the independent sample for map accuracy (Olofsson et al. 2014).
# output: data/Sentinel2/results/R/<target>/training.csv

source(here::here("scripts/Sentinel2/common.R"))
suppressPackageStartupMessages(library(terra))

spec <- cfg$targets[[target]]
feat <- rast(here(cfg$features))

# predictor redundancy check (stage 6): no pair of near-duplicates for a tree
rho <- abs(cor(na.omit(as.matrix(feat[[pred]])), method = "spearman"))
diag(rho) <- 0
stopifnot("near-duplicate predictors" = max(rho) < cfg$max_abs_spearman)

# field plots -> pixel row/col on the feature grid (0-based, as in Python)
v <- project(vect(here(cfg$field_plots), layer = "plots"), crs(feat))
field <- cbind(as.data.frame(v), crds(v)) |>
  filter(purpose %in% c("training", "inventory")) |>
  mutate(col = floor((x - xmin(feat)) / res(feat)[1]), row = floor((ymax(feat) - y) / res(feat)[2]))

if (target == "stratum") {
  pts <- read_csv(here(cfg$points), show_col_types = FALSE)
  lab <- read_csv(here(cfg$labels), col_types = cols(id = "i", confidence = "d", .default = "c"))
  photo <- inner_join(pts, lab, by = "id")
  stopifnot("points.csv and labels.csv ids differ" = nrow(photo) == nrow(pts) && nrow(pts) == nrow(lab))
  photo <- photo |>
    filter(!is.na(stratum), stratum != "NC") |>
    transmute(id = sprintf("photo_%03d", id), source = "photo", label = stratum, confidence, row, col)
  f <- field |>
    filter(!is.na(obs_stratum), obs_stratum != "") |>
    transmute(id = plot_id, source = "field", label = obs_stratum, confidence = obs_conf, row, col)
  d <- bind_rows(f, anti_join(photo, f, by = c("row", "col")))  # a field label replaces a photo label
  stopifnot("unknown stratum labels" = all(d$label %in% spec$classes))
} else {
  grp <- unlist(spec$groups)
  f <- field |>
    filter(!is.na(dom_sp1), dom_sp1 != "", dom_sp1_cov >= spec$min_cover, obs_stratum %in% unlist(spec$within))
  d <- tibble(id = f$plot_id, source = "field", label = ifelse(f$dom_sp1 %in% names(grp), grp[f$dom_sp1], f$dom_sp1),
              confidence = f$obs_conf, row = f$row, col = f$col)
  n <- table(d$label)
  cat("species labels per class:", if (length(n)) paste(names(n), n, collapse = ", ") else "none", "\n")
  d <- filter(d, label %in% names(n)[n >= spec$min_per_class])
  if (n_distinct(d$label) < 2) {
    message("species: fewer than 2 classes with >= ", spec$min_per_class,
            " field labels (dom_sp1 in training/inventory plots). Measure the plots first.")
    quit(status = 1)
  }
}

inside <- d$row >= 0 & d$row < nrow(feat) & d$col >= 0 & d$col < ncol(feat)
d <- d[inside, ]
stopifnot("two labels on one pixel" = !anyDuplicated(d[c("row", "col")]))
px <- round(cfg$cv$block_m / res(feat)[1])
d <- d |>
  mutate(x = xmin(feat) + (col + 0.5) * res(feat)[1], y = ymax(feat) - (row + 0.5) * res(feat)[2],
         block = (row %/% px) * 1000 + col %/% px,
         fold = (row %/% px + 2 * (col %/% px)) %% cfg$cv$folds + 1)
d <- bind_cols(d, feat[[pred]][cellFromRowCol(feat, d$row + 1, d$col + 1)])
na <- !complete.cases(d[pred])
d <- arrange(d[!na, ], id)
write_csv(d, file.path(out_dir(), "training.csv"))
cat(sprintf("%s: %d pixels (%d outside grid, %d with NaN predictors dropped) | max |Spearman| between predictors %.4f\n",
            target, nrow(d), sum(!inside), sum(na), max(rho)))
print(table(fold = d$fold, label = d$label))
