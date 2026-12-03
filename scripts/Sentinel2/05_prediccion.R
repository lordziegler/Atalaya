# 05 - Map on the native 10 m grid (EPSG:32617). Same bands, DI/AOA rule and areas.csv as 05_prediccion.py
# (see its docstring). R also writes the deliverables in EPSG:9377 used by scripts/Campo/design_field_plots.py:
#   estratos_9377.tif  band 1 stratum (1 BA, 2 AR, 3 PA, 4 PC), band 2 probability of the predicted class
#   tipos_9377.tif     spectral type within stratum, code = 10 * stratum + type, reserve only. Types are k-means
#                      clusters of reflectance + NDVI/NDMI/NDRE inside each stratum (k = 2..6 by silhouette).
#                      They are spectral partitions, NOT species; the inventory plots exist to name them.
# outputs: data/Sentinel2/results/R/<target>/{map.tif, areas.csv[, estratos_9377.tif, tipos_9377.tif, tipos_resumen.csv]}

source(here::here("scripts/Sentinel2/common.R"))
suppressPackageStartupMessages({
  library(terra)
  library(ranger)
  library(workflows)
  library(cluster)
})

tr <- read_training()
d <- tr$d
classes <- tr$classes
rf <- extract_fit_engine(readRDS(file.path(out_dir(), "model.rds")))
feat <- rast(here(cfg$features))
x <- feat[[pred]]
if (target == "species") {
  codes <- match(unlist(cfg$targets$species$within), unlist(cfg$targets$stratum$classes))
  x <- mask(x, rast(here(cfg$results, "R", "stratum", "map.tif"))[["class"]] %in% codes, maskvalues = FALSE)
}

prob <- predict(x, rf, fun = \(model, data, ...) predict(model, data)$predictions[, classes, drop = FALSE], na.rm = TRUE)
names(prob) <- paste0("prob_", classes)
cls <- which.max(prob)
pmax <- max(prob)

imp <- read_csv(file.path(out_dir(), "importance.csv"), show_col_types = FALSE)
w <- pmax(setNames(imp$importance, imp$variable)[pred], 0)
mu <- colMeans(d[pred])
sdv <- apply(d[pred], 2, sd)
std <- \(m) sweep(sweep(m, 2, mu), 2, sdv, "/") %*% diag(w)
Tm <- std(as.matrix(d[pred]))
dbar <- mean(dist(Tm))
D <- as.matrix(dist(Tm))
D[outer(d$fold, d$fold, "==")] <- Inf
di_train <- apply(D, 1, min) / dbar
q <- quantile(di_train, c(.25, .75))
thr <- max(di_train[di_train <= q[2] + 1.5 * (q[2] - q[1])])
v <- values(x)
okc <- which(complete.cases(v))
nn <- unlist(lapply(split(okc, ceiling(seq_along(okc) / 20000)), \(i) {  # brute-force nearest training pixel
  P <- std(v[i, , drop = FALSE])
  sqrt(pmax(apply(outer(rowSums(P^2), rowSums(Tm^2), "+") - 2 * tcrossprod(P, Tm), 1, min), 0))
}))
di <- rast(cls, vals = NA)
di[okc] <- nn / dbar
aoa <- di <= thr
out <- c(cls, pmax, prob, di, aoa)
names(out) <- c("class", "prob_max", names(prob), "DI", "AOA")
writeRaster(out, file.path(out_dir(), "map.tif"), overwrite = TRUE, datatype = "FLT4S", gdal = "COMPRESS=DEFLATE")

inside <- feat[["in_poly"]] == 1
a <- as.data.frame(c(cls, aoa, inside), na.rm = TRUE) |> setNames(c("class", "aoa", "in_poly")) |> filter(in_poly == 1)
areas <- tibble(class = classes,
                n_px = sapply(seq_along(classes), \(j) sum(a$class == j)),
                n_outside_aoa = sapply(seq_along(classes), \(j) sum(a$class == j & !a$aoa))) |>
  mutate(pct = 100 * n_px / sum(n_px), area_ha = pct / 100 * cfg$reserve_area_ha)
write_csv(areas, file.path(out_dir(), "areas.csv"))
cat(sprintf("AOA threshold %.3f: %.1f %% of predicted pixels inside the AOA\n", thr, 100 * mean(values(aoa), na.rm = TRUE)))
print(areas)

if (target == "stratum") {
  strata <- cls
  levels(strata) <- data.frame(id = seq_along(classes), estrato = classes)
  type_vars <- c("blue", "green", "red", "re1", "re2", "re3", "nir", "nir08", "swir1", "swir2", "NDVI", "NDMI", "NDRE")
  vals <- as.data.frame(c(feat[[type_vars]], feat[["elevation"]], feat[["slope"]], strata, inside), cells = TRUE) |>
    filter(in_poly == 1, estrato %in% c("BA", "AR", "PA"))
  vals$tipo <- NA_integer_
  summ <- list()
  for (s in c("BA", "AR", "PA")) {
    idx <- which(vals$estrato == s)
    z <- scale(vals[idx, type_vars])
    if (length(idx) < 100) {
      vals$tipo[idx] <- 1L
      summ[[s]] <- tibble(estrato = s, k = 1, silhouette = NA_real_)
      next
    }
    sub <- sample(seq_along(idx), min(2000, length(idx)))
    dz <- dist(z[sub, ])
    sil <- sapply(2:6, \(k) {
      km <- kmeans(z, centers = k, nstart = 25, iter.max = 500, algorithm = "MacQueen")
      mean(silhouette(km$cluster[sub], dz)[, "sil_width"])
    })
    k <- (2:6)[which.max(sil)]
    km <- kmeans(z, centers = k, nstart = 25, iter.max = 500, algorithm = "MacQueen")
    vals$tipo[idx] <- match(km$cluster, order(-tapply(vals$NDVI[idx], km$cluster, mean)))  # type 1 = greenest
    summ[[s]] <- tibble(estrato = s, k = k, silhouette = max(sil))
  }
  vals |>
    group_by(estrato, tipo) |>
    summarise(n_px = n(), NDVI = mean(NDVI), NDMI = mean(NDMI), elevation = mean(elevation), slope = mean(slope),
              .groups = "drop") |>
    mutate(area_ha = n_px / sum(a$in_poly) * cfg$reserve_area_ha) |>
    left_join(bind_rows(summ), by = "estrato") |>
    write_csv(file.path(out_dir(), "tipos_resumen.csv"))
  tipos <- rast(cls, vals = NA)
  names(tipos) <- "tipo"
  tipos[vals$cell] <- 10L * match(vals$estrato, classes) + vals$tipo
  writeRaster(project(c(strata, pmax), "EPSG:9377", method = "near", res = 10),
              file.path(out_dir(), "estratos_9377.tif"), overwrite = TRUE, datatype = "FLT4S")
  writeRaster(project(tipos, "EPSG:9377", method = "near", res = 10),
              file.path(out_dir(), "tipos_9377.tif"), overwrite = TRUE, datatype = "INT2S")
}
