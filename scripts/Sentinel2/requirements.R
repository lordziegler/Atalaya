# R >= 4.2 for scripts/Sentinel2/*.R. Installs only what is missing.
# Tested 2026-11-29: R 4.6.2, terra 1.9.34, ranger 0.18.0, tidymodels 1.5.0 (parsnip 1.6.1, tune 2.1.0,
# rsample 1.3.2, yardstick 1.4.0, workflows 1.3.0, recipes 1.4.0), ggplot2 4.0.3, dplyr 1.2.1, readr 2.2.0.
# Lockfile, if wanted: renv::init(bare = TRUE); source("scripts/Sentinel2/requirements.R"); renv::snapshot()
pkgs <- c("terra", "ranger", "tidymodels", "nnet", "cluster", "ggplot2", "dplyr", "readr", "yaml", "here")
install.packages(setdiff(pkgs, rownames(installed.packages())))
