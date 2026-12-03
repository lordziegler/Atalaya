# 06 - Figures for the R pipeline (same set as 06_reporte.py). The Python-vs-R comparison lives in 06_reporte.py,
# and docs/Sentinel2/REPORT-rf-template.qmd assembles both.
# outputs: data/Sentinel2/results/R/<target>/{fig_importance.png, fig_confusion.png, fig_learning_curve.png, fig_maps.png}

source(here::here("scripts/Sentinel2/common.R"))
suppressPackageStartupMessages({
  library(ggplot2)
  library(terra)
})

o <- out_dir()
classes <- read_training()$classes
okabe_ito <- c("#009E73", "#E69F00", "#F0E442", "#CC79A7", "#0072B2", "#D55E00", "#56B4E9", "#000000")

imp <- read_csv(file.path(o, "importance.csv"), show_col_types = FALSE)
p <- ggplot(imp, aes(importance, reorder(variable, importance))) +
  geom_col(fill = "#0072B2") +
  geom_errorbar(aes(xmin = importance - sd, xmax = importance + sd), orientation = "y", width = 0.3, colour = "grey40") +
  geom_vline(xintercept = 0, colour = "grey30") +
  labs(x = "Drop in held-out accuracy when permuted\n(mean ± SD over spatial folds)", y = NULL) +
  theme_minimal()
ggsave(file.path(o, "fig_importance.png"), p, width = 6, height = 6, dpi = 150)

cm <- read_csv(file.path(o, "confusion.csv"), show_col_types = FALSE) |>
  mutate(pred = factor(pred, rev(classes)), ref = factor(ref, classes))
p <- ggplot(cm, aes(ref, pred, fill = n)) +
  geom_tile() +
  geom_text(aes(label = n, colour = n > max(n) / 2), show.legend = FALSE) +
  scale_colour_manual(values = c("black", "white")) +
  scale_fill_distiller(palette = "Blues", direction = 1) +
  labs(x = "Reference label", y = "Predicted (nested spatial CV)") +
  theme_minimal()
ggsave(file.path(o, "fig_confusion.png"), p, width = 5, height = 4.5, dpi = 150)

lc <- read_csv(file.path(o, "learning_curve.csv"), show_col_types = FALSE) |>
  group_by(fraction) |>
  summarise(n = mean(n_train), te = mean(test_acc), sd = sd(test_acc), tr = mean(train_acc))
p <- ggplot(lc, aes(n)) +
  geom_pointrange(aes(y = te, ymin = te - sd, ymax = te + sd), colour = "#0072B2") +
  geom_line(aes(y = te), colour = "#0072B2") +
  geom_line(aes(y = tr), linetype = "dashed", colour = "grey40") +
  coord_cartesian(ylim = c(0.5, 1.02)) +
  labs(x = "Training pixels (n)", y = "Accuracy (proportion)",
       caption = "solid: held-out fold (mean ± SD); dashed: training pixels") +
  theme_minimal()
ggsave(file.path(o, "fig_learning_curve.png"), p, width = 5, height = 4, dpi = 150)

m <- rast(file.path(o, "map.tif"))
panels <- c("class", "prob_max", "DI", "AOA", paste0("prob_", classes))
png(file.path(o, "fig_maps.png"), width = 1900, height = 520 * ceiling(length(panels) / 4), res = 120)
par(mfrow = c(ceiling(length(panels) / 4), 4))
for (k in panels) {
  if (k == "class") {
    plot(m[[k]], col = okabe_ito[seq_along(classes)], type = "classes", levels = classes, main = k, axes = FALSE)
  } else if (k == "AOA") {
    plot(m[[k]], col = c("#D55E00", "#F0F0F0"), type = "classes", levels = c("outside", "inside"), main = k, axes = FALSE)
  } else {
    plot(m[[k]], col = hcl.colors(50, "viridis"), range = if (k == "DI") NULL else c(0, 1), main = k, axes = FALSE)
  }
}
invisible(dev.off())
cat("figures in", o, "\n")
