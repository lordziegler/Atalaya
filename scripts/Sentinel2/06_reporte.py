"""06 - Figures and the Python-vs-R comparison.

Figures in data/Sentinel2/results/py/<target>/: fig_importance.png, fig_confusion.png, fig_learning_curve.png, fig_maps.png.
Comparison (needs both pipelines through 05): data/Sentinel2/results/comparison_<target>.csv. Two equivalence checks
fail loudly: (1) identical training tables (ids, labels, blocks, folds, predictor values) and (2) identical metric
definitions (Python metrics() on R's out-of-fold predictions reproduces R's metrics.csv). Model outputs are expected
to differ (random streams, bootstrap and node-size semantics, tie-breaking in tuning) and are reported, not asserted.
"""
import matplotlib
import numpy as np
import pandas as pd
from osgeo import gdal

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from common import CFG, PRED, ROOT, TARGET, metrics, out, training  # noqa: E402

gdal.UseExceptions()
OKABE_ITO = ["#009E73", "#E69F00", "#F0E442", "#CC79A7", "#0072B2", "#D55E00", "#56B4E9", "#000000"]
d, classes = training()
o = out()

imp = pd.read_csv(o / "importance.csv").iloc[::-1]
fig, ax = plt.subplots(figsize=(6, 6))
ax.barh(imp.variable, imp.importance, xerr=imp.sd, color="#0072B2", ecolor="0.4")
ax.axvline(0, color="0.3", lw=0.8)
ax.set_xlabel("Drop in held-out accuracy when permuted\n(mean ± SD over spatial folds)")
fig.tight_layout()
fig.savefig(o / "fig_importance.png", dpi=150)

cm = pd.read_csv(o / "confusion.csv").pivot(index="pred", columns="ref", values="n").loc[classes, classes]
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.imshow(cm, cmap="Blues")
for (i, j), n in np.ndenumerate(cm.to_numpy()):
    ax.text(j, i, int(n), ha="center", va="center", color="white" if n > cm.to_numpy().max() / 2 else "black")
ax.set_xticks(range(len(classes)), classes)
ax.set_yticks(range(len(classes)), classes)
ax.set_xlabel("Reference label")
ax.set_ylabel("Predicted (nested spatial CV)")
fig.tight_layout()
fig.savefig(o / "fig_confusion.png", dpi=150)

lc = pd.read_csv(o / "learning_curve.csv").groupby("fraction").agg(
    n=("n_train", "mean"), te=("test_acc", "mean"), sd=("test_acc", "std"), tr=("train_acc", "mean"))
fig, ax = plt.subplots(figsize=(5, 4))
ax.errorbar(lc.n, lc.te, yerr=lc.sd, marker="o", color="#0072B2", label="held-out fold (mean ± SD)")
ax.plot(lc.n, lc.tr, "--", color="0.4", label="training pixels")
ax.set_xlabel("Training pixels (n)")
ax.set_ylabel("Accuracy (proportion)")
ax.set_ylim(0.5, 1.02)
ax.legend()
fig.tight_layout()
fig.savefig(o / "fig_learning_curve.png", dpi=150)

ds = gdal.Open(str(o / "map.tif"))
bands = {ds.GetRasterBand(i + 1).GetDescription(): ds.GetRasterBand(i + 1).ReadAsArray() for i in range(ds.RasterCount)}
panels = ["class", "prob_max", "DI", "AOA"] + [f"prob_{c}" for c in classes]
fig, axs = plt.subplots(-(-len(panels) // 4), 4, figsize=(16, 4.4 * -(-len(panels) // 4)), squeeze=False)
for ax, k in zip(axs.flat, panels):
    if k == "class":
        im = ax.imshow(bands[k], cmap=ListedColormap(OKABE_ITO[:len(classes)]), vmin=0.5, vmax=len(classes) + 0.5,
                       interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, ticks=range(1, len(classes) + 1), shrink=0.8)
        cb.ax.set_yticklabels(classes)
    elif k == "AOA":
        im = ax.imshow(bands[k], cmap=ListedColormap(["#D55E00", "#F0F0F0"]), vmin=-0.5, vmax=1.5, interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, ticks=[0, 1], shrink=0.8)
        cb.ax.set_yticklabels(["outside", "inside"])
    else:
        im = ax.imshow(bands[k], cmap="viridis", vmin=0, vmax=None if k == "DI" else 1)
        fig.colorbar(im, ax=ax, shrink=0.8, label="DI (unitless)" if k == "DI" else "probability")
    ax.set_title(k)
    ax.set_axis_off()
for ax in list(axs.flat)[len(panels):]:
    ax.set_axis_off()
fig.suptitle(f"{TARGET}: Python RF, 10 m, EPSG:32617 ({ds.RasterXSize} x {ds.RasterYSize} px)")
fig.tight_layout()
fig.savefig(o / "fig_maps.png", dpi=120)
print("figures in", o)

# ---- Python vs R ---------------------------------------------------------------------------------
r = out("R")
if not (r / "map.tif").exists():
    raise SystemExit(f"R results missing in {r}: run 02-05_*.R to compare")
td, _ = training("R")
key = ["fold", "block", "row", "col"]
assert (d.id.to_numpy() == td.id.to_numpy()).all() and (d.label.to_numpy() == td.label.to_numpy()).all(), "ids/labels differ"
assert np.array_equal(d[key].to_numpy(float), td[key].to_numpy(float)), "blocks/folds differ"
assert np.abs(d[PRED].to_numpy() - td[PRED].to_numpy()).max() < 1e-9, "predictor values differ"

mp, mr = pd.read_csv(o / "metrics.csv"), pd.read_csv(r / "metrics.csv")
oof_r = pd.read_csv(r / "oof.csv", dtype={"id": str})
mine = pd.Series(metrics(oof_r.label, oof_r.pred, oof_r[[f"prob_{c}" for c in classes]].to_numpy(), classes))
theirs = mr[mr.model == "rf"].set_index("metric").estimate.reindex(mine.index)
assert np.allclose(mine, theirs, atol=1e-12, equal_nan=True), "metric definitions differ between common.py and common.R"
print("checks passed: identical training tables and metric definitions")

tp, tr_ = pd.read_csv(o / "tuning.csv"), pd.read_csv(r / "tuning.csv")
rows = [{"item": f"final {k}", "py": tp[tp.search == "final"].iloc[0][k], "R": tr_[tr_.search == "final"].iloc[0][k]}
        for k in ["mtry", "min_n"]]
both = mp.merge(mr, on=["model", "metric"], suffixes=("_py", "_R"))
for _, x in both.iterrows():
    rows.append({"item": f"{x.model} {x.metric}", "py": x.estimate_py, "R": x.estimate_R,
                 "py_ci": f"{x.lo_py:.3f}-{x.hi_py:.3f}" if pd.notna(x.lo_py) else "",
                 "R_ci": f"{x.lo_R:.3f}-{x.hi_R:.3f}" if pd.notna(x.lo_R) else ""})
oof_p = pd.read_csv(o / "oof.csv", dtype={"id": str})
rows.append({"item": "OOF pixels with the same predicted class (%)", "py": 100 * (oof_p.pred == oof_r.pred).mean()})
cr = pd.read_csv(r / "confusion.csv").pivot(index="pred", columns="ref", values="n").loc[classes, classes]
rows.append({"item": "confusion matrix: sum |py - R| (pixels)", "py": float(np.abs(cm.to_numpy() - cr.to_numpy()).sum())})
ip, ir = pd.read_csv(o / "importance.csv").set_index("variable"), pd.read_csv(r / "importance.csv").set_index("variable")
rows.append({"item": "importance rank correlation (Spearman)", "py": ip.importance.corr(ir.importance.reindex(ip.index), method="spearman")})
rows.append({"item": "importance top 5", "py": ", ".join(ip.index[:5]), "R": ", ".join(ir.index[:5])})


def band(path, name):
    ds = gdal.Open(str(path))
    return next(ds.GetRasterBand(i + 1).ReadAsArray() for i in range(ds.RasterCount)
                if ds.GetRasterBand(i + 1).GetDescription() == name)


cp, cr_map, aoa_r = bands["class"], band(r / "map.tif", "class"), band(r / "map.tif", "AOA")
both_px = ~np.isnan(cp) & ~np.isnan(cr_map)
inpoly = band(ROOT / CFG["features"], "in_poly") == 1
rows.append({"item": "map agreement, all pixels (%)", "py": 100 * (cp == cr_map)[both_px].mean()})
rows.append({"item": "map agreement, reserve (%)", "py": 100 * (cp == cr_map)[both_px & inpoly].mean()})
rows.append({"item": "AOA agreement, all pixels (%)", "py": 100 * (bands["AOA"] == aoa_r)[both_px].mean()})
ap, ar = pd.read_csv(o / "areas.csv").set_index("class"), pd.read_csv(r / "areas.csv").set_index("class")
rows += [{"item": f"area {c} in reserve (ha)", "py": ap.area_ha[c], "R": ar.area_ha[c]} for c in classes]
comp = pd.DataFrame(rows)
comp.to_csv(ROOT / CFG["results"] / f"comparison_{TARGET}.csv", index=False)
per_class = comp.item.str.contains("_fold_|spec_|AUC_") | (~comp.item.str.startswith("rf ") & comp.item.str.contains("UA_|PA_|F1_"))
with pd.option_context("display.max_rows", 200, "display.width", 200):
    print(comp[~per_class].round(3).to_string(index=False))
