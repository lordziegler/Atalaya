"""05 - Map on the native 10 m grid of the feature stack (EPSG:32617, CRS and geotransform copied from it).

map.tif bands: class (1..K in config order, NaN = not predicted), prob_max, prob_<class> (mean leaf class frequency
over trees, not a calibrated accuracy: see calibration.csv of 04), DI, AOA (1 = inside the area of applicability).
DI (Meyer & Pebesma 2021): distance to the nearest training pixel in predictor space (standardized, weighted by the
held-out permutation importance of 03) divided by the mean distance between training pixels. AOA threshold = largest
DI of a training pixel to the training pixels of the other CV folds, after removing boxplot outliers (Q3 + 1.5 IQR).
Outside the AOA the model extrapolates; the class there should not be used.
species: predicted only where the stratum map (same language) is one of `within`.
areas.csv: share of predicted reserve pixels x reserve area. Pixel counting is biased by map errors; unbiased areas
need the validation sample (Olofsson et al. 2014).

outputs: data/Sentinel2/results/py/<target>/{map.tif, areas.csv}
"""
import joblib
import numpy as np
import pandas as pd
from osgeo import gdal
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

from common import CFG, PRED, ROOT, TARGET, out, proba, training

gdal.UseExceptions()
d, classes = training()
model = joblib.load(out() / "model.joblib")
ds = gdal.Open(str(ROOT / CFG["features"]))
names = [ds.GetRasterBand(i + 1).GetDescription() for i in range(ds.RasterCount)]
A = ds.ReadAsArray()
X = A[[names.index(p) for p in PRED]].reshape(len(PRED), -1).T  # ponytail: whole stack in RAM (181k px); chunk rows for big AOIs
ok = ~np.isnan(X).any(axis=1)
if TARGET == "species":
    strata = gdal.Open(str(out().parent / "stratum" / "map.tif")).GetRasterBand(1).ReadAsArray().ravel()
    codes = [CFG["targets"]["stratum"]["classes"].index(s) + 1 for s in CFG["targets"]["species"]["within"]]
    ok &= np.isin(strata, codes)

prob = np.full((len(X), len(classes)), np.nan)
prob[ok] = proba(model, X[ok], classes)
cls = np.where(ok, np.nan_to_num(prob).argmax(1) + 1, np.nan)

imp = pd.read_csv(out() / "importance.csv").set_index("variable").importance.clip(lower=0)[PRED].to_numpy()
mu, sd = d[PRED].mean().to_numpy(), d[PRED].std().to_numpy()
T = (d[PRED].to_numpy() - mu) / sd * imp
dbar = pdist(T).mean()
D = squareform(pdist(T))
D[d.fold.to_numpy()[:, None] == d.fold.to_numpy()[None, :]] = np.inf
di_train = D.min(axis=1) / dbar
q1, q3 = np.percentile(di_train, [25, 75])
thr = di_train[di_train <= q3 + 1.5 * (q3 - q1)].max()
di = np.full(len(X), np.nan)
di[ok] = cKDTree(T).query((X[ok] - mu) / sd * imp)[0] / dbar
aoa = np.where(ok, di <= thr, np.nan)

layers = {"class": cls, "prob_max": prob.max(axis=1)} | {f"prob_{c}": prob[:, j] for j, c in enumerate(classes)} \
    | {"DI": di, "AOA": aoa}
dst = gdal.GetDriverByName("GTiff").Create(str(out() / "map.tif"), ds.RasterXSize, ds.RasterYSize, len(layers),
                                           gdal.GDT_Float32, ["COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES"])
dst.SetGeoTransform(ds.GetGeoTransform())
dst.SetProjection(ds.GetProjection())
for i, (k, a) in enumerate(layers.items(), 1):
    b = dst.GetRasterBand(i)
    b.WriteArray(a.reshape(ds.RasterYSize, ds.RasterXSize).astype(np.float32))
    b.SetDescription(k)
    b.SetNoDataValue(np.nan)
dst.SetMetadata({"classes": ",".join(f"{j + 1}={c}" for j, c in enumerate(classes)), "aoa_threshold": str(thr)})
dst = None

inside = (A[names.index("in_poly")].ravel() == 1) & ok
a = pd.DataFrame({"class": [classes[int(c) - 1] for c in cls[inside]], "aoa": aoa[inside] == 1})
areas = a.groupby("class").agg(n_px=("aoa", "size"), n_outside_aoa=("aoa", lambda s: (~s).sum())).reindex(classes, fill_value=0)
areas["pct"] = 100 * areas.n_px / areas.n_px.sum()
areas["area_ha"] = areas.pct / 100 * CFG["reserve_area_ha"]
areas.reset_index().to_csv(out() / "areas.csv", index=False)
print(f"AOA threshold {thr:.3f}: {np.nanmean(aoa[ok]) * 100:.1f} % of predicted pixels inside the AOA")
print(areas.round(2).to_string())
