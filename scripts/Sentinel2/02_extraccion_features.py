"""02 - Training table: one row per labelled 10 m pixel with its predictors, spatial block and CV fold.

Unit = the 10 m pixel of the feature stack (EPSG:32617), the same unit as the map and the field plots (10 m x 10 m).
  stratum: photo-interpreted points (labels.csv, NC dropped) + field plots with obs_stratum.
  species: field plots with dom_sp1 covering >= min_cover % of the pixel, inside the `within` strata.
Only field plots with purpose training/inventory are read. Validation plots (V###) are the independent probability
sample for map accuracy (Olofsson et al. 2014) and must never enter training or CV.
A field label replaces a photo label on the same pixel. 02_extraccion_features.R writes the same table; 06_* checks it.

output: data/Sentinel2/results/py/<target>/training.csv
"""
import numpy as np
import pandas as pd
from osgeo import gdal, ogr, osr

from common import CFG, PRED, ROOT, TARGET, out

gdal.UseExceptions()
ogr.UseExceptions()
spec = CFG["targets"][TARGET]
ds = gdal.Open(str(ROOT / CFG["features"]))
names = [ds.GetRasterBand(i + 1).GetDescription() for i in range(ds.RasterCount)]
stack = ds.ReadAsArray()
gt = ds.GetGeoTransform()

# predictor redundancy check (stage 6): no pair of near-duplicates for a tree
v = pd.DataFrame(stack[[names.index(p) for p in PRED]].reshape(len(PRED), -1).T, columns=PRED).dropna()
rho = v.rank().corr().abs().to_numpy(copy=True)
np.fill_diagonal(rho, 0)
assert rho.max() < CFG["max_abs_spearman"], f"near-duplicate predictors: max |Spearman| = {rho.max():.4f}"

# field plots -> pixel row/col on the feature grid
src = ogr.Open(str(ROOT / CFG["field_plots"]))
lyr = src.GetLayer("plots")
s_srs, t_srs = lyr.GetSpatialRef().Clone(), osr.SpatialReference(wkt=ds.GetProjection())
for s in (s_srs, t_srs):
    s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
tr = osr.CoordinateTransformation(s_srs, t_srs)
rows = []
for f in lyr:
    g = f.GetGeometryRef().Clone()
    g.Transform(tr)
    rows.append(f.items() | {"x": g.GetX(), "y": g.GetY()})
field = pd.DataFrame(rows)
field = field[field.purpose.isin(["training", "inventory"])]
field["col"] = np.floor((field.x - gt[0]) / gt[1]).astype(int)
field["row"] = np.floor((field.y - gt[3]) / gt[5]).astype(int)

if TARGET == "stratum":
    pts = pd.read_csv(ROOT / CFG["points"])
    lab = pd.read_csv(ROOT / CFG["labels"], dtype={"stratum": str})
    assert len(pts) == len(lab) == len(pts.merge(lab, on="id")), "points.csv and labels.csv ids differ"
    photo = pts.merge(lab, on="id")
    photo = photo[photo.stratum.notna() & (photo.stratum != "NC")]
    photo = pd.DataFrame({"id": [f"photo_{i:03d}" for i in photo.id], "source": "photo", "label": photo.stratum,
                          "confidence": photo.confidence, "row": photo.row, "col": photo["col"]})
    f = field[field.obs_stratum.notna() & (field.obs_stratum != "")]
    f = pd.DataFrame({"id": f.plot_id, "source": "field", "label": f.obs_stratum, "confidence": f.obs_conf,
                      "row": f.row, "col": f["col"]})
    d = pd.concat([f, photo[~photo.set_index(["row", "col"]).index.isin(f.set_index(["row", "col"]).index)]])
    assert set(d.label) <= set(spec["classes"]), f"unknown stratum labels: {set(d.label) - set(spec['classes'])}"
else:
    f = field[field.dom_sp1.notna() & (field.dom_sp1 != "") & (field.dom_sp1_cov >= spec["min_cover"])
              & field.obs_stratum.isin(spec["within"])]
    d = pd.DataFrame({"id": f.plot_id, "source": "field", "label": f.dom_sp1.map(lambda s: spec["groups"].get(s, s)),
                      "confidence": f.obs_conf, "row": f.row, "col": f["col"]})
    n = d.label.value_counts()
    print("species labels per class:", n.to_dict())
    d = d[d.label.isin(n[n >= spec["min_per_class"]].index)]
    if d.label.nunique() < 2:
        raise SystemExit(f"species: fewer than 2 classes with >= {spec['min_per_class']} field labels "
                         "(dom_sp1 in training/inventory plots). Measure the plots first.")

inside = (d.row >= 0) & (d.row < ds.RasterYSize) & (d["col"] >= 0) & (d["col"] < ds.RasterXSize)
d = d[inside].copy()
assert not d.duplicated(["row", "col"]).any(), "two labels on one pixel"
d["x"], d["y"] = gt[0] + (d["col"] + 0.5) * gt[1], gt[3] + (d.row + 0.5) * gt[5]
px = int(round(CFG["cv"]["block_m"] / gt[1]))
d["block"] = (d.row // px) * 1000 + d["col"] // px
d["fold"] = (d.row // px + 2 * (d["col"] // px)) % CFG["cv"]["folds"] + 1
d[PRED] = stack[[names.index(p) for p in PRED]][:, d.row, d["col"]].T.astype(np.float64)  # exact float32 values
na = d[PRED].isna().any(axis=1)
d = d[~na].sort_values("id")
d.to_csv(out() / "training.csv", index=False)
print(f"{TARGET}: {len(d)} pixels ({(~inside).sum()} outside grid, {na.sum()} with NaN predictors dropped) | "
      f"max |Spearman| between predictors {rho.max():.4f}")
print(pd.crosstab(d.fold, d.label, margins=True))
