"""Design the field plot network for RNSC Pueblo Viejo (locations are generated here, data are collected in the field).

Three purposes, kept independent (minimum distances between purposes):
  validation : stratified random sample by map class (Olofsson et al. 2014, Remote Sens. Environ. 148:42-57).
               n = 180 -> SE(overall accuracy) ~ 0.03 with the current class areas and user's accuracies.
               Each class gets an ordered list of reserve points (priority 2, 3, ...) used, in order, only when a
               primary point is unreachable; the skip reason must be recorded. Never use these points for training.
  training   : targeted sample where the model is uncertain (RF vote share < 0.6 or predicted AR),
               weighted by (1 - probability); used to retrain the RF.
  inventory  : floristic plots in homogeneous 30 m x 30 m windows of each spectral type, to name the types.
All points lie inside the reserve. Slopes > 35 deg are flagged as difficult, not removed (removing them would
change the validation population).
Spacing: validation points are only kept >= 30 m apart so that plot footprints do not overlap; a larger spacing
would turn the stratified random design into an inhibition design with unequal inclusion probabilities in small,
patchy classes (PC), biasing the Olofsson estimator. Training/inventory points are >= 30 m from validation points;
proximity does not bias a design-based estimate of a fixed map, but a validation point must never be used for
training.

usage: python3 design_field_plots.py
outputs: data/Campo/parcelas_campo_MAGNA9377.gpkg (layers: plots, inventory_records), data/Campo/parcelas_campo.gpx
"""
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()
ROOT = Path(__file__).resolve().parents[2]
STRATA = ROOT / "data/Sentinel2/results/R/stratum/estratos_9377.tif"
TYPES = ROOT / "data/Sentinel2/results/R/stratum/tipos_9377.tif"
FEAT = ROOT / "data/Sentinel2/features_2022_2026.tif"
POLY = ROOT / "data/Poligono/RNSC_PuebloViejo/RNSC_PuebloViejo_MAGNA9377.shp"
OUT = ROOT / "data/Campo"
SEED = 20261126
CLASSES = {1: "BA", 2: "AR", 3: "PA", 4: "PC"}
N_VAL = {1: 45, 2: 40, 3: 55, 4: 40}   # 180; >= 40 for the small classes
RESERVE_FRAC = 0.5                      # ordered reserve points per class
N_TRAIN, P_UNCERTAIN = 60, 0.6
N_INV, N_INV_RESERVE = 5, 2             # per spectral type
D_VAL, D_TRAIN, D_INV, D_CROSS = 30, 100, 150, 30  # minimum distances (m), see docstring
SLOPE_DIFFICULT = 35
PLOT_DESIGN = {
    "validation": "10 m x 10 m square centred on the point (= the S2 pixel) + description of the 30 m x 30 m surroundings",
    "training": "10 m x 10 m square centred on the point (= the S2 pixel) + description of the 30 m x 30 m surroundings",
    "inventory_BA": "20 m x 20 m: all stems DBH >= 5 cm (species, DBH, height) + 5 m x 5 m understorey cover",
    "inventory_AR": "10 m x 10 m: woody species cover and height + 5 m x 5 m herb cover",
    "inventory_PA": "5 m x 5 m releve: cover of every species (%), rosette (Espeletia) counts",
}


def read(path, band=1):
    ds = gdal.Open(str(path))
    return ds.GetRasterBand(band).ReadAsArray(), ds.GetGeoTransform(), ds.GetProjection()


def warp_to(path, band_name, gt, wkt, shape):
    ds = gdal.Open(str(path))
    names = [ds.GetRasterBand(i + 1).GetDescription() for i in range(ds.RasterCount)]
    te = (gt[0], gt[3] + shape[0] * gt[5], gt[0] + shape[1] * gt[1], gt[3])
    out = gdal.Warp("", ds, format="MEM", dstSRS=wkt, outputBounds=te, xRes=gt[1], yRes=-gt[5],
                    resampleAlg="bilinear", srcBands=[names.index(band_name) + 1], dstBands=[1])
    return out.GetRasterBand(1).ReadAsArray()


def reserve_mask(gt, wkt, shape):
    mem = gdal.GetDriverByName("MEM").Create("", shape[1], shape[0], 1, gdal.GDT_Byte)
    mem.SetGeoTransform(gt)
    mem.SetProjection(wkt)
    ds = ogr.Open(str(POLY))
    gdal.RasterizeLayer(mem, [1], ds.GetLayer(0), burn_values=[1])
    return mem.GetRasterBand(1).ReadAsArray().astype(bool)


def greedy(cand_rc, order, xy_of, n, d_self, taken_self, taken_other=(), d_other=0):
    """Accept candidates in `order` that are >= d_self from accepted points and >= d_other from `taken_other`."""
    acc = []
    other = np.array(taken_other, float).reshape(-1, 2)
    own = list(taken_self)
    for i in order:
        p = xy_of(*cand_rc[i])
        if own and np.min(np.hypot(*(np.array(own) - p).T)) < d_self:
            continue
        if len(other) and np.min(np.hypot(*(other - p).T)) < d_other:
            continue
        acc.append(cand_rc[i])
        own.append(p)
        if len(acc) == n:
            break
    return acc


def homogeneous(a, valid):
    """True where the 3x3 neighbourhood has a single value (and is valid)."""
    h, w = a.shape
    p = np.pad(a, 1, constant_values=-1)
    v = np.pad(valid, 1, constant_values=False)
    ok = valid.copy()
    for dy in range(3):
        for dx in range(3):
            ok &= (p[dy:dy + h, dx:dx + w] == a) & v[dy:dy + h, dx:dx + w]
    return ok


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    cls, gt, wkt = read(STRATA)
    prob, _, _ = read(STRATA, 2)
    typ, _, _ = read(TYPES)
    shape = cls.shape
    inside = reserve_mask(gt, wkt, shape)
    slope = warp_to(FEAT, "slope", gt, wkt, shape)
    elev = warp_to(FEAT, "elevation", gt, wkt, shape)
    xy = lambda r, c: np.array([gt[0] + (c + .5) * gt[1], gt[3] + (r + .5) * gt[5]])  # noqa: E731

    plots = []  # (plot_id, purpose, priority, r, c, extra dict)

    # ---- validation: stratified random by map class, primary + ordered reserves -------------------------
    val_xy = []
    for k, n in N_VAL.items():
        rc = np.argwhere(inside & (cls == k))
        n_tot = n + int(np.ceil(n * RESERVE_FRAC))
        acc = greedy(rc, rng.permutation(len(rc)), xy, n_tot, D_VAL, val_xy)
        assert len(acc) >= n, f"class {k}: only {len(acc)} of {n} primary points fit at {D_VAL} m"
        if len(acc) < n_tot:
            print(f"class {CLASSES[k]}: {len(acc) - n} reserves (asked {n_tot - n}); no more fit at {D_VAL} m")
        for j, (r, c) in enumerate(acc):
            prio = 1 if j < n else 2 + (j - n)
            plots.append(("validation", prio, r, c, {"stratum_px": int(rc.shape[0]),
                                                     "incl_prob": n / rc.shape[0] if prio == 1 else None}))
            val_xy.append(xy(r, c))

    # ---- training: uncertainty-weighted, away from validation points ------------------------------------
    cand = inside & ((prob < P_UNCERTAIN) | (cls == 2)) & ~np.isnan(prob)
    rc = np.argwhere(cand)
    wgt = 1 - prob[cand] + 1e-6
    order = np.argsort(-rng.random(len(rc)) ** (1 / wgt))  # weighted sampling without replacement
    tr = greedy(rc, order, xy, N_TRAIN, D_TRAIN, [], val_xy, D_CROSS)
    assert len(tr) == N_TRAIN, len(tr)
    plots += [("training", 1, r, c, {}) for r, c in tr]
    tr_xy = [xy(r, c) for r, c in tr]

    # ---- inventory: homogeneous 3x3 windows of each spectral type ----------------------------------------
    hom = homogeneous(typ, inside & (typ > 0))
    inv_xy = []
    for t in sorted(int(v) for v in np.unique(typ[inside & (typ > 0)])):
        rc = np.argwhere(hom & (typ == t))
        acc = greedy(rc, rng.permutation(len(rc)), xy, N_INV + N_INV_RESERVE, D_INV, inv_xy, val_xy + tr_xy, 50)
        if len(acc) < N_INV:
            print(f"type {t}: only {len(acc)} homogeneous sites available")
        for j, (r, c) in enumerate(acc):
            plots.append(("inventory", 1 if j < N_INV else 2 + j - N_INV, r, c, {}))
            inv_xy.append(xy(r, c))

    # ---- self-checks --------------------------------------------------------------------------------------
    pts = {p: np.array([xy(r, c) for q, _, r, c, _ in plots if q == p]) for p in ("validation", "training", "inventory")}
    for p, d in (("validation", D_VAL), ("training", D_TRAIN), ("inventory", D_INV)):
        a = pts[p]
        dd = np.hypot(*(a[:, None] - a[None]).transpose(2, 0, 1)) + np.eye(len(a)) * 1e9
        assert dd.min() >= d - 1e-6, (p, dd.min())
    assert np.hypot(*(pts["training"][:, None] - pts["validation"][None]).transpose(2, 0, 1)).min() >= D_CROSS
    assert all(inside[r, c] for _, _, r, c, _ in plots)

    # ---- write GeoPackage (design fields + empty observation fields for QField) --------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    gpkg = OUT / "parcelas_campo_MAGNA9377.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(9377)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    wgs = osr.SpatialReference()
    wgs.ImportFromEPSG(4326)
    wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    to_wgs = osr.CoordinateTransformation(srs, wgs)
    ds = ogr.GetDriverByName("GPKG").CreateDataSource(str(gpkg))
    lyr = ds.CreateLayer("plots", srs, ogr.wkbPoint)
    design = [("plot_id", ogr.OFTString), ("purpose", ogr.OFTString), ("priority", ogr.OFTInteger),
              ("map_class", ogr.OFTString), ("map_prob", ogr.OFTReal), ("map_type", ogr.OFTInteger),
              ("elev_m", ogr.OFTReal), ("slope_deg", ogr.OFTReal), ("difficult", ogr.OFTInteger),
              ("stratum_px", ogr.OFTInteger), ("incl_prob", ogr.OFTReal), ("plot_design", ogr.OFTString),
              ("lon", ogr.OFTReal), ("lat", ogr.OFTReal)]
    observed = [("obs_date", ogr.OFTDate), ("observers", ogr.OFTString), ("gps_acc_m", ogr.OFTReal),
                ("obs_stratum", ogr.OFTString), ("obs_conf", ogr.OFTInteger), ("homog_30m", ogr.OFTInteger),
                ("cov_tree", ogr.OFTReal), ("cov_shrub", ogr.OFTReal), ("cov_herb", ogr.OFTReal),
                ("cov_rosette", ogr.OFTReal), ("cov_bare", ogr.OFTReal), ("canopy_h_m", ogr.OFTReal),
                ("dom_sp1", ogr.OFTString), ("dom_sp1_cov", ogr.OFTReal), ("dom_sp2", ogr.OFTString),
                ("dom_sp2_cov", ogr.OFTReal), ("dom_sp3", ogr.OFTString), ("dom_sp3_cov", ogr.OFTReal),
                ("photos", ogr.OFTString), ("skipped_reason", ogr.OFTString), ("notes", ogr.OFTString)]
    for name, typ_ in design + observed:
        lyr.CreateField(ogr.FieldDefn(name, typ_))
    prefix = {"validation": "V", "training": "T", "inventory": "I"}
    count = {p: 0 for p in prefix}
    for purpose, prio, r, c, extra in plots:
        count[purpose] += 1
        x, y = xy(r, c)
        lon, lat, _ = to_wgs.TransformPoint(x, y)
        k = int(cls[r, c])
        t = int(typ[r, c]) if typ[r, c] > 0 else None
        f = ogr.Feature(lyr.GetLayerDefn())
        f.SetField("plot_id", f"{prefix[purpose]}{count[purpose]:03d}")
        f.SetField("purpose", purpose)
        f.SetField("priority", prio)
        f.SetField("map_class", CLASSES[k])
        f.SetField("map_prob", round(float(prob[r, c]), 3))
        if t:
            f.SetField("map_type", t)
        f.SetField("elev_m", round(float(elev[r, c]), 1))
        f.SetField("slope_deg", round(float(slope[r, c]), 1))
        f.SetField("difficult", int(slope[r, c] > SLOPE_DIFFICULT))
        if extra.get("stratum_px"):
            f.SetField("stratum_px", extra["stratum_px"])
        if extra.get("incl_prob"):
            f.SetField("incl_prob", extra["incl_prob"])
        key = purpose if purpose != "inventory" else f"inventory_{CLASSES[t // 10]}"
        f.SetField("plot_design", PLOT_DESIGN[key])
        f.SetField("lon", round(lon, 7))
        f.SetField("lat", round(lat, 7))
        g = ogr.Geometry(ogr.wkbPoint)
        g.AddPoint_2D(float(x), float(y))
        f.SetGeometry(g)
        lyr.CreateFeature(f)
    rec = ds.CreateLayer("inventory_records", geom_type=ogr.wkbNone)  # one row per stem / species in inventory plots
    for name, typ_ in [("plot_id", ogr.OFTString), ("species", ogr.OFTString), ("growth_form", ogr.OFTString),
                       ("dbh_cm", ogr.OFTReal), ("height_m", ogr.OFTReal), ("cover_pct", ogr.OFTReal),
                       ("n_individuals", ogr.OFTInteger), ("voucher_id", ogr.OFTString), ("notes", ogr.OFTString)]:
        rec.CreateField(ogr.FieldDefn(name, typ_))
    ds = None

    gdal.VectorTranslate(str(OUT / "parcelas_campo.gpx"), str(gpkg), format="GPX", dstSRS="EPSG:4326",
                         SQLStatement="SELECT plot_id AS name, purpose || ' p' || priority || ' ' || map_class AS desc, "
                                      "geom FROM plots", SQLDialect="SQLITE", layerName="waypoints")

    print(f"plots written to {gpkg.name}:")
    for p in prefix:
        sel = [q for q in plots if q[0] == p]
        prim = [q for q in sel if q[1] == 1]
        dif = sum(1 for q in prim if slope[q[2], q[3]] > SLOPE_DIFFICULT)
        print(f"  {p:<10} primary {len(prim):>3}  reserves {len(sel) - len(prim):>3}  difficult(>35 deg) {dif}")
    by = {}
    for q in plots:
        if q[1] == 1:
            key = (q[0], CLASSES[int(cls[q[2], q[3]])])
            by[key] = by.get(key, 0) + 1
    print("  primary by map class:", dict(sorted(by.items())))
    inv_t = {}
    for q in plots:
        if q[0] == "inventory" and q[1] == 1:
            inv_t[int(typ[q[2], q[3]])] = inv_t.get(int(typ[q[2], q[3]]), 0) + 1
    print("  inventory primary by type:", dict(sorted(inv_t.items())))
    print("self-checks passed: min distances, purpose separation, all inside the reserve")
