"""Build the 10 m predictor stack for the RF model (Sentinel-2 L2A, EPSG:32617).

Inputs : data/Sentinel2/clips/*.tif (download_s2_l2a.py), Copernicus DEM GLO-30 (Planetary Computer).
Output : data/Sentinel2/features_<start>_<end>.tif with bands
         blue green red re1 re2 re3 nir nir08 swir1 swir2  (median topographically corrected surface reflectance)
         NDVI EVI SAVI NDMI NBR NDRE CIre MSI, tex_nir (5x5 std of 10 m NIR), elevation slope northness eastness,
         illum (median cos incidence), n_clear, in_poly
Masking: SCL not in {4, 5, 6}, dilated by CLOUD_BUFFER px; DN = 0; reflectance outside (0, 1].
Reflectance = (DN + boa_offset) / 10000 (offset -1000 from processing baseline 04.00).
Topographic correction: statistical-empirical correction per scene, band and NDVI tercile (Teillet et al. 1982):
rho' = rho - b * (cos i - mean cos i). The Planetary Computer L2A is produced by Sen2Cor with a DEM, and the raw
composite shows a *negative* reflectance-illumination dependence in paramo (r = -0.5 to -0.7, i.e. over-corrected),
for which the C-correction is undefined; the statistical-empirical form removes linear dependence of either sign.
Resolution: B02/B03/B04/B08 native 10 m; 20 m bands bilinear to 10 m at download; DEM cubic spline to 10 m.

usage: python3 build_features_s2.py [start=2022-01-01] [end=2026-12-31]
"""
import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr

gdal.UseExceptions()
ROOT = Path(__file__).resolve().parents[2]
CLIPS = ROOT / "data/Sentinel2/clips"
POLY = ROOT / "data/Polygon/RNSC_PuebloViejo/RNSC_PuebloViejo_MAGNA9377.shp"
START = sys.argv[1] if len(sys.argv) > 1 else "2022-01-01"
END = sys.argv[2] if len(sys.argv) > 2 else "2026-12-31"
OUT = ROOT / f"data/Sentinel2/features_{START[:4]}_{END[:4]}.tif"
UA = {"User-Agent": "gis-qa-client/1.0", "Content-Type": "application/json"}
NAMES = ["blue", "green", "red", "nir", "re1", "re2", "re3", "nir08", "swir1", "swir2"]  # clip band order
CLOUD_BUFFER = 3  # px (30 m)


def http_json(url, body=None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def dilate(m, r):
    p = np.pad(m, r)
    out = np.zeros_like(m)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx <= r * r:
                out |= p[r + dy:r + dy + m.shape[0], r + dx:r + dx + m.shape[1]]
    return out


def local_std(a, r=2):
    """Std in a (2r+1)^2 window (edges use the available neighbours)."""
    p = np.pad(a, r, mode="reflect")
    s = np.zeros_like(a, dtype=np.float64)
    s2 = np.zeros_like(s)
    n = (2 * r + 1) ** 2
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            v = p[dy:dy + a.shape[0], dx:dx + a.shape[1]]
            s += v
            s2 += v * v
    return np.sqrt(np.maximum(s2 / n - (s / n) ** 2, 0)).astype(np.float32)


def cos_incidence(slope_deg, aspect_deg, sun_zenith, sun_az):
    sz, s = np.deg2rad(sun_zenith), np.deg2rad(slope_deg)
    return np.cos(sz) * np.cos(s) + np.sin(sz) * np.sin(s) * np.cos(np.deg2rad(sun_az - aspect_deg))


def se_correct(band, ok, cos_i, strata):
    """Statistical-empirical topographic correction within each stratum (sign-agnostic, mean-preserving)."""
    out = band.copy()
    for s in np.unique(strata):
        m = ok & (strata == s)
        if m.sum() < 1000:
            continue
        b1, _ = np.polyfit(cos_i[m], band[m], 1)
        sel = strata == s
        out[sel] = band[sel] - b1 * (cos_i[sel] - cos_i[m].mean())
    return out


def dem_on_grid(gt, w, h, wkt):
    items = http_json("https://planetarycomputer.microsoft.com/api/stac/v1/search",
                      {"collections": ["cop-dem-glo-30"], "bbox": [-77.80, 1.02, -77.76, 1.06], "limit": 5})["features"]
    token = http_json("https://planetarycomputer.microsoft.com/api/sas/v1/token/cop-dem-glo-30")["token"]
    srcs = [f"/vsicurl/{i['assets']['data']['href']}?{token}" for i in items]
    pad = 20
    te = (gt[0] - pad * 10, gt[3] - (h + pad) * 10, gt[0] + (w + pad) * 10, gt[3] + pad * 10)
    with tempfile.TemporaryDirectory() as tmp:
        dem = Path(tmp) / "dem.tif"
        gdal.Warp(str(dem), srcs, dstSRS=wkt, outputBounds=te, xRes=10, yRes=10, resampleAlg="cubicspline")
        out = {}
        for name, args in {"slope": ["slope"], "aspect": ["aspect", "-zero_for_flat"]}.items():
            subprocess.run(["gdaldem", *args, "-q", "-compute_edges", str(dem), str(Path(tmp) / f"{name}.tif")], check=True)
            out[name] = gdal.Open(str(Path(tmp) / f"{name}.tif")).ReadAsArray()[pad:-pad, pad:-pad]
        out["elevation"] = gdal.Open(str(dem)).ReadAsArray()[pad:-pad, pad:-pad]
    return out, [i["id"] for i in items]


def poly_mask(gt, w, h, wkt):
    mem = gdal.GetDriverByName("MEM").Create("", w, h, 1, gdal.GDT_Byte)
    mem.SetGeoTransform(gt)
    mem.SetProjection(wkt)
    ds = ogr.Open(str(POLY))
    gdal.RasterizeLayer(mem, [1], ds.GetLayer(0), burn_values=[1])
    return mem.GetRasterBand(1).ReadAsArray().astype(bool)


def load_masks(files):
    """Pass 1: per-scene clear mask (common to all bands), offset and sun geometry."""
    meta = []
    for f in files:
        ds = gdal.Open(str(f))
        md = ds.GetMetadata()
        a = ds.ReadAsArray()
        dn, scl = a[:10].astype(np.int32), a[10]
        off = int(md["boa_offset"])
        refl_ok = np.all((dn > 0) & (dn + off > 0) & (dn + off <= 10000), axis=0)
        ok = np.isin(scl, (4, 5, 6)) & ~dilate(~np.isin(scl, (4, 5, 6)), CLOUD_BUFFER) & refl_ok
        meta.append((f, ok, off, float(md["sun_zenith"]), float(md["sun_azimuth"])))
    return meta


def band_stack(meta, b):
    st = np.full((len(meta),) + meta[0][1].shape, np.nan, np.float32)
    for i, (f, ok, off, _, _) in enumerate(meta):
        ds = gdal.Open(str(f))  # keep the dataset alive while the band is read
        v = (ds.GetRasterBand(b + 1).ReadAsArray().astype(np.float32) + off) / 1e4
        st[i] = np.where(ok, v, np.nan)
    return st


if __name__ == "__main__":
    files = sorted(f for f in CLIPS.glob("*.tif") if ".part" not in f.name
                   and START <= gdal.Info(str(f), format="json")["metadata"][""]["datetime"][:10] <= END)
    ref = gdal.Open(str(files[0]))
    gt, wkt, w, h = ref.GetGeoTransform(), ref.GetProjection(), ref.RasterXSize, ref.RasterYSize
    meta = load_masks(files)
    n = np.sum([m[1] for m in meta], axis=0)
    topo, dem_ids = dem_on_grid(gt, w, h, wkt)
    cosis = [cos_incidence(topo["slope"], topo["aspect"], sz, az) for _, _, _, sz, az in meta]
    with np.errstate(all="ignore"):
        illum = np.nanmedian(np.stack([np.where(m[1], c, np.nan) for m, c in zip(meta, cosis)]), axis=0)
        red_raw, nir_raw = np.nanmedian(band_stack(meta, 2), 0), np.nanmedian(band_stack(meta, 3), 0)
    ndvi_raw = (nir_raw - red_raw) / (nir_raw + red_raw)
    strata = np.digitize(ndvi_raw, np.nanpercentile(ndvi_raw, [33.3, 66.7]))

    med, raw = {}, {}
    for b, name in enumerate(NAMES):
        st = band_stack(meta, b)
        with np.errstate(all="ignore"):
            raw[name] = np.nanmedian(st, 0)
        for i, (_, ok, _, _, _) in enumerate(meta):
            st[i] = se_correct(st[i], ok, cosis[i], strata)
        with np.errstate(all="ignore"):
            med[name] = np.nanmedian(st, 0)
        del st

    B, G, R, N = med["blue"], med["green"], med["red"], med["nir"]
    with np.errstate(all="ignore"):
        idx = {
            "NDVI": (N - R) / (N + R),
            "EVI": 2.5 * (N - R) / (N + 6 * R - 7.5 * B + 1),
            "SAVI": 1.5 * (N - R) / (N + R + 0.5),
            "NDMI": (med["nir08"] - med["swir1"]) / (med["nir08"] + med["swir1"]),
            "NBR": (med["nir08"] - med["swir2"]) / (med["nir08"] + med["swir2"]),
            "NDRE": (med["nir08"] - med["re1"]) / (med["nir08"] + med["re1"]),
            "CIre": med["re3"] / med["re1"] - 1,
            "MSI": med["swir1"] / med["nir08"],
        }
    asp = np.deg2rad(topo["aspect"])
    inside = poly_mask(gt, w, h, wkt)
    layers = med | idx | {
        "tex_nir": local_std(np.nan_to_num(N, nan=float(np.nanmedian(N)))),
        "elevation": topo["elevation"], "slope": topo["slope"],
        "northness": np.cos(asp) * (topo["slope"] > 0), "eastness": np.sin(asp) * (topo["slope"] > 0),
        "illum": illum, "n_clear": n.astype(np.float32), "in_poly": inside.astype(np.float32)}

    ds = gdal.GetDriverByName("GTiff").Create(str(OUT), w, h, len(layers), gdal.GDT_Float32,
                                              ["COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES"])
    ds.SetGeoTransform(gt)
    ds.SetProjection(wkt)
    for i, (k, a) in enumerate(layers.items(), 1):
        band = ds.GetRasterBand(i)
        band.WriteArray(np.asarray(a, np.float32))
        band.SetDescription(k)
        band.SetNoDataValue(np.nan)
    ds.SetMetadata({"scenes": str(len(files)), "period": f"{START}/{END}", "dem": ",".join(dem_ids),
                    "composite": "per-pixel median of clear Sentinel-2 L2A (SCL 4/5/6), statistical-empirical "
                                 "topographic correction"})
    ds = None

    print(f"{len(files)} scenes {START}..{END} -> {OUT.name} ({w}x{h} px at 10 m, {len(layers)} bands)")
    print(f"n_clear inside polygon: min {n[inside].min()}, median {np.median(n[inside]):.0f}, max {n[inside].max()}; "
          f"0 obs: {(n[inside] == 0).sum()}")
    for s in range(3):
        ok = (strata == s) & ~np.isnan(illum)
        print(f"NDVI stratum {s}: corr(band, cos i) raw -> corrected: " + "  ".join(
            f"{k} {np.corrcoef(raw[k][ok], illum[ok])[0, 1]:+.2f}->{np.corrcoef(med[k][ok], illum[ok])[0, 1]:+.2f}"
            for k in ["green", "red", "nir", "re2", "swir1"]))
    for k in ["NDVI", "NDRE", "tex_nir", "elevation"]:
        v = layers[k][inside]
        print(f"{k:>9}: p5 {np.nanpercentile(v, 5):.3f}  median {np.nanmedian(v):.3f}  p95 {np.nanpercentile(v, 95):.3f}  "
              f"NaN {int(np.isnan(v).sum())}")
