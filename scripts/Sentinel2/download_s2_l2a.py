"""Download Sentinel-2 L2A clips over the RNSC Pueblo Viejo polygon at 10 m.

Source: Microsoft Planetary Computer STAC, collection "sentinel-2-l2a", MGRS tile 17NRB (EPSG:32617), 2022-2026.
For every scene the SCL window (20 m) is read first and the clear fraction *inside the polygon* is computed
(SCL 4 vegetation, 5 not vegetated, 6 water = clear). Scenes with >= MIN_CLEAR are clipped on the native 10 m
grid: 10 m bands as-is, 20 m bands bilinear to 10 m, SCL nearest to 10 m. One uint16 GeoTIFF per scene.
Reflectance = (DN + offset) / 10000, offset = -1000 for processing baseline >= 04.00, else 0 (stored as metadata).

usage: python3 download_s2_l2a.py
outputs: data/Sentinel2/scenes.csv, data/Sentinel2/clips/<scene_id>.tif
"""
import csv
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()
gdal.SetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
gdal.SetConfigOption("GDAL_HTTP_MAX_RETRY", "5")
gdal.SetConfigOption("GDAL_HTTP_RETRY_DELAY", "2")

ROOT = Path(__file__).resolve().parents[2]
POLY = ROOT / "data/Poligono/RNSC_PuebloViejo/RNSC_PuebloViejo_MAGNA9377.shp"
OUT = ROOT / "data/Sentinel2"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
UA = {"User-Agent": "gis-qa-client/1.0", "Content-Type": "application/json"}
EPSG, TILE = 32617, "17NRB"
BUFFER_M = 300
MIN_CLEAR = 0.05
B10 = ["B02", "B03", "B04", "B08"]
B20 = ["B05", "B06", "B07", "B8A", "B11", "B12"]
BANDS = B10 + B20 + ["SCL"]


def http_json(url, body=None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def search():
    body = {"collections": ["sentinel-2-l2a"], "bbox": [-77.799, 1.021, -77.768, 1.057],
            "query": {"s2:mgrs_tile": {"eq": TILE}}, "datetime": "2022-01-01/2026-12-31", "limit": 250}
    items, page = [], http_json(STAC, body)
    while True:
        items += page["features"]
        nxt = next((l for l in page.get("links", []) if l["rel"] == "next"), None)
        if not nxt:
            return sorted(items, key=lambda i: i["properties"]["datetime"])
        page = http_json(nxt["href"], nxt.get("body"))


def grid():
    """Window snapped to multiples of 60 m (keeps 10/20/60 m pixel edges aligned) + polygon masks at 10 and 20 m."""
    ds = ogr.Open(str(POLY))
    lyr = ds.GetLayer(0)
    feat = lyr.GetNextFeature()
    g = feat.GetGeometryRef().Clone()
    t = osr.SpatialReference()
    t.ImportFromEPSG(EPSG)
    t.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    g.AssignSpatialReference(lyr.GetSpatialRef())
    g.TransformTo(t)
    x0, x1, y0, y1 = g.GetEnvelope()
    win = (np.floor((x0 - BUFFER_M) / 60) * 60, np.ceil((y1 + BUFFER_M) / 60) * 60,
           np.ceil((x1 + BUFFER_M) / 60) * 60, np.floor((y0 - BUFFER_M) / 60) * 60)
    masks = {}
    for res in (10, 20):
        w, h = int((win[2] - win[0]) / res), int((win[1] - win[3]) / res)
        mem = gdal.GetDriverByName("MEM").Create("", w, h, 1, gdal.GDT_Byte)
        mem.SetGeoTransform((win[0], res, 0, win[1], 0, -res))
        mem.SetProjection(t.ExportToWkt())
        vds = ogr.GetDriverByName("Memory").CreateDataSource("")
        vl = vds.CreateLayer("p", t, ogr.wkbPolygon)
        f = ogr.Feature(vl.GetLayerDefn())
        f.SetGeometry(g)
        vl.CreateFeature(f)
        gdal.RasterizeLayer(mem, [1], vl, burn_values=[1])
        masks[res] = mem.GetRasterBand(1).ReadAsArray().astype(bool)
    return win, masks, t.ExportToWkt()


def read(href, token, win, res=None, alg="nearest"):
    opts = dict(format="MEM", projWin=list(win))
    if res:
        opts |= dict(xRes=res, yRes=res, resampleAlg=alg)
    ds = gdal.Translate("", f"/vsicurl/{href}?{token}", **opts)  # keep ds alive while reading
    return ds.GetRasterBand(1).ReadAsArray(), ds.GetGeoTransform()


def scl_clear(item, token, win, mask20):
    try:
        scl, gt = read(item["assets"]["SCL"]["href"], token, win)
        assert gt[0] == win[0] and gt[3] == win[1] and gt[1] == 20, f"grid misaligned {gt}"
        return float(np.isin(scl, (4, 5, 6))[mask20].mean()), ""
    except Exception as e:  # recorded in scenes.csv
        return float("nan"), str(e)[:120]


def offset(item):
    pb = item["properties"].get("s2:processing_baseline", "00.00")
    return -1000 if float(pb) >= 4.0 else 0


def download(item, token, win, wkt):
    out = OUT / "clips" / f"{item['id']}.tif"
    if out.exists():
        return out
    arrs = []
    for b in BANDS:
        href = item["assets"][b]["href"]
        if b in B10:
            a, gt = read(href, token, win)
            assert gt[1] == 10 and gt[0] == win[0] and gt[3] == win[1], f"{b} grid {gt}"
        else:
            a, _ = read(href, token, win, 10, "nearest" if b == "SCL" else "bilinear")
        arrs.append(a)
    h, w = arrs[0].shape
    assert all(a.shape == (h, w) for a in arrs), [a.shape for a in arrs]
    tmp = out.with_suffix(".part.tif")
    ds = gdal.GetDriverByName("GTiff").Create(str(tmp), w, h, len(BANDS), gdal.GDT_UInt16, ["COMPRESS=DEFLATE"])
    ds.SetGeoTransform((win[0], 10, 0, win[1], 0, -10))
    ds.SetProjection(wkt)
    for i, (b, a) in enumerate(zip(BANDS, arrs), 1):
        ds.GetRasterBand(i).WriteArray(a)
        ds.GetRasterBand(i).SetDescription(b)
    p = item["properties"]
    ds.SetMetadata({"scene_id": item["id"], "datetime": p["datetime"], "platform": p["platform"],
                    "processing_baseline": p.get("s2:processing_baseline", ""), "boa_offset": str(offset(item)),
                    "sun_zenith": str(p["s2:mean_solar_zenith"]), "sun_azimuth": str(p["s2:mean_solar_azimuth"])})
    ds = None
    tmp.rename(out)  # only complete clips get the final name
    return out


if __name__ == "__main__":
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    items = search()
    token = http_json(TOKEN_URL)["token"]
    win, masks, wkt = grid()
    print(f"{len(items)} scenes | 10 m window {masks[10].shape[1]}x{masks[10].shape[0]} px | "
          f"polygon {masks[10].sum()} px ({masks[10].sum() * 100 / 1e4:.1f} ha)", flush=True)
    with ThreadPoolExecutor(8) as ex:
        stats = list(ex.map(lambda it: scl_clear(it, token, win, masks[20]), items))
    keep = [it for it, (c, _) in zip(items, stats) if c >= MIN_CLEAR]
    print(f"{len(keep)} scenes with >= {MIN_CLEAR:.0%} of the polygon clear; downloading", flush=True)
    failed = []

    def safe_download(it):
        try:
            download(it, token, win, wkt)
        except Exception as e:
            failed.append((it["id"], str(e)[:120]))

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(safe_download, keep))
    fail_ids = dict(failed)
    with open(OUT / "scenes.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["scene_id", "datetime", "platform", "processing_baseline", "scene_cloud_cover",
                     "poly_clear_frac", "downloaded", "error"])
        for it, (c, err) in zip(items, stats):
            p = it["properties"]
            ok = c >= MIN_CLEAR and it["id"] not in fail_ids
            wr.writerow([it["id"], p["datetime"], p["platform"], p.get("s2:processing_baseline"), p["eo:cloud_cover"],
                         round(c, 4), ok, err or fail_ids.get(it["id"], "")])
    print(f"downloaded {len(keep) - len(failed)} scenes; SCL read errors {sum(1 for _, e in stats if e)}; "
          f"download failures {len(failed)}")
