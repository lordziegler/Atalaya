"""Digitize the RNSC "Pueblo Viejo" perimeter from Map 3 of Navas Rubio, Ceron Solarte & Ceron Rengifo
(2008, Tendencias IX(1), U. Narino) and write data/Poligono/RNSC_PuebloViejo/RNSC_PuebloViejo_MAGNA9377.shp (EPSG:9377).

Method (context: docs/Poligono/HANDOFF-poligono-RNSC-Pueblo-Viejo.md):
1. Mask the fill colours of microcuencas A-J; a morphological closing bridges internal lines and labels.
2. Cut the mask along the thick perimeter line that crosses lobe A (vertex 16 -> top of lobe J). The strip
   of lobe A south of that line is outside the drawn reserve perimeter: with the cut, lobe A matches the
   map's area table (34.29 ha) like the other lobes; without it, lobe A is +24 %.
3. Polygonize, keep the part that contains lobe F, drop holes.
4. Buffer outward to the perimeter-line centre (bisection: area = mean of the line's inner/outer-edge
   areas), then simplify by 0.5 px to remove pixel stair-steps.
5. Georeference with the verified geotransform (EPSG:21896), reproject with ogr2ogr (PROJ picks
   "Bogota 1975 to WGS 84 (9)", region VII), write attributes.

usage: python3 digitize_pueblo_viejo.py
"""
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr, osr
from PIL import Image, ImageDraw

gdal.UseExceptions()
ogr.UseExceptions()

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs/Poligono/fuentes/UNarino2008_PuebloViejo_Mapa3_red_hidrica_p12.png"
OUT_SHP = ROOT / "data/Poligono/RNSC_PuebloViejo/RNSC_PuebloViejo_MAGNA9377.shp"

# Upper-left / lower-right corners of the PNG in EPSG:21896 (grid verified at 16 intersections)
ULX, ULY, LRX, LRY = 919449.40, 609070.14, 923251.51, 603490.95
MAP_ROWS = 1005    # rows below this hold the area table and legend
CLOSE_R = 3        # px; bridges internal boundary lines, streams, contours and labels
SIMPL_PX = 0.5     # px; Douglas-Peucker tolerance
SEED = (432, 447)  # (col, row) inside lobe F
FILLS = {
    "A": (63, 127, 0), "B": (124, 165, 0), "C": (0, 255, 127), "D": (255, 0, 63),
    "E": (124, 82, 165), "F": (255, 255, 127), "G": (255, 191, 0), "H": (165, 103, 82),
    "I": (223, 127, 255), "J": (255, 0, 191),
}
TABLE_HA = {"A": 34.2896, "B": 63.9448, "C": 78.9890, "D": 30.7276, "E": 15.2660,
            "F": 172.9099, "G": 62.1649, "H": 100.5089, "I": 16.6018, "J": 5.6397}  # map 3 table

img = np.asarray(Image.open(SRC).convert("RGB"))
H, W, _ = img.shape
PX, PY = (LRX - ULX) / W, (ULY - LRY) / H
PXM = (PX + PY) / 2
GT = (ULX, PX, 0.0, ULY, 0.0, -PY)


def colour_mask(rgb):
    m = np.all(img == np.array(rgb, dtype=np.uint8), axis=2)
    m[MAP_ROWS:] = False
    return m


def disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return [(a, b) for a, b in zip(y.ravel(), x.ravel()) if a * a + b * b <= r * r]


def morph(m, offs, op):
    """Binary dilation (op='or') or erosion (op='and') with the given offsets."""
    p = max(max(abs(a), abs(b)) for a, b in offs)
    mp = np.pad(m, p, constant_values=False)
    out = np.zeros_like(m) if op == "or" else np.ones_like(m)
    for dy, dx in offs:
        s = mp[p + dy:p + dy + m.shape[0], p + dx:p + dx + m.shape[1]]
        out = out | s if op == "or" else out & s
    return out


def close(m, r):
    return morph(morph(m, disk(r), "or"), disk(r), "and")


def polygonize(mask):
    ds = gdal.GetDriverByName("MEM").Create("", W, H, 1, gdal.GDT_Byte)
    ds.SetGeoTransform(GT)
    ds.GetRasterBand(1).WriteArray(mask.astype(np.uint8))
    vds = ogr.GetDriverByName("Memory").CreateDataSource("")
    lyr = vds.CreateLayer("p", geom_type=ogr.wkbPolygon)
    lyr.CreateField(ogr.FieldDefn("v", ogr.OFTInteger))
    gdal.Polygonize(ds.GetRasterBand(1), ds.GetRasterBand(1), lyr, 0, [], callback=None)
    return sorted((f.GetGeometryRef().Clone() for f in lyr if f.GetField("v") == 1), key=lambda g: -g.GetArea())


def rasterize(geom):
    ds = gdal.GetDriverByName("MEM").Create("", W, H, 1, gdal.GDT_Byte)
    ds.SetGeoTransform(GT)
    vds = ogr.GetDriverByName("Memory").CreateDataSource("")
    lyr = vds.CreateLayer("k", geom_type=ogr.wkbPolygon)
    f = ogr.Feature(lyr.GetLayerDefn())
    f.SetGeometry(geom)
    lyr.CreateFeature(f)
    gdal.RasterizeLayer(ds, [1], lyr, burn_values=[1])
    return ds.GetRasterBand(1).ReadAsArray().astype(bool)


def seed_part(mask):
    """Exterior ring of the connected part that contains the lobe-F seed."""
    seed = ogr.Geometry(ogr.wkbPoint)
    seed.AddPoint(ULX + (SEED[0] + .5) * PX, ULY - (SEED[1] + .5) * PY)
    for p in polygonize(mask):
        if p.Contains(seed):
            out = ogr.Geometry(ogr.wkbPolygon)
            out.AddGeometry(p.GetGeometryRef(0).Clone())
            return out
    raise RuntimeError("seed point is not inside any part")


def cut_line(lobe_a, lobe_j, thick):
    """Pixel polyline of the thick perimeter line inside lobe A (A fill above and below it)."""
    above = np.zeros_like(lobe_a)
    below = np.zeros_like(lobe_a)
    for d in range(1, 7):
        above |= np.roll(lobe_a, d, axis=0)
        below |= np.roll(lobe_a, -d, axis=0)
    bar = thick & above & below
    bar[:, 370:] = False  # edges of lobes I and J
    ys, xs = np.nonzero(bar)
    cols = [(x, float(np.median(ys[xs == x]))) for x in range(xs.min(), xs.max() + 1) if (xs == x).any()]
    cy = np.array([c for _, c in cols])
    roll = np.array([np.median(cy[max(0, i - 7):i + 8]) for i in range(len(cy))])
    pts = [(x + .5, c + .5) for (x, c), r in zip(cols, roll) if abs(c - r) <= 4]  # drops label "A"
    (x0, y0), (x1, y1) = pts[0], pts[min(5, len(pts) - 1)]
    n = np.hypot(x0 - x1, y0 - y1)
    pts.insert(0, (x0 + 15 * (x0 - x1) / n, y0 + 15 * (y0 - y1) / n))  # past vertex 16 into the exterior
    jy, jx = np.nonzero(lobe_j)
    jtop = (float(np.median(jx[jy == jy.min()])) + .5, jy.min() + .5)
    return pts + [jtop, (jtop[0], jtop[1] + 4)]  # line turns south and meets the top of lobe J


def build():
    """Return (polygon in EPSG:21896 coordinates, lobe masks, barrier mask)."""
    lobes = {k: colour_mask(v) for k, v in FILLS.items()}
    fill = np.logical_or.reduce(list(lobes.values()))
    black = np.all(img == 0, axis=2)
    black[MAP_ROWS:] = False
    sq = [(0, 0), (0, 1), (1, 0), (1, 1)]
    thick = morph(morph(black, sq, "and"), [(-a, -b) for a, b in sq], "or")  # lines >= 2 px wide

    bar_img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(bar_img).line(cut_line(lobes["A"], lobes["J"], thick), fill=255, width=2)
    barrier = np.asarray(bar_img) > 0

    inner = seed_part(close(fill, CLOSE_R) & ~barrier)
    kept = rasterize(inner)
    line_px = (black | barrier) & morph(kept, disk(4), "or") & ~kept
    grown = kept.copy()
    for _ in range(4):
        grown |= morph(grown, disk(1), "or") & line_px
    outer = seed_part(close(grown, 1))
    target = (inner.GetArea() + outer.GetArea()) / 2

    def make(d):
        return inner.Buffer(d, 8).SimplifyPreserveTopology(SIMPL_PX * PXM)

    lo, hi = 0.0, 3 * PXM
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if make(mid).GetArea() < target else (lo, mid)
    geom = make((lo + hi) / 2)
    print(f"inner {inner.GetArea()/1e4:.2f} ha | line outer edge {outer.GetArea()/1e4:.2f} ha | "
          f"buffer {(lo+hi)/2:.2f} m | final {geom.GetArea()/1e4:.2f} ha (planar 21896), "
          f"{geom.GetGeometryRef(0).GetPointCount()} vertices")
    return geom, lobes, barrier


def write_shp(geom):
    s21896 = osr.SpatialReference()
    s21896.ImportFromEPSG(21896)
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "pv_21896.gpkg", Path(tmp) / "pv_9377.gpkg"
        ds = ogr.GetDriverByName("GPKG").CreateDataSource(str(src))
        lyr = ds.CreateLayer("pv", s21896, ogr.wkbPolygon)
        f = ogr.Feature(lyr.GetLayerDefn())
        f.SetGeometry(geom)
        lyr.CreateFeature(f)
        ds = None
        subprocess.run(["ogr2ogr", "-f", "GPKG", str(dst), str(src), "-t_srs", "EPSG:9377", "-nln", "pv"], check=True)
        ds = ogr.Open(str(dst))
        lyr = ds.GetLayer(0)
        srs = lyr.GetSpatialRef().Clone()
        feat = lyr.GetNextFeature()
        g = feat.GetGeometryRef().Clone()
        ds = None
    g.AssignSpatialReference(srs)
    area_ha = round(g.GeodesicArea() / 1e4, 2)

    drv = ogr.GetDriverByName("ESRI Shapefile")
    if OUT_SHP.exists():
        drv.DeleteDataSource(str(OUT_SHP))
    ds = drv.CreateDataSource(str(OUT_SHP))
    lyr = ds.CreateLayer(OUT_SHP.stem, srs, ogr.wkbPolygon, options=["ENCODING=UTF-8"])
    attrs = [
        ("nombre", ogr.OFTString, 40, 0, "Pueblo Viejo"),
        ("categoria", ogr.OFTString, 60, 0, "Reserva Natural de la Sociedad Civil"),
        ("estado", ogr.OFTString, 40, 0, "CANCELADA (Res. 323/2023)"),
        ("res_reg", ogr.OFTString, 40, 0, "Res. 207 de 2003-08-22 (PNN)"),
        ("fmi", ogr.OFTString, 12, 0, "254-18640"),
        ("area_ha", ogr.OFTReal, 10, 2, area_ha),
        ("area_res", ogr.OFTInteger, 6, 0, 275),
        ("fuente", ogr.OFTString, 80, 0, "U. Narino 2008, Mapa 3, georef. EPSG:21896"),
        ("escala", ogr.OFTString, 30, 0, "~1:25,000 (4.5 m/px)"),
        ("nota", ogr.OFTString, 160, 0, "Perimeter as drawn on Map 3 (thick line; excludes the lobe-A strip "
                                        "south of it). Study-area boundary, not the legal RNSC boundary"),
    ]
    for name, typ, width, prec, _ in attrs:
        fd = ogr.FieldDefn(name, typ)
        fd.SetWidth(width)
        fd.SetPrecision(prec)
        lyr.CreateField(fd)
    f = ogr.Feature(lyr.GetLayerDefn())
    for name, *_, value in attrs:
        f.SetField(name, value)
    f.SetGeometry(g)
    lyr.CreateFeature(f)
    ds = None
    print(f"wrote {OUT_SHP} | geodesic area {area_ha} ha")


if __name__ == "__main__":
    polygon, _, _ = build()
    write_shp(polygon)
