"""Acceptance tests for data/Poligono/RNSC_PuebloViejo/RNSC_PuebloViejo_MAGNA9377.shp.

Tests 1-6 follow docs/Poligono/HANDOFF-poligono-RNSC-Pueblo-Viejo.md section 5; A-C are extra checks.
Test 7 (satellite position check) is visual and is documented in the handoff, not automated here.
usage: python3 test_pueblo_viejo.py   (exit code 1 if any test fails)
"""
import subprocess
from pathlib import Path

from osgeo import gdal, ogr, osr

import digitize_pueblo_viejo as D

gdal.UseExceptions()
ogr.UseExceptions()

SHP = D.OUT_SHP
LYR = SHP.stem
MALLAMA = D.ROOT / "data/Poligono/Mallama/Mallama_MAGNA9377.shp"
AZUFRAL = D.ROOT / "docs/Poligono/fuentes/RUNAP_PNR_Volcan_Azufral_Chaitan_ap615.geojson"
results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def srs(epsg):
    s = osr.SpatialReference()
    s.ImportFromEPSG(epsg)
    s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return s


def load(path):
    ds = ogr.Open(str(path))
    lyr = ds.GetLayer(0)
    geoms = [f.GetGeometryRef().Clone() for f in lyr]
    g = geoms[0]
    for x in geoms[1:]:
        g = g.Union(x)
    g.AssignSpatialReference(lyr.GetSpatialRef())
    return g, lyr.GetFeatureCount()


def sql(q):
    out = subprocess.run(["ogrinfo", "-q", "-geom=NO", "-dialect", "sqlite", str(SHP), "-sql", q],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip().splitlines()[-1].split("=")[-1])


def to(g, epsg):
    g = g.Clone()
    g.TransformTo(srs(epsg))
    return g


pv, n = load(SHP)
pv.AssignSpatialReference(srs(9377))
pv21896 = to(pv, 21896)

# 1. valid, single part
valid = sql(f"SELECT ST_IsValid(geometry) FROM {LYR}")
parts = sql(f"SELECT ST_NumGeometries(geometry) FROM {LYR}")
check("1 valid single part", valid == 1 and parts == 1 and n == 1, f"features={n} valid={valid:.0f} parts={parts:.0f}")

# 2. geodesic area (handoff command)
a = sql(f"SELECT ST_Area(ST_Transform(geometry,4326),1)/1e4 FROM {LYR}")
planar = pv.GetArea() / 1e4
check("2 geodesic area 581.44 ha +-2%", abs(a / 581.4365 - 1) <= 0.02,
      f"{a:.2f} ha ({100*(a/581.4365-1):+.2f}%); planar 9377 {planar:.2f} ha ({100*(planar/a-1):+.2f}%)")

# 3. extent in EPSG:21896
e = pv21896.GetEnvelope()
dev = [round(x - r) for x, r in zip(e, (919819, 923150, 604706, 608561))]
check("3 extent EPSG:21896 +-30 m", all(abs(d) <= 30 for d in dev),
      f"E {e[0]:.0f}-{e[1]:.0f} N {e[2]:.0f}-{e[3]:.0f}; dev (Emin,Emax,Nmin,Nmax) = {dev} m")

# 4. inside Mallama (report the sliver, do not clip)
mal, _ = load(MALLAMA)
outside = pv.Difference(mal)
out_m2 = 0.0 if outside.IsEmpty() else outside.GetArea()
check("4 >=99.9% inside Mallama", 1 - out_m2 / pv.GetArea() >= 0.999,
      f"outside {out_m2:.0f} m2 ({100*out_m2/pv.GetArea():.3f}%, planar 9377)")

# 5. no overlap with PNR Volcan Azufral Chaitan
az, _ = load(AZUFRAL)
az = to(az, 9377)
check("5 no overlap PNR Azufral", not pv.Intersects(az), f"distance {pv.Distance(az)/1000:.2f} km")

# 6. CRS + code page
epsg = subprocess.run(["gdalsrsinfo", "-e", str(SHP)], capture_output=True, text=True).stdout
cpg = SHP.with_suffix(".cpg").read_text().strip()
check("6 CRS EPSG:9377, cpg UTF-8", "EPSG:9377" in epsg and cpg == "UTF-8", f"cpg={cpg!r}")

# A. text extremes, U. Narino p. 5, read on the Bogota 1975 datum (EPSG:4218). The S extreme excludes
#    lobe J (Lagunetas) in the text, so S is reported, not asserted.
def dms(d, m, s):
    return d + m / 60 + s / 3600


g = to(pv, 4218).GetEnvelope()
txt = (-dms(77, 48, 3.3), -dms(77, 46, 17.2), dms(1, 1, 39.8), dms(1, 3, 33.7))
dm = [round((x - t) * 110_600) for x, t in zip(g, txt)]
check("A text extremes W/E/N <= 80 m", all(abs(d) <= 80 for i, d in enumerate(dm) if i != 2),
      f"W {dm[0]:+d}  E {dm[1]:+d}  N {dm[3]:+d} m; S {dm[2]:+d} m (lobe J, not asserted)")

# B. numbered vertices 1-16 lie on the boundary (pixel positions read on the perimeter line, +-2 px)
VERTS = {1: (358, 966), 2: (536, 636), 3: (543, 597), 4: (623, 494), 5: (818, 360), 6: (765, 276),
         7: (646, 210), 8: (620, 148), 9: (570, 108), 10: (408, 216), 11: (410, 263), 12: (249, 301),
         13: (300, 406), 14: (236, 491), 15: (103, 466), 16: (98, 757)}
ring = pv21896.Boundary()
dist = []
for k, (c, r) in VERTS.items():
    p = ogr.Geometry(ogr.wkbPoint)
    p.AddPoint(D.ULX + (c + .5) * D.PX, D.ULY - (r + .5) * D.PY)
    dist.append((round(p.Distance(ring), 1), k))
dist.sort(reverse=True)
check("B vertices 1-16 within 20 m of boundary", dist[0][0] <= 20, f"worst {dist[:3]} (m, vertex)")

# C. per-lobe fill area inside the polygon vs the map table. Every lobe loses ~half of its internal
#    lines, so all are a few % low; lobe A at +24 % would mean the lobe-A strip was not cut off.
_, lobes, barrier = D.build()
rows = []
for k, m in lobes.items():
    a_k = sum(p.Intersection(pv21896).GetArea() for p in D.polygonize(D.close(m, D.CLOSE_R) & ~barrier)) / 1e4
    rows.append((k, round(100 * (a_k / D.TABLE_HA[k] - 1), 1)))
check("C lobe areas vs map table within 12 %", all(abs(d) <= 12 for _, d in rows), f"diff % {rows}")

print(f"\n{sum(results)}/{len(results)} passed")
raise SystemExit(0 if all(results) else 1)
