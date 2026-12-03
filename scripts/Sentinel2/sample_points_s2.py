"""Draw the 10 m photo-interpretation sample and render image chips for labelling.

Design: stratified random sample of Sentinel-2 pixels over the feature window, strata = NDVI quintiles,
equal allocation (N_PER per quintile) -> self-weighting. Points closer than MIN_GAP px (Chebyshev) are rejected.
Each chip shows ESRI World Imagery (~0.6 m) over CHIP_PX x CHIP_PX Sentinel-2 pixels with the sampled 10 m pixel
outlined. Label = dominant cover (> 50 %) inside the outlined pixel (written to labels.csv by hand).

usage: python3 sample_points_s2.py
outputs: data/Sentinel2/training/points.csv, data/Sentinel2/training/sheets/sheet_XX.png,
         data/Sentinel2/training/esri_32617.tif (reference imagery, also useful in QGIS)
"""
import csv
from pathlib import Path

import numpy as np
from osgeo import gdal
from PIL import Image, ImageDraw

gdal.UseExceptions()
ROOT = Path(__file__).resolve().parents[2]
FEAT = ROOT / "data/Sentinel2/features_2022_2026.tif"
OUT = ROOT / "data/Sentinel2/training"
SEED, N_PER, MIN_GAP = 20261125, 60, 3
CHIP_PX, SCALE, COLS, ROWS = 8, 0.625, 5, 4  # chip = 8x8 S2 px (80 m); imagery 0.625 m -> 16 px per S2 px
ESRI = """<GDAL_WMS><Service name="TMS"><ServerUrl>https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${z}/${y}/${x}</ServerUrl></Service>
<DataWindow><UpperLeftX>-20037508.34</UpperLeftX><UpperLeftY>20037508.34</UpperLeftY><LowerRightX>20037508.34</LowerRightX><LowerRightY>-20037508.34</LowerRightY><TileLevel>18</TileLevel><TileCountX>1</TileCountX><TileCountY>1</TileCountY><YOrigin>top</YOrigin></DataWindow>
<Projection>EPSG:3857</Projection><BlockSizeX>256</BlockSizeX><BlockSizeY>256</BlockSizeY><BandsCount>3</BandsCount><MaxConnections>4</MaxConnections><UserAgent>gis-qa-client/1.0</UserAgent></GDAL_WMS>"""


def sample(ndvi):
    rng = np.random.default_rng(SEED)
    q = np.digitize(ndvi, np.nanpercentile(ndvi, [20, 40, 60, 80]))
    h, w = ndvi.shape
    half = CHIP_PX // 2
    taken = np.zeros_like(ndvi, bool)
    pts = []
    for s in range(5):
        cand = np.flatnonzero(q.ravel() == s)
        rng.shuffle(cand)
        n = 0
        for c in cand:
            r, k = divmod(int(c), w)
            if r < half or k < half or r >= h - half or k >= w - half:
                continue
            if taken[max(0, r - MIN_GAP):r + MIN_GAP + 1, max(0, k - MIN_GAP):k + MIN_GAP + 1].any():
                continue
            taken[r, k] = True
            pts.append((len(pts) + 1, r, k, s))
            n += 1
            if n == N_PER:
                break
    return pts


if __name__ == "__main__":
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    ds = gdal.Open(str(FEAT))
    gt, wkt = ds.GetGeoTransform(), ds.GetProjection()
    names = [ds.GetRasterBand(i + 1).GetDescription() for i in range(ds.RasterCount)]
    ndvi = ds.GetRasterBand(names.index("NDVI") + 1).ReadAsArray()
    inpoly = ds.GetRasterBand(names.index("in_poly") + 1).ReadAsArray()
    pts = sample(ndvi)

    with open(OUT / "points.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["id", "row", "col", "x_32617", "y_32617", "ndvi_quintile", "in_poly"])
        for i, r, k, s in pts:
            wr.writerow([i, r, k, round(gt[0] + (k + .5) * gt[1], 1), round(gt[3] + (r + .5) * gt[5], 1), s + 1,
                         int(inpoly[r, k])])

    img_path = OUT / "esri_32617.tif"
    if not img_path.exists():
        xml = OUT / "esri.xml"
        xml.write_text(ESRI)
        te = (gt[0], gt[3] + ds.RasterYSize * gt[5], gt[0] + ds.RasterXSize * gt[1], gt[3])
        gdal.Warp(str(img_path), str(xml), dstSRS=wkt, outputBounds=te, xRes=SCALE, yRes=SCALE,
                  resampleAlg="bilinear", creationOptions=["COMPRESS=JPEG", "PHOTOMETRIC=YCBCR", "TILED=YES"])
        xml.unlink()
    img = gdal.Open(str(img_path)).ReadAsArray().transpose(1, 2, 0)

    c = round(10 / SCALE)  # imagery px per S2 px (16)
    size = CHIP_PX * c
    half = CHIP_PX // 2
    per = COLS * ROWS
    for sh in range(0, len(pts), per):
        sheet = Image.new("RGB", (COLS * (size + 6), ROWS * (size + 22)), "white")
        d = ImageDraw.Draw(sheet)
        for j, (i, r, k, _) in enumerate(pts[sh:sh + per]):
            y0, x0 = (r - half) * c, (k - half) * c  # outlined pixel at chip offsets [half*c, half*c + c)
            ox, oy = (j % COLS) * (size + 6), (j // COLS) * (size + 22)
            sheet.paste(Image.fromarray(img[y0:y0 + size, x0:x0 + size]), (ox, oy + 18))
            a = half * c
            d.rectangle([ox + a, oy + 18 + a, ox + a + c, oy + 18 + a + c], outline=(255, 0, 0), width=2)
            d.text((ox + 2, oy + 2), f"#{i}", fill=(0, 0, 0))
        sheet.resize((sheet.width * 3 // 2, sheet.height * 3 // 2), Image.LANCZOS).save(
            OUT / "sheets" / f"sheet_{sh // per + 1:02d}.png")
    print(f"{len(pts)} points ({sum(1 for p in pts if inpoly[p[1], p[2]])} inside polygon); "
          f"{-(-len(pts) // per)} sheets in {OUT / 'sheets'}")
