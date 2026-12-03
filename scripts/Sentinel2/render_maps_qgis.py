"""Render the README figures with QGIS (print layouts exported to PNG).

Run with the system Python that ships PyQGIS:  QT_QPA_PLATFORM=offscreen python3 scripts/Sentinel2/render_maps_qgis.py
inputs : data/Sentinel2/results/R/stratum/strata_9377.tif (band 1 stratum, band 2 probability of the predicted class),
         data/Sentinel2/features_2022_2026.tif (true-colour composite), the reserve polygon
outputs: assets/strata_map.png, assets/composite_confidence.png
Colours follow 06_report.*: Okabe-Ito for strata, viridis for probabilities.
"""
from pathlib import Path

import numpy as np
from osgeo import gdal
from qgis.core import (Qgis, QgsApplication, QgsColorRampShader, QgsContrastEnhancement, QgsCoordinateReferenceSystem,
                       QgsFillSymbol, QgsLayoutExporter, QgsLayoutItemLegend, QgsLayoutItemMap,
                       QgsLayoutItemScaleBar, QgsLayoutPoint, QgsLayoutSize, QgsLegendStyle, QgsMapLayerLegendUtils,
                       QgsMultiBandColorRenderer, QgsPalettedRasterRenderer, QgsPrintLayout, QgsProject,
                       QgsRasterLayer, QgsRasterShader, QgsSingleBandPseudoColorRenderer, QgsStyle, QgsUnitTypes,
                       QgsVectorLayer)
from qgis.PyQt.QtGui import QColor, QFont

gdal.UseExceptions()
gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")  # no .aux.xml statistics written next to the inputs

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets"
STRATA = ROOT / "data/Sentinel2/results/R/stratum/strata_9377.tif"
FEATURES = ROOT / "data/Sentinel2/features_2022_2026.tif"
POLY = ROOT / "data/Polygon/RNSC_PuebloViejo/RNSC_PuebloViejo_MAGNA9377.shp"
CLASSES = [(1, "#009E73", "High-Andean forest (BA)"), (2, "#E69F00", "Shrubland / subpáramo (AR)"),
           (3, "#F0E442", "Páramo (PA)"), (4, "#CC79A7", "Pasture / crops (PC)")]
BUFFER_M = 250
DPI = 200
FONT, FONT_PT = "Noto Sans", 9

qgs = QgsApplication([], False)
qgs.initQgis()
project = QgsProject.instance()
project.setCrs(QgsCoordinateReferenceSystem("EPSG:9377"))


def raster(path, name):
    lyr = QgsRasterLayer(str(path), name)
    assert lyr.isValid(), path
    return lyr


def reserve():
    lyr = QgsVectorLayer(str(POLY), "Reserve boundary (study area)", "ogr")
    assert lyr.isValid(), POLY
    lyr.renderer().setSymbol(QgsFillSymbol.createSimple(
        {"style": "no", "outline_color": "black", "outline_width": "0.5", "outline_width_unit": "MM"}))
    return lyr


def strata():
    lyr = raster(STRATA, "Vegetation stratum")
    lyr.setRenderer(QgsPalettedRasterRenderer(
        lyr.dataProvider(), 1, [QgsPalettedRasterRenderer.Class(v, QColor(c), lab) for v, c, lab in CLASSES]))
    return lyr


def confidence():
    lyr = raster(STRATA, "Probability of the|predicted class")
    ramp = QgsStyle.defaultStyle().colorRamp("Viridis")
    fn = QgsColorRampShader(0.25, 1.0, ramp)
    fn.classifyColorRamp(5)
    shader = QgsRasterShader()
    shader.setRasterShaderFunction(fn)
    lyr.setRenderer(QgsSingleBandPseudoColorRenderer(lyr.dataProvider(), 2, shader))
    return lyr


def true_colour():
    lyr = raster(FEATURES, "Sentinel-2 median composite 2022–2026")
    ds = gdal.Open(str(FEATURES))
    names = [ds.GetRasterBand(i + 1).GetDescription() for i in range(ds.RasterCount)]
    idx = [names.index(b) + 1 for b in ("red", "green", "blue")]
    r = QgsMultiBandColorRenderer(lyr.dataProvider(), *idx)
    for band, setter in zip(idx, (r.setRedContrastEnhancement, r.setGreenContrastEnhancement,
                                  r.setBlueContrastEnhancement)):
        a = ds.GetRasterBand(band).ReadAsArray()
        lo, hi = np.nanpercentile(a, [2, 98])
        ce = QgsContrastEnhancement(lyr.dataProvider().dataType(band))
        ce.setContrastEnhancementAlgorithm(QgsContrastEnhancement.ContrastEnhancementAlgorithm.StretchToMinimumMaximum)
        ce.setMinimumValue(float(lo))
        ce.setMaximumValue(float(hi))
        setter(ce)
    lyr.setRenderer(r)
    return lyr


def add_map(layout, layers, extent, x, y, w, h):
    m = QgsLayoutItemMap(layout)
    m.attemptMove(QgsLayoutPoint(x, y, QgsUnitTypes.LayoutMillimeters))
    m.attemptResize(QgsLayoutSize(w, h, QgsUnitTypes.LayoutMillimeters))
    m.setCrs(project.crs())
    m.setLayers(layers)
    m.setExtent(extent)
    m.setFrameEnabled(True)
    layout.addLayoutItem(m)
    return m


def add_legend(layout, m, layers, x, y):
    leg = QgsLayoutItemLegend(layout)
    leg.setLinkedMap(m)
    leg.setSyncMode(Qgis.LegendSyncMode.Manual)
    leg.setWrapString("|")
    root = leg.model().rootGroup()
    root.clear()
    for lyr in layers:
        node = root.addLayer(lyr)
        if isinstance(lyr, QgsRasterLayer):  # drop the "Band n: name" line QGIS puts first
            QgsMapLayerLegendUtils.setLegendNodeOrder(node, list(range(1, len(leg.model().layerLegendNodes(node)))))
            leg.model().refreshLayerLegend(node)
    leg.setTitle("")
    for st in (QgsLegendStyle.Style.Title, QgsLegendStyle.Style.Group, QgsLegendStyle.Style.Subgroup,
               QgsLegendStyle.Style.SymbolLabel):
        style = leg.style(st)
        tf = style.textFormat()
        tf.setFont(QFont(FONT))
        tf.setSize(FONT_PT + (1 if st == QgsLegendStyle.Style.Subgroup else 0))
        style.setTextFormat(tf)
        leg.setStyle(st, style)
    leg.attemptMove(QgsLayoutPoint(x, y, QgsUnitTypes.LayoutMillimeters))
    layout.addLayoutItem(leg)
    return leg


def add_scalebar(layout, m, x, y):
    sb = QgsLayoutItemScaleBar(layout)
    sb.setStyle("Single Box")
    sb.setLinkedMap(m)
    sb.applyDefaultSize(QgsUnitTypes.DistanceKilometers)
    sb.setNumberOfSegments(2)
    sb.setNumberOfSegmentsLeft(0)
    sb.setUnitsPerSegment(0.5)
    sb.setUnitLabel("km")
    tf = sb.textFormat()
    tf.setFont(QFont(FONT))
    tf.setSize(FONT_PT)
    sb.setTextFormat(tf)
    sb.attemptMove(QgsLayoutPoint(x, y, QgsUnitTypes.LayoutMillimeters))
    layout.addLayoutItem(sb)


def export(layout, w, h, name):
    layout.pageCollection().page(0).setPageSize(QgsLayoutSize(w, h, QgsUnitTypes.LayoutMillimeters))
    settings = QgsLayoutExporter.ImageExportSettings()
    settings.dpi = DPI
    res = QgsLayoutExporter(layout).exportToImage(str(OUT / name), settings)
    assert res == QgsLayoutExporter.ExportResult.Success, (name, res)
    print("wrote", OUT / name)


OUT.mkdir(exist_ok=True)
poly, strat, conf, rgb = reserve(), strata(), confidence(), true_colour()
for lyr in (rgb, strat, conf, poly):
    project.addMapLayer(lyr, False)
extent = poly.extent().buffered(BUFFER_M)
ratio = extent.height() / extent.width()

# Figure 1: strata map with legend and scale bar
layout = QgsPrintLayout(project)
layout.initializeDefaults()
mw = 120
m = add_map(layout, [poly, strat], extent, 5, 5, mw, mw * ratio)
add_legend(layout, m, [strat, poly], mw + 9, 5)
add_scalebar(layout, m, mw + 10, 5 + mw * ratio - 12)
export(layout, mw + 68, mw * ratio + 10, "strata_map.png")

# Figure 2: true-colour composite next to the probability of the predicted class
layout = QgsPrintLayout(project)
layout.initializeDefaults()
mw = 90
m1 = add_map(layout, [poly, rgb], extent, 5, 5, mw, mw * ratio)
m2 = add_map(layout, [poly, conf], extent, mw + 10, 5, mw, mw * ratio)
add_legend(layout, m2, [conf], 2 * mw + 14, 5)
add_scalebar(layout, m1, 2 * mw + 15, 5 + mw * ratio - 12)
export(layout, 2 * mw + 48, mw * ratio + 10, "composite_confidence.png")

qgs.exitQgis()
