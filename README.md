# Atalaya

Remote-sensing groundwork for a forest inventory of the former Reserva Natural de la Sociedad Civil Pueblo Viejo
(Mallama, Nariño, Colombia). The goal is a map of what grows where before anyone walks the plots, and a sampling
design that can later test that map against the ground.

![Vegetation strata at 10 m with the reserve boundary](assets/strata_map.png)

## What is here

- **Study area** (`data/Polygon/`). The reserve outline, 579.7 ha, digitised from Map 3 of Navas Rubio et al. (2008).
  Treat it as a study-area boundary, not a legal one: the registration was cancelled in 2023 and I have not found
  a cadastral boundary.
- **Vegetation strata** (`scripts/Sentinel2/`, `data/Sentinel2/`). A 10 m random-forest classification of
  high-Andean forest (BA), shrubland/subpáramo (AR), páramo (PA) and pasture/crops (PC); the codes are Spanish
  acronyms, kept because labels, models and field files already use them. Predictors come from a 2022–2026 median
  composite of Sentinel-2 L2A (topographically corrected bands, spectral indices, NIR texture) plus terrain from the
  Copernicus DEM. The model is written twice, in Python (scikit-learn) and R (ranger via tidymodels), on the same
  training table, so the two implementations can be compared directly.
- **Field design** (`scripts/Field/`, `data/Field/`). Validation, training and inventory plot locations, as
  GeoPackage and GPX. They were drawn on an earlier version of the strata map, so re-run
  `scripts/Field/design_field_plots.py` before going to the field.

## Where it stands

The labels are photo-interpretation of ~0.6 m imagery, not field observations, so the accuracy below measures
agreement with that interpretation. With 5-fold spatial-block cross-validation (600 m blocks, n = 252), overall
accuracy is 0.81 in both languages (95 % block-bootstrap CI 0.75–0.86 in R, 0.76–0.87 in Python). Shrubland is
poorly separated: producer's accuracy 0.32, and inside the reserve a mean probability of 0.48 for pixels mapped as
shrubland against 0.84 for forest and 0.89 for páramo (R model; Python is within 0.01). There is no species model
yet; it depends on the inventory plots.

![Sentinel-2 true-colour composite and probability of the predicted class](assets/composite_confidence.png)

*Left: Sentinel-2 median composite, 2022–2026. Right: probability of the predicted class; with four classes it
cannot fall below 0.25. Both figures are rendered in QGIS by `scripts/Sentinel2/render_maps_qgis.py`.*

## Using the model

The trained models and the feature stack are in the repository, so mapping needs no download:

```bash
git clone https://github.com/lordziegler/Atalaya.git && cd Atalaya
uv venv --python-preference only-system --system-site-packages .venv   # GDAL bindings are in the system Python
uv pip install --python .venv/bin/python -r scripts/Sentinel2/requirements.txt

# Predict the strata map: class, probabilities, dissimilarity index and area of applicability
.venv/bin/python scripts/Sentinel2/05_predict.py stratum

# Query a point (lon, lat): class 1-4 (BA, AR, PA, PC), max probability, one per class, DI, AOA
gdallocationinfo -wgs84 -valonly data/Sentinel2/results/py/stratum/map.tif -77.780 1.043

# Retrain from the labels and rebuild metrics, map and figures
for s in 02_extract_features 03_train 04_validate 05_predict 06_report; do
  .venv/bin/python scripts/Sentinel2/$s.py stratum
done
```

The R version runs the same stages (`Rscript scripts/Sentinel2/<stage>.R stratum`, after
`Rscript scripts/Sentinel2/requirements.R`). Rebuilding the feature stack itself means downloading the scenes
(~610 MB) with `download_s2_l2a.py` and running `build_features_s2.py`. `scripts/Sentinel2/README.md` covers the
details and the differences between the two implementations.

Not in the repository: the scene clips, the Esri World Imagery mosaic and chip sheets used for labelling (rebuilt by
`sample_points_s2.py`), working notes, superseded runs, and the source documents for the polygon. Without those
documents `scripts/Polygon/` will not run, although its output is included.

## Data

Contains modified Copernicus Sentinel data (2022–2026) and Copernicus DEM GLO-30, both accessed through Microsoft
Planetary Computer.

Navas Rubio, L. R., Cerón Solarte, B. & Cerón Rengifo, P. (2008). Caracterización físico-biótica y antrópica de
la Reserva Natural Pueblo Viejo, municipio de Mallama, departamento de Nariño. Parte I. *Tendencias* IX(1).
Universidad de Nariño. Dialnet 2791641.
