# Atalaya

Remote-sensing groundwork for a forest inventory of the former Reserva Natural de la Sociedad Civil Pueblo Viejo
(Mallama, Nariño, Colombia). The goal is a map of what grows where before anyone walks the plots, and a sampling
design that can later test that map against the ground.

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
- **Field design** (`scripts/Field/`, `data/Field/`). Validation, training and inventory plot locations drawn from
  the strata map, as GeoPackage and GPX.

## Where it stands

The labels are photo-interpretation of ~0.6 m imagery, not field observations, so the accuracy below measures
agreement with that interpretation. With 5-fold spatial-block cross-validation (600 m blocks, n = 252), overall
accuracy is 0.81 in both languages (95 % block-bootstrap CI 0.75–0.86 in R, 0.76–0.87 in Python). Shrubland is
poorly separated (producer's accuracy 0.32). There is no species model yet; it depends on the inventory plots.

## Reproducing

```bash
uv venv --system-site-packages .venv   # needs the system GDAL Python bindings
uv pip install --python .venv/bin/python -r scripts/Sentinel2/requirements.txt
Rscript scripts/Sentinel2/requirements.R
.venv/bin/python scripts/Sentinel2/download_s2_l2a.py      # ~610 MB of scene clips
.venv/bin/python scripts/Sentinel2/build_features_s2.py
```

Stages 02–06 and the differences between the Python and R versions are described in `scripts/Sentinel2/README.md`.

Not in the repository: the scene clips, the Esri World Imagery mosaic and chip sheets used for labelling (rebuilt by
`sample_points_s2.py`), working notes, superseded runs, and the source documents for the polygon. Without those
documents `scripts/Polygon/` will not run, although its output is included.

## Data

Contains modified Copernicus Sentinel data (2022–2026) and Copernicus DEM GLO-30, both accessed through Microsoft
Planetary Computer.

Navas Rubio, L. R., Cerón Solarte, B. & Cerón Rengifo, P. (2008). Caracterización físico-biótica y antrópica de
la Reserva Natural Pueblo Viejo, municipio de Mallama, departamento de Nariño. Parte I. *Tendencias* IX(1).
Universidad de Nariño. Dialnet 2791641.
