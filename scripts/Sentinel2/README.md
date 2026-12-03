# Sentinel-2 random-forest pipeline, Python and R

The pipeline maps vegetation **strata** (BA, AR, PA, PC) at 10 m in the RNSC Pueblo Viejo study area. It has two
implementations, one in Python (scikit-learn) and one in R (ranger through tidymodels), that are built to be compared
on equal terms. A **species** stage uses the same scripts (`species` argument) but needs field labels, and none exist
yet. Results, decisions and risks are in `docs/Sentinel2/HANDOFF-sentinel2-rf-estratos.md`.

## Stages and scripts

| Stage | Python | R |
|---|---|---|
| 1 Ingestion: STAC search, scene screening, 10 m clips | `download_s2_l2a.py` | shared |
| 2–4 BOA offset, SCL cloud mask, median composite, topographic correction, indices, texture, DEM | `build_features_s2.py` | shared |
| 5 Sampling and labels | `sample_points_s2.py` (photo), `../Campo/design_field_plots.py` (field) | shared |
| 5–6 Training table, predictor-redundancy check | `02_extraccion_features.py` | `02_extraccion_features.R` |
| 7–8 Nested spatial-CV tuning, out-of-fold predictions, final model | `03_entrenamiento.py` | `03_entrenamiento.R` |
| 9 Validation metrics, baseline, learning curve, calibration | `04_validacion.py` | `04_validacion.R` |
| 10–11 Map, class probabilities, area of applicability, areas | `05_prediccion.py` | `05_prediccion.R` (+ EPSG:9377 deliverables, k-means types) |
| 12 Figures; Python-vs-R comparison | `06_reporte.py` | `06_reporte.R`; `docs/Sentinel2/REPORT-rf-template.qmd` |

Stages 1–5 exist once on purpose. The comparison has to hold the predictors fixed. Two composites built
independently would compare two versions of the feature engineering, not two random-forest implementations.

## Install

```bash
uv venv --system-site-packages .venv          # needs the system GDAL Python bindings (osgeo)
uv pip install --python .venv/bin/python -r scripts/Sentinel2/requirements.txt
Rscript scripts/Sentinel2/requirements.R
```

## Run (from any directory; R finds the root through `.here`)

```bash
T=stratum   # or species, once field plots carry dom_sp1 (species needs the stratum map of the same language)
for s in 02_extraccion_features 03_entrenamiento 04_validacion 05_prediccion 06_reporte; do
  Rscript scripts/Sentinel2/$s.R $T
done
for s in 02_extraccion_features 03_entrenamiento 04_validacion 05_prediccion 06_reporte; do
  .venv/bin/python scripts/Sentinel2/$s.py $T
done
quarto render docs/Sentinel2/REPORT-rf-template.qmd -P target:$T
```

- Run R first, because `06_reporte.py` compares against the R outputs.
- On 8 cores the stratum target takes about 2 min in R and 4 min in Python.
- Both are deterministic for a fixed seed and thread count.

## Layout

```
scripts/Sentinel2/
  config.yaml                 shared settings: paths, predictors, classes, folds, grid, seed
  common.py / common.R        config, output folders, metric definitions (identical in both)
  0[2-6]_*.py / 0[2-6]_*.R    pipeline stages
  requirements.txt / .R
data/Sentinel2/results/
  py/<target>/  R/<target>/   training.csv oof.csv tuning.csv importance.csv metrics.csv confusion.csv
                              calibration.csv learning_curve.csv map.tif areas.csv fig_*.png
                              model.joblib (py) | model.rds, estratos_9377.tif, tipos_9377.tif, tipos_resumen.csv (R)
  comparison_<target>.csv     Python vs R
```

`map.tif` is on the native grid (EPSG:32617, 10 m, same geotransform as the feature stack). Its bands are:

| Band | Content |
|---|---|
| `class` | 1..K in config order |
| `prob_max` | Probability of the predicted class |
| `prob_<class>` | Probability of each class |
| `DI` | Dissimilarity index |
| `AOA` | 1 = inside the area of applicability |

## Variable dictionary (the 19 predictors in `config.yaml`)

All reflectances are the per-pixel median of clear Sentinel-2 L2A observations from 2022–2026. Each is
(DN + BOA offset) / 10000, after the statistical-empirical topographic correction, unitless, 0–1.

| Name | Definition | Native resolution | Mainly separates |
|---|---|---|---|
| blue, green, red | B02, B03, B04 | 10 m | pigments, bare soil, built-up (PC) |
| re1, re2 | B05, B06 red edge (bilinear to 10 m) | 20 m | chlorophyll and canopy structure (BA vs AR vs PA) |
| nir | B08 | 10 m | leaf area, canopy scattering |
| nir08 | B8A narrow NIR | 20 m | same as nir; partner band of NDMI, NBR and NDRE |
| swir1, swir2 | B11, B12 | 20 m | water content, dry grass, litter (PA, PC) |
| NDVI | (nir − red)/(nir + red) | 10 m | green biomass |
| EVI | 2.5(nir − red)/(nir + 6 red − 7.5 blue + 1) | 10 m | green biomass without NDVI saturation in dense forest |
| NDMI | (nir08 − swir1)/(nir08 + swir1) | 20 m | canopy water (forest vs páramo) |
| NBR | (nir08 − swir2)/(nir08 + swir2) | 20 m | woody vs herbaceous, burns |
| NDRE | (nir08 − re1)/(nir08 + re1) | 20 m | chlorophyll in dense canopies |
| tex_nir | SD of 10 m nir in a 5 × 5 window (50 m) | 10 m | canopy roughness, edges |
| elevation | Copernicus DEM GLO-30, cubic spline to 10 m (m) | 30 m | altitudinal belts (forest line, páramo) |
| slope | degrees | 30 m | terrain, land use |
| northness, eastness | cos(aspect), sin(aspect); 0 on flat ground | 30 m | exposure (sun, wind, fog) |

**In the stack but excluded:**
- **Near-duplicates.** re3 (B07), SAVI, CIre and MSI have \|Spearman\| ≥ 0.995 with a kept variable. MSI is an exact
  monotone transform of NDMI.
- **Not predictors.** `illum` is used for the correction; `n_clear` and `in_poly` are QA and mask layers.
- **Not used.** B01 and B09 are 60 m atmospheric bands.

## Python vs R: what is equal and what is not

**Equal by construction (`06_reporte.py` stops if not):**
- The training table: ids, labels, blocks, folds, and predictor values to 1e-9.
- Class order.
- Metric definitions: Python's `metrics()` on R's out-of-fold predictions reproduces R's `metrics.csv` to 1e-12.

**Also shared:**
- The tuning grid and the tie-breaking rule. Ties go to the larger min_n, then the smaller mtry.
- The calibration bins.

**Different by implementation (reported in `comparison_<target>.csv`, expected and not a bug):**

| Aspect | scikit-learn | ranger / tidymodels |
|---|---|---|
| Random streams | numpy PCG64 | ranger's C++ generator and R's Mersenne-Twister. The trees differ, so expect OA within about ±0.02. |
| Bootstrap and node size | Bootstrap as sample weights; `min_samples_split` counts distinct rows | In-bag duplicates count toward `min.node.size`, so the same min_n gives slightly different trees. |
| Probabilities | `predict_proba`: mean leaf class frequency | `probability = TRUE` (set by parsnip): same definition. Class = argmax, first class wins ties. |
| Selected hyperparameters | The accuracy surface over the grid is flat, so the best cell can differ | Same, so it can differ between languages and between folds |
| Permutation importance | `permutation_importance` on the held-out fold | Hand loop with the same definition. Not ranger's out-of-bag importance. |
| Learning curve | Subsamples every fold to the training size of the first fold | Uses a share of each fold's own training set |
| Logistic baseline | L2 with C = 1, intercept not penalized, K coefficient sets | nnet with decay = 0.5, reference class, intercept penalized. Approximately the same model. |
| Bootstrap intervals | numpy RNG | R RNG. The Monte Carlo error at 2000 replicates is about ±0.005. |
| Minority classes | No class weights, oversampling or SMOTE | Same as scikit-learn (see the handoff for why) |
| EPSG:9377 deliverables, k-means types | — | R only, because `design_field_plots.py` reads them |

## Not included, and when to add it

| Not included | Reason | Add it when |
|---|---|---|
| rasterio, rioxarray, xarray, geopandas, seaborn | GDAL, already used by every script here, does the same work | an institution requires them |
| caret, randomForest, raster, pROC, sf | tidymodels, ranger and terra cover them; AUC is the Mann–Whitney statistic; raster is superseded by terra | never |
| Optuna or random search over continuous ranges | 15 grid cells already show a flat surface | the grid is no longer flat |
| SHAP | Permutation importance answers the question at this n | a per-pixel explanation is needed |
| GLCM, phenology metrics, climate, soil, distance layers | See the predictor rationale in the handoff | a specific confusion calls for them |
