# Polygons (EPSG:9377 MAGNA-SIRGAS 2018 / Origen-Nacional, ESRI Shapefile, UTF-8)

| Folder | Layer | Content | Area (geodesic) | Source | Produced by |
|---|---|---|---|---|---|
| `Mallama/` | `Mallama_MAGNA9377.shp` | Municipal boundary of Mallama (Piedrancha), Nariño, DANE 52435 | 56,648.73 ha | IGAC Nariño.shp 2019 (WGS84), reprojected to EPSG:9377 | existing file (2026-11-19) |
| `RNSC_PuebloViejo/` | `RNSC_PuebloViejo_MAGNA9377.shp` | Perimeter of the former RNSC "Pueblo Viejo" (cancelled, Res. 323/2023) as drawn on Map 3 of U. Nariño (2008). It is a study-area boundary, not the legal boundary. | 579.68 ha | `docs/Poligono/fuentes/` | `scripts/Poligono/digitize_pueblo_viejo.py` (tests: `test_pueblo_viejo.py`) |

The method, the acceptance tests and the open items for the legal boundary are in `docs/Poligono/HANDOFF-poligono-RNSC-Pueblo-Viejo.md`.
