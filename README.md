# EO Flood Intelligence: Assam (Brahmaputra) flood detection and 72 h flood-likelihood prototype

An open-data prototype for central Assam, India (Barpeta, Nalbari, Morigaon, Nagaon). It does two things:
1. detects flood inundation from **Sentinel-1 SAR** (with Sentinel-2 as complementary evidence);
2. estimates **flood likelihood 6–72 h ahead** from rainfall observations and forecasts, river-discharge forecasts, soil moisture and terrain.

> Predictions are experimental research outputs. They are **not** official flood warnings or operational forecasts.

## At a glance
| | |
|---|---|
| **Technical report** | [`docs/report/report.pdf`](docs/report/report.pdf) (20 pages) |
| **Interactive map** | `outputs/demo/flood_map.html`: download and open in a browser. OBSERVED (Sentinel-1) and PREDICTED (experimental, "issued → valid") layers are kept separate |
| **Notebook** | [`notebooks/demo.ipynb`](notebooks/demo.ipynb): all four phases from the committed results; runs offline in seconds |
| **Demo video** | `demo_video.mp4` at the top of the submission ZIP (7 min: narrated walk-through, then the code running); kept out of git for size |
| **Spec coverage** | [`docs/requirements_coverage.md`](docs/requirements_coverage.md): every deliverable mapped to a file |

Results (2024 monsoon held out; trained on 2023 and 2025):
- **Detection:** 1,833 km² of new flooding on 11 Jul 2024. Against same-day Sentinel-2 (3 Sep 2023): precision 0.97, recall 0.64 for all water; flooded vegetation is the main miss.
- **Prediction:** PR-AUC 0.61–0.66 from +6 h to +72 h, against 0.48–0.53 for persistence (the strongest baseline) and 0.09 for no skill. The paired bootstrap interval of the gain excludes zero at every horizon.
- **New flooding:** among cells dry at the last satellite pass, the model ranks those that flood at about 7× chance. Persistence cannot do this.
- **No leakage:** every input is used only after it would have been available at the issue time (`tests/test_leakage.py`).

## Setup
```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on Linux/macOS
pip install -r requirements.txt
pip install -e .
python -m ipykernel install --user --name eo-flood-intel --display-name "Python (eo-flood-intel)"
```
The last line registers this environment as a Jupyter kernel. If PyCharm, VS Code or Jupyter reports a missing server or module
for the notebook, pick the kernel **Python (eo-flood-intel)** or the interpreter `.venv`.

## Run
```bash
python -m floodintel scenes   # list Sentinel-1/2 scenes for the AOI -> outputs/inventory/scenes.csv
python -m floodintel sample   # load + georeference a sample of every dataset -> outputs/inventory/samples.json, outputs/figures/phase1_samples*.png
                              # (IMERG/SMAP/GloFAS need free Earthdata + EWDS logins, see docs/data_readiness.md; skipped without them)
python -m floodintel detect   # Phase 2: Sentinel-1 flood maps for the configured events -> outputs/detection/
python -m floodintel validate # Phase 2: same events vs independent Sentinel-2 water maps -> outputs/evaluation/
python -m floodintel sensitivity  # flood skill vs change threshold -> outputs/evaluation/sensitivity_drop_db.csv
python -m floodintel glofas   # GloFAS forecasts for the 2023-2025 monsoons (queued at ECMWF; slow)
python -m floodintel labels   # Phase 3: Sentinel-1 detection on every 2023-2025 monsoon scene -> data/labels/labels.nc (960 m cells)
python -m floodintel met      # IMERG daily rain + SMAP soil moisture, AOI subsets streamed from Earthdata
python -m floodintel features # leakage-checked feature table for 6/12/24/48/72 h -> data/features/table.pkl
python -m floodintel train    # model + 3 baselines, 2024 hold-out metrics, figures, bootstrap CIs, exposure -> outputs/prediction/
python -m floodintel demo     # Phase 4: interactive map, OBSERVED and PREDICTED layers -> outputs/demo/flood_map.html
python -m floodintel video    # silent demo slides -> outputs/video/ (needs ffmpeg on PATH, or `pip install imageio-ffmpeg`)
pytest                        # unit checks
jupyter lab notebooks/demo.ipynb  # the demo notebook in the browser (Run All; uses this environment)
```

## Documentation
| Phase | Document |
|---|---|
| 1 Study area and data | [`docs/study_area_event.md`](docs/study_area_event.md), [`docs/data_inventory.md`](docs/data_inventory.md), [`docs/data_readiness.md`](docs/data_readiness.md) |
| 2 Flood detection | [`docs/phase2_detection.md`](docs/phase2_detection.md) |
| 3 Flood-likelihood prediction | [`docs/phase3_prediction.md`](docs/phase3_prediction.md) |
| 4 Demo and report | [`notebooks/demo.ipynb`](notebooks/demo.ipynb), `outputs/demo/flood_map.html`, [`docs/report/report.pdf`](docs/report/report.pdf) |
| Spec coverage | [`docs/requirements_coverage.md`](docs/requirements_coverage.md) |

## Repository layout
| Path | Contents |
|---|---|
| `config.yaml` | AOI, dates, horizons, paths |
| `src/floodintel/` | pipeline code (CLI: `python -m floodintel <step>`) |
| `docs/` | data inventory, readiness note, report |
| `outputs/` | small result files (tables, figures, vector layers) |
| `data/` | local cache (git-ignored) |

## Third-party libraries and licences
All are permissive open-source licences (no GPL). Versions are pinned in `requirements.txt`; licences were read from each installed package's metadata.

| Library | Version | Licence | Use |
|---|---|---|---|
| [numpy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | 2.5.5 | BSD-3-Clause | arrays |
| [pandas](https://github.com/pandas-dev/pandas/blob/main/LICENSE) | 3.1.2 | BSD-3-Clause | tables |
| [scipy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) | 1.18.1 | BSD-3-Clause | filters, distance transform |
| [xarray](https://github.com/pydata/xarray/blob/main/LICENSE) | 2026.12.0 | Apache-2.0 | labelled rasters |
| [rioxarray](https://github.com/corteva/rioxarray/blob/master/LICENSE) | 0.23.0 | Apache-2.0 | raster I/O, reprojection |
| [rasterio](https://github.com/rasterio/rasterio/blob/main/LICENSE.txt) | 1.5.2 | BSD-3-Clause | GeoTIFF / GRIB reading |
| [pyproj](https://github.com/pyproj4/pyproj/blob/main/LICENSE) | 3.8.0 | MIT | coordinate transforms |
| [geopandas](https://github.com/geopandas/geopandas/blob/main/LICENSE.txt) | 1.2.1 | BSD-3-Clause | flood polygons |
| [shapely](https://github.com/shapely/shapely/blob/main/LICENSE.txt) | 2.2.0 | BSD-3-Clause | geometry |
| [pystac-client](https://github.com/stac-utils/pystac-client/blob/main/LICENSE) | 0.9.1 | Apache-2.0 | STAC search |
| [planetary-computer](https://github.com/microsoft/planetary-computer-sdk-for-python/blob/main/LICENSE) | 1.0.0 | MIT | Planetary Computer URL signing |
| [odc-stac](https://github.com/opendatacube/odc-stac/blob/develop/LICENSE) | 0.5.3 | Apache-2.0 | load STAC items to xarray |
| [scikit-image](https://github.com/scikit-image/scikit-image/blob/main/LICENSE.txt) | 0.26.0 | BSD-3-Clause | small-object removal |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) | 1.10.0 | BSD-3-Clause | gradient boosting, metrics |
| [earthaccess](https://github.com/earthaccess-dev/earthaccess/blob/main/LICENSE.txt) | 1.0.0 | MIT | NASA Earthdata (IMERG, SMAP) |
| [cdsapi](https://github.com/ecmwf/cdsapi/blob/master/LICENSE.txt) | 0.7.7 | Apache-2.0 | GloFAS download (EWDS) |
| [h5py](https://github.com/h5py/h5py/blob/master/LICENSE) | 3.16.0 | BSD-3-Clause | HDF5 (IMERG, SMAP) |
| [netCDF4](https://github.com/Unidata/netcdf4-python/blob/master/LICENSE) | 1.7.5.1.post1 | MIT | NetCDF (GloFAS) |
| [folium](https://github.com/python-visualization/folium/blob/main/LICENSE.txt) | 1.0.0 | MIT | interactive map |
| [matplotlib](https://matplotlib.org/stable/project/license.html) | 3.11.2 | PSF-based (Matplotlib licence) | figures |
| [PyYAML](https://github.com/yaml/pyyaml/blob/main/LICENSE) | 6.0.4 | MIT | config |
| [requests](https://github.com/psf/requests/blob/main/LICENSE) | 2.34.2 | Apache-2.0 | HTTP (GFS byte ranges) |
| [pytest](https://github.com/pytest-dev/pytest/blob/main/LICENSE) | 9.2.0 | MIT | tests |
| [jupyter](https://github.com/jupyter/jupyter/blob/master/LICENSE) | 1.1.1 | BSD-3-Clause | notebook |

Map tiles in the demo: OpenStreetMap (ODbL) and Esri World Imagery (Esri terms of use), shown with attribution.

## License
Code: MIT (see `LICENSE`). Data remain under their providers' licences; see `docs/data_inventory.md`.
