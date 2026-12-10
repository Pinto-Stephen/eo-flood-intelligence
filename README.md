# EO Flood Intelligence: Assam (Brahmaputra) flood detection and 72 h flood-likelihood prototype

An open-data prototype for central Assam, India (Barpeta, Nalbari, Morigaon, Nagaon). It does two things:
1. detects flood inundation from **Sentinel-1 SAR** (with Sentinel-2 as complementary evidence);
2. estimates **flood likelihood 6–72 h ahead** from rainfall observations and forecasts, river-discharge forecasts, soil moisture and terrain.

> Predictions are experimental research outputs. They are **not** official flood warnings or operational forecasts.

## Setup
```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on Linux/macOS
pip install -r requirements.txt
pip install -e .
```

## Run
```bash
python -m floodintel scenes   # list Sentinel-1/2 scenes for the AOI -> outputs/inventory/scenes.csv
python -m floodintel sample   # load + georeference a sample of every dataset -> outputs/inventory/samples.json, outputs/figures/phase1_samples*.png
                              # (IMERG/SMAP/GloFAS need free Earthdata + EWDS logins, see docs/data_readiness.md; skipped without them)
python -m floodintel detect   # Phase 2: Sentinel-1 flood maps for the configured events -> outputs/detection/
python -m floodintel validate # Phase 2: same events vs independent Sentinel-2 water maps -> outputs/evaluation/
python -m floodintel sensitivity  # flood skill vs change threshold -> outputs/evaluation/sensitivity_drop_db.csv
python -m floodintel glofas   # GloFAS forecasts for the 2023-2025 monsoons (queued at ECMWF; slow)
pytest                        # unit checks
```

## Documentation
| Phase | Document |
|---|---|
| 1 Study area and data | [`docs/study_area_event.md`](docs/study_area_event.md), [`docs/data_inventory.md`](docs/data_inventory.md), [`docs/data_readiness.md`](docs/data_readiness.md) |
| 2 Flood detection | [`docs/phase2_detection.md`](docs/phase2_detection.md) |

## Repository layout
| Path | Contents |
|---|---|
| `config.yaml` | AOI, dates, horizons, paths |
| `src/floodintel/` | pipeline code (CLI: `python -m floodintel <step>`) |
| `docs/` | data inventory, readiness note, report |
| `outputs/` | small result files (tables, figures, vector layers) |
| `data/` | local cache (git-ignored) |

## License
Code: MIT (see `LICENSE`). Data remain under their providers' licences; see `docs/data_inventory.md`.
