# Data-readiness note (Phase 1)

## What was demonstrated
`python -m floodintel scenes` and `python -m floodintel sample` (outputs in `outputs/inventory/` and `outputs/figures/phase1_samples.png`) show the following.
- **Discovery**: 215 Sentinel-1/2 scenes were found programmatically for the AOI. The 2024 dry reference (Feb–Apr) has 34 S1 and 99 S2 scenes. The event window (25 May – 30 Sep) has 53 S1 and 29 S2 scenes under 40% cloud.
- **Opening and georeferencing**:
  - S1 (pre and event), S2 NDWI, Copernicus DEM, JRC occurrence and WorldCover were loaded onto one common grid (EPSG:32646, 100 m for the sample) with identical bounds.
  - A GFS 72 h precipitation forecast (issued 1 Jul 2024 00Z) was read from its GRIB message.
  - With the free accounts, an IMERG Late half-hour (3 Jul 2024 00:00Z), a SMAP L3 soil-moisture pass (2 Jul 2024 PM) and a GloFAS v4 control forecast (issued 1 Jul 2024, +24/48/72 h) were downloaded and subset to the AOI (`outputs/figures/phase1_samples_accounts.png`).
  - Every layer's CRS, shape, bounds, value range and no-data fraction is recorded in `samples.json`.
- **Sanity checks** (GloFAS peak forecast discharge ≈74,000 m³/s on the Brahmaputra main stem; SMAP 0.41–0.57 m³/m³, near saturation in the monsoon):
  - The floodplain sits at 28–80 m in the DEM, with hills up to 2,285 m at the box edges.
  - JRC occurrence and WorldCover both trace the Brahmaputra channel.
  - S1 VV ranges from about −23 to +25 dB, as expected for water, cropland and urban/layover.
  - GFS forecast 30–246 mm over 72 h at the start of the July wave.

## Gaps and limitations (and how they are handled)
| Gap | Impact | Handling |
|---|---|---|
| Single-satellite Sentinel-1 in 2024 (S1B lost Dec 2021). Orbit 41 revisits every 12 days. | The 5 Jul national peak falls between orbit-41 passes (29 Jun, 11 Jul). | Use all 4 orbits for the label time series (36 dates). Report the rising limb (29 Jun), near-peak west of the box (4 Jul, orbit 114) and recession (11 Jul) separately. State that peak extent is undersampled. |
| Partial AOI coverage per pass (31–95%) | Mosaicking different dates would mix flood states. | Change detection only within the same relative orbit (same geometry), never across orbits. Cells not imaged on a date are no-data, never "dry". |
| Monsoon clouds over Sentinel-2 | No cloud-free optical image during the July peak. | S2 is used only as complementary evidence on partly clear dates (25 May pre-wave; 26–31 Jul, 16 Aug), with the SCL cloud mask. |
| No authoritative georeferenced flood polygons for 2024 (no Copernicus EMS activation found for Assam 2024) | Detection accuracy cannot be scored against an official raster. | Stratified random points labelled visually (protocol released), giving precision, recall, F1 and IoU, plus a visual comparison with the NRSC NDEM maps and ASDMA district reports. |
| JRC permanent water ends in 2020; the Brahmaputra migrates | Some "new" water may be channel shifts. | Also treat water present in the 2024 dry-season S1 median as permanent or seasonal (pre-event water), not flood. |
| GloFAS forecast archive starts 26 Jul 2023 | No river forecasts for earlier years. | Train on Aug–Sep 2023 and the 2025 monsoon; test on 2024. |
| Coarse meteorological data (GFS 28 km, IMERG 11 km, SMAP 9 km) vs S1 at 20 m | Rainfall cannot resolve individual fields or villages. | Predict on a ~1 km grid. Rainfall features are attached to every cell inside their native pixel, and coarse resolution is stated in all outputs. Terrain and permanent-water features supply the fine-scale contrast. |
| GloFAS daily time step | 6 h and 12 h horizons have no native river value. | Use the forecast for the day containing the valid time, documented as such. |
| IMERG Late latency (~14 h) | Using IMERG for a half-hour less than 14 h before issue time would leak information that was not yet available. | Each IMERG value gets `available_at = observation_end + 14 h`; the leakage test asserts `available_at <= issue_time`. |
| SMAP swath gaps | Over the AOI some days have no valid pass (30 Jun, 1 Jul 2024); a good pass arrives every 2–3 days. | Use the most recent valid value before the issue time and its age as a feature. |
| GloFAS dataset schema changed (v4.0 / v5.0, IFS / AIFS forcing) | Requests with old parameter names return no data. | Pin `version_4_0` + `ecmwf_ifs` control forecast, which is available for 2023–2025, so train and test years use one consistent model version. |
| Earthdata login endpoint times out intermittently | Downloads fail randomly. | Login and search retry up to 4 times with back-off (`fetch.earthdata_files`). |
| DEM is a surface model (trees, buildings) | Height-above-river is biased in villages and forest. | Used only as a relative feature. Slope masking is restricted to the hills at the box edges. |

## Access steps for account-based data
1. **NASA Earthdata** (IMERG, SMAP): register at https://urs.earthdata.nasa.gov. Then run `earthaccess.login(persist=True)` once; it stores credentials in `~/.netrc`, outside this repo.
2. **ECMWF EWDS** (GloFAS):
   - register at https://ewds.climate.copernicus.eu and accept the GloFAS dataset licence;
   - put `url: https://ewds.climate.copernicus.eu/api` and `key: <your key>` in `~/.cdsapirc`.
   - Requests queue on the server and can take hours.

No credentials are stored in this repository (`.gitignore` excludes `.netrc` and `.cdsapirc`).
