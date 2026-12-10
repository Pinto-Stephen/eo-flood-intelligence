# Phase 3: Flood likelihood up to 72 hours

**Question answered:** given only what is known at an *issue time* I, how likely is each ~1 km cell to be flooded at the *valid time* V = I + h, for h = 6, 12, 24, 48 and 72 h?

The output is an **experimental likelihood (0–1) per cell**, not an official warning. It is not a depth, and it is not an extent beyond the 960 m cell.

Reproduce:

```
python -m floodintel labels    # targets from every monsoon Sentinel-1 scene
python -m floodintel met       # IMERG + SMAP
python -m floodintel glofas    # GloFAS forecasts
python -m floodintel features  # time-stamped feature table
python -m floodintel train      # model, baselines, 2024 scores
```

## 1. Targets: what "flooded" means

- Every Sentinel-1 scene of the 2023–2025 monsoons is classified with the Phase 2 detector at 60 m:
  - 2023: 26 Jul to 30 Sep, the GloFAS archive start;
  - 2024 and 2025: 1 Jun to 30 Sep.
- That gives **90 scenes**: 21 in 2023, 34 in 2024 and 35 in 2025, from 4 relative orbits.
- Each scene is aggregated to **960 m cells** (16 × 16 pixels).
  - **Target:** the flood fraction, meaning new water divided by the imaged, unmasked area.
  - **A cell is flooded** when that fraction is above **0.1**.
  - **Cells are left unlabelled** when less than half of them is imaged: swath edges and masked hills.
- **Label time** = the scene's acquisition time (about 12:00 UTC on ascending passes).

| Split | Monsoons | Scenes | Labelled cell-scenes | Flooded share |
|---|---|---|---|---|
| Train | 2023, 2025 | 56 | 664,526 | 7.1 % |
| Test (held out) | **2024** | 34 | 400,581 | 9.0 % |

Splitting by **year**, not by random rows, matters. Neighbouring cells and consecutive scenes are strongly correlated, so a random split would leak 2024 information into training and inflate every score.

## 2. Inputs and their availability times (leakage control)

For each label (valid time V) and horizon h, the issue time is **I = V − h**.

- Each input is stamped with the time it would really have been available to an operational system. Only inputs with `available_at <= I` are used.
- `check_no_leakage()` raises an error otherwise, inside the feature builder itself.
- `tests/test_leakage.py` tests the availability rules.
- Rainfall **observations** (IMERG) and rainfall **forecasts** (GFS) are separate features and are never mixed.

| Variable | Source | Native resolution | Kind | Available at (rule used) | Feature(s) |
|---|---|---|---|---|---|
| Observed rain | NASA GPM IMERG **Late** V07, daily | 0.1° | observation | day end + 24 h (Late latency is about 14 h; daily aggregation adds the rest) | `rain_obs_{1,3,7,14}d_mm` |
| Forecast rain | NOAA **GFS** 0.25°, APCP | 0.25° | forecast | cycle time + 5 h (latest 00/06/12/18 UTC run published at I) | `rain_fc_mm` (I → V), `gfs_lead_h` |
| River discharge forecast | Copernicus **GloFAS** v4 control forecast, 24 h mean discharge | 0.05° | forecast | issue day 00 UTC + 24 h | `discharge_fc` (max within ~25 km), `discharge_ratio` (÷ training-period median), `glofas_lead_h` |
| Soil moisture | NASA **SMAP** L3 Enhanced (SPL3SMP_E), AM/PM | 9 km | observation | overpass + 48 h | `soil_moisture` (latest valid), `soil_moisture_age_h` |
| Recent flooding | Sentinel-1 (Phase 2 detector) | 960 m (from 60 m) | observation | acquisition + 24 h | `prev_flood_frac`, `prev_flood_age_h`, `max_flood_frac_30d` |
| Terrain | Copernicus DEM GLO-30 | 30 m → 60 m | static | — | `elev_m`, `slope_deg`, `hand_m` (height above nearest water), `dist_water_km` |
| Surface water history | JRC Global Surface Water occurrence | 30 m | static | — | `jrc_occurrence` |
| Land cover | ESA WorldCover | 10 m | static | — | `frac_cropland`, `frac_builtup`, `frac_tree`, `frac_wetland` |
| Horizon | — | — | — | — | `horizon_h` |

Notes:
- **Coarse data stays coarse.** SMAP (9 km), GFS (0.25°, about 28 km) and GloFAS (0.05°) are sampled at each cell centre. They carry no detail at Sentinel scale, and neighbouring cells share their values.
- **All availability delays are conservative assumptions (unverified for each individual file).** Real latencies vary. Assuming longer delays only removes information, so it cannot cause leakage.
- **GloFAS leads are daily** (24, 48, 72 and 96 h). The lead covering V is used: the smallest daily lead at or after V − issue.
- **ERA5 is not used.** No reanalysis enters the model.

## 3. Model and baselines

- **Model:** scikit-learn `HistGradientBoostingClassifier`.
  - Histogram-based gradient-boosted trees: 300 iterations, learning rate 0.05, 31 leaves, L2 1.0. Not tuned on 2024.
  - One model covers all horizons, with `horizon_h` as an input. Missing inputs (NaN) are handled natively.
- **Decision threshold:** chosen to maximise F1 on *out-of-fold* training predictions. The model is trained on 2023 and predicts 2025, then the reverse. 2024 never influences any choice.
- **Baselines:** each gets its own threshold, chosen the same way on the training years.
  1. **Persistence:** the last observed flood fraction available at I. "What was flooded stays flooded."
  2. **Climatology:** each cell's flood frequency over the training monsoons.
  3. **Rain rule:** observed 3-day rain plus GFS forecast rain over I → V. Heavier rain means more likely flooding.

## 4. Results on the held-out 2024 monsoon

METRICS_TABLE

FIGURES_NOTE

## 5. Uncertainty

UNCERTAINTY_NOTE

## 6. Limitations

- **The labels are detections, not ground truth.** They inherit Phase 2's errors:
  - flood recall is about 0.42 against optical, with high precision;
  - flooded vegetation is missed;
  - wet sandbars appear during recession.
  
  The model therefore learns to predict *what Sentinel-1 will see as flooded*.
- **Sparse, irregular label times.** A scene covers a given cell every few days, and only at about 00 or 12 UTC. The 6 h and 12 h horizons are evaluated only at those moments.
- **No ensemble spread.** GFS and GloFAS are used as single deterministic runs (the GloFAS control forecast). Probabilistic weather uncertainty is not propagated (GEFS / GloFAS ensemble: future work).
- **Short record.** Only three monsoons are available, because the GloFAS forecast archive starts in July 2023. A rare extreme year is under-represented.
- **Riverine focus.** GloFAS sees large rivers only. Flash and urban flooding from local rain depend on the coarse rain features.
- **No depth, no damage.** Neither is claimed, because no depth or damage labels exist for the area.
