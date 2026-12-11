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

PR-AUC on 400,581 cell-times per horizon (34 Sentinel-1 scenes, 5 Jun – 28 Sep 2024; 9.0 % flooded, so a no-skill forecast scores 0.09). Source: `outputs/prediction/metrics_2024.csv`, `bootstrap_pr_auc_2024.csv`.

| Horizon | Model | Persistence | Climatology | Rain rule | Model − persistence, 95 % CI | Model Brier | Model F1 (P / R) |
|---|---|---|---|---|---|---|---|
| +6 h | **0.647** | 0.531 | 0.418 | 0.149 | +0.075 to +0.166 | 0.0494 | 0.591 (0.51 / 0.70) |
| +12 h | **0.656** | 0.531 | 0.418 | 0.130 | +0.091 to +0.170 | 0.0488 | 0.594 (0.52 / 0.70) |
| +24 h | **0.648** | 0.531 | 0.418 | 0.140 | +0.082 to +0.163 | 0.0496 | 0.586 (0.52 / 0.68) |
| +48 h | **0.612** | 0.482 | 0.418 | 0.133 | +0.098 to +0.167 | 0.0524 | 0.558 (0.49 / 0.66) |
| +72 h | **0.606** | 0.482 | 0.418 | 0.137 | +0.095 to +0.157 | 0.0530 | 0.554 (0.48 / 0.65) |

- **The model beats all three baselines at every horizon.** Against the strongest, persistence, the gain is +0.08 to +0.17 PR-AUC, and the paired scene-block bootstrap interval excludes zero at every horizon.
- **Skill decays slowly with lead time:** 0.65 at +6–24 h, 0.61 at +48–72 h. This is consistent with slowly varying inputs (recent flooding, terrain, river discharge) carrying much of the signal. No ablation was run to confirm it.
- **Persistence is identical at +6, +12 and +24 h.** A Sentinel-1 label becomes available 24 h after acquisition, and passes are about two days apart, so for any horizon up to 24 h the latest usable scene is the same one. The same holds for +48 and +72 h.
- **The rain rule is barely above no skill (0.13–0.15).** Rain alone does not say where water will stand; terrain and river state do.
- **Decision threshold** 0.229 (chosen out-of-fold on 2023/2025): precision about 0.5 and recall about 0.65–0.70. It favours not missing flooded cells.

Figures (all in `outputs/prediction/`):

- `pr_auc_by_horizon.png`: PR-AUC by horizon for the model and the three baselines.
- `likelihood_2024-07-11.png`: the observed flood fraction on 11 Jul 2024 11:57 UTC beside the +72 h (issued 8 Jul) and +24 h (issued 10 Jul) likelihood. The predicted pattern matches the observed one: the broad floodplain belt in the west of the box and the dense cluster near its eastern edge. The prediction is broader than the observation, as the precision of about 0.5 implies.
- The demo map `outputs/demo/flood_map.html` has one PREDICTED layer per horizon for that valid time, each named with its issue and valid time, kept separate from the OBSERVED layers.

**Exposure (11 Jul 2024; ESA WorldCover 2021):**

| | Area (km²) | Cropland (km²) | Built-up (km²) |
|---|---|---|---|
| OBSERVED new flood (Sentinel-1, 30 m) | 1,833 | 1,309 | 0.3 |
| PREDICTED +24 h, cells above threshold (960 m) | 4,921 | 2,950 | 60 |

Cropland dominates the observed flood (71 %). Observed built-up area is near zero partly because SAR misses flooding in settlements: buildings brighten the radar return instead of darkening it. The predicted figures count whole 960 m cells, so they are an upper bound.

### 4.1 Onset and recession

Persistence is right by construction wherever nothing changes, so the overall score flatters it. Splitting cells by their state at the last usable pass shows where the model adds skill (`outputs/prediction/metrics_onset_recession_2024.csv`, PR-AUC):

| Case | Horizon | Model | Persistence | Climatology | Rain rule | No skill |
|---|---|---|---|---|---|---|
| **Onset**: dry at the last pass, which flood? | +6 h | **0.312** | 0.118 | 0.128 | 0.124 | 0.042 |
| | +24 h | **0.307** | 0.118 | 0.128 | 0.088 | 0.042 |
| | +72 h | **0.280** | 0.108 | 0.138 | 0.092 | 0.047 |
| **Recession**: flooded at the last pass, which stay flooded? | +6 h | **0.818** | 0.760 | 0.784 | 0.570 | 0.571 |
| | +24 h | **0.824** | 0.760 | 0.784 | 0.563 | 0.571 |
| | +72 h | **0.803** | 0.725 | 0.761 | 0.509 | 0.535 |

- **Onset is the hard and useful case.** Only about 4 % of dry cells flood by the next pass. The model ranks them at 0.28–0.31, about 7× chance and more than twice the best baseline. Persistence cannot do this by construction.
- **Recession** is easier: most flooded cells stay flooded. The model still beats every baseline.

### 4.2 Which inputs matter

Feature-group ablation on the **training years only** (train on 2023, score 2025, and the reverse; `outputs/prediction/ablation_v1.csv`). Each row drops one group and re-scores:

| Dropped | PR-AUC | Change |
|---|---|---|
| none | 0.535 | — |
| recent flooding (persistence) | 0.397 | −0.138 |
| terrain | 0.522 | −0.013 |
| land cover | 0.526 | −0.009 |
| observed rain | 0.528 | −0.007 |
| river discharge (GloFAS) | 0.535 | 0.000 |
| forecast rain (GFS) | 0.537 | +0.002 |
| soil moisture | 0.539 | +0.003 |

Recent flooding carries the model; terrain, land cover and observed rain add a little each. Forecast rain, river discharge and soil moisture add nothing measurable across years. The model does split on discharge, but other inputs already carry the same information. Changes under about 0.005 are within noise (two folds; seed-to-seed spread about ±0.001).

### 4.3 A second model variant (v2) was tried and not adopted

v2 added five inputs (`src/floodintel/features.py`, `add_v2`):
- flooding around each cell at the last pass (3 km and 7 km window means, distance to the nearest flooded cell);
- 3- and 7-day IMERG rain over the upstream catchment (Bhutan and Arunachal, 89.5–97.5E, 26.9–29.5N).

It was selected on the training years only, averaged over three random seeds:

| | v1 | v1 + neighbourhood | v2 (+ upstream rain) |
|---|---|---|---|
| Training-years PR-AUC, mean of 3 seeds | 0.536 | 0.540 | 0.544 |

On the 2024 hold-out it then scored **lower** than v1 at every horizon: 0.637 / 0.649 / 0.644 / 0.609 / 0.603 against 0.647 / 0.656 / 0.648 / 0.612 / 0.606. Its onset skill dropped (0.278 against 0.307 at +24 h) while its recession skill rose slightly. The difference is well inside the 2024 uncertainty (about ±0.06), so the honest summary is "no improvement". **v1 remains the submitted model.** v2's results are kept in `outputs/prediction/v2/`; both models are saved (`data/models/model_v1.joblib`, `model_v2.joblib`).

## 5. Uncertainty

- **Calibration.** `outputs/prediction/reliability.png`: per horizon, the predicted likelihood is plotted against the observed flooded fraction in ten quantile bins. The points lie on the diagonal at every horizon (worst at +72 h, a few points under). A predicted 0.2 means about 20 % of such cells were flooded.
- **Sampling uncertainty.** 95 % intervals come from resampling whole scenes 200 times. Cells within one scene are correlated, so resampling cells would overstate certainty. The model PR-AUC interval is about ±0.06 at every horizon (for example 0.586–0.699 at +24 h). The paired model − persistence interval is +0.08 to +0.17.
- **Not quantified.** Weather-forecast spread (GFS and GloFAS are single runs) and label noise from Phase 2. The likelihoods therefore express *model* uncertainty given one forecast, not the full forecast uncertainty.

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
