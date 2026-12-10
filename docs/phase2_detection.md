# Phase 2: Sentinel-1 flood detection

All layers in this phase are **observed** (derived from satellite acquisitions), not predicted.

## Method
Code: `src/floodintel/detect.py`, run with `python -m floodintel detect`; parameters are in `config.yaml` → `detection`.

1. **Same-geometry pairs only.**
   - Each event scene is compared with a **dry-season reference from the same relative orbit and year**: the median of the Feb–Apr Sentinel-1 RTC scenes, about 5 dates.
   - Backscatter depends on the viewing geometry, so orbits are never mixed. Each year gets its own reference because the Brahmaputra channels migrate.
2. **Pre-processing.** RTC γ⁰ VV is converted to dB and filtered with a 3×3 median against speckle, on a 30 m UTM 46N grid that matches the DEM and JRC grids.
3. **Water threshold (per scene, data-driven).** The threshold is the dB value that misclassifies the fewest reference pixels:
   - JRC permanent water (occurrence ≥ 90%) on one side, stable flat land (JRC = 0, outside the hill mask) on the other, weighted equally.
   - A plain Otsu threshold over the whole scene fails here, because land dominates the histogram and drags the threshold to about −12 dB (diagnosed in development).
4. **Classification.**
   - **Flood (new water)** = water now **and** VV at least 2 dB darker than the dry reference **and** not water before.
   - "Water before" means below the threshold in the dry-season median, or JRC occurrence ≥ 80%.
   - Clusters of 10 pixels or fewer (≤ 0.9 ha) are removed as speckle.
   - **Pre-event/permanent water** = water now and before.
5. **Terrain mask.** Ground above 150 m, or with slope above 10° on a DEM smoothed to about 90 m, is masked.
   - The floodplain lies at 40–80 m, rising to about 130 m towards Bhutan.
   - The Copernicus DEM is a surface model, so the slope at the native 30 m is inflated by tree and building edges.

Classes in the output raster: 0 dry, 1 pre-event/permanent water, 2 flood, 3 masked terrain, 255 no data.

## Outputs (`outputs/detection/`)
| File | Content |
|---|---|
| `flood_<date>_o<orbit>.png` | dry-season median, event image (with acquisition date and time) and class map |
| `flood_classes_<date>_o<orbit>_90m.tif` | georeferenced class raster (90 m summary; the 30 m raster is regenerated in `data/`) |
| `flood_<date>_o<orbit>.geojson` | flood polygons, EPSG:4326, with `area_km2` |
| `stats_<date>_o<orbit>.json`, `summary.csv` | threshold, valid, flood, pre-event-water and masked areas |

## Results, July 2024 wave
| Date (UTC) | Orbit | Area imaged | Water threshold | **Observed flood** | Pre-event / permanent water | Masked terrain | Note |
|---|---|---|---|---|---|---|---|
| 29 Jun 2024 11:57 | 41 | 21,343 km² | −14.3 dB | **1,111 km²** | 866 km² | 5,407 km² | rising limb; NRSC map of 23 Jun shows the same Barpeta–Nalbari flooding |
| 4 Jul 2024 12:05 | 114 | 7,099 km² (west third) | −14.1 dB | **667 km²** | 507 km² | 1,409 km² | closest to the 5 Jul peak; partial coverage only |
| 11 Jul 2024 11:57 | 41 | 21,351 km² | −15.2 dB | **1,833 km²** | 796 km² | 5,408 km² | after the peak; water still standing (ASDMA: ~18.8 lakh people affected on 9 Jul) |

Figures: `outputs/detection/flood_2024-06-29_o41.png`, `flood_2024-07-04_o114.png`, `flood_2024-07-11_o41.png`. The areas are snapshots on the acquisition dates, not maximum extents.

## Comparison with reference information
### Quantitative: independent Sentinel-2 water maps
- **Reference:** Sentinel-2 L2A MNDWI = (B03 − B11)/(B03 + B11) > 0 (see the validation section for why not NDWI). Cloud, cloud shadow and cirrus are removed with the scene classification layer (SCL).
- **Pairs:** chosen by searching every Sentinel-1/Sentinel-2 combination within ±1 day in the 2023–2025 monsoons for the largest overlap with the box.

| Pair (S1 / S2) | Overlap evaluated | Layer | Precision | Recall | F1 | IoU |
|---|---|---|---|---|---|---|
| **3 Sep 2023 / 3 Sep 2023** (same day, orbit 41) | 11,323 km² | all water | **0.97** | 0.64 | **0.77** | 0.62 |
| | | new water (flood) | **0.95** | 0.42 | **0.58** | 0.41 |
| | | 500 balanced points | 0.96 | 0.92 | 0.94 | 0.89 |
| 21 Sep 2024 / 22 Sep 2024 (~17 h apart) | 8,209 km² | all water | 0.61 | 0.61 | 0.61 | 0.44 |
| | | new water (flood) | 0.29 | 0.22 | 0.25 | 0.14 |
| | | 500 balanced points | 0.60 | 0.97 | 0.74 | 0.59 |

Reference index: MNDWI = (B03 − B11)/(B03 + B11) > 0. MNDWI was chosen over NDWI because the monsoon Brahmaputra is very turbid: sediment raises near-infrared reflectance and pushes NDWI below 0 over open water. With NDWI as the reference, the 3 Sep 2023 scores are all-water F1 0.83 (P 0.92, R 0.76) and flood F1 0.66 (P 0.83, R 0.55), so the conclusions hold for both indices.

**Reading the numbers**:
- **High precision, moderate recall.** When the detector says flood it is almost always water in the optical image (P 0.95). It misses part of the water that optical sees (R 0.42 for new water). Most misses are shallow water among crops and flooded vegetation. MNDWI also counts saturated soil and transplanted paddy as water, which inflates the "misses".
- **Why the 21 Sep 2024 pair scores lower (diagnosed).** At pixels where Sentinel-1 says water and Sentinel-2 does not, the Sentinel-2 scene classification is mostly *bare soil* (29k pixels) and *vegetation* (34k pixels). Their brightness is close to normal land (green DN median 2,029 vs 1,691), so they are not missed clouds.
  - These are the Brahmaputra's sandbars (*chars*) and mud flats exposed as the water recedes in late September. Wet, smooth sand reflects radar away just like calm water. This is a genuine SAR limitation in the recession phase.
  - The 17 h gap between the images adds real change.

- *All water* scores the water map as a whole.
- *New water (flood)* restricts both maps to pixels that were not water before, which tests the change detection itself.
- The 500-point sample (half Sentinel-1 water, half dry; `outputs/evaluation/points_*.csv`, released with coordinates and both labels) gives balanced-class accuracy. It reads higher than the pixel scores because it is balanced by design.
- Sensitivity to the change threshold is in `outputs/evaluation/sensitivity_drop_db.csv`. With an MNDWI reference at 60 m, loosening the change requirement from −3 dB to −1.5 dB raises flood recall from 0.33 to 0.38 at almost unchanged precision (0.91 → 0.89). F1 moves only 0.49 → 0.53, so the parameter is not what limits recall. −2 dB is used.

### Qualitative: NRSC/ISRO and ASDMA
- **NRSC map of 23 Jun 2024.** The NRSC/ISRO NDEM map *Flood Inundation Areas in Part of Assam State, Barpeta District* (Resourcesat-2 AWiFS, 23 Jun 2024; map ID 2024/FL/AS/VAP/18a/23062024) marks flooding across the plains between Barpeta and Nalbari north of the Brahmaputra.
  - Our 29 Jun 2024 detection, 6 days later, has its largest flood cluster in the same area (`outputs/evaluation/zoom_barpeta_nalbari_2024-06-29.png`).
  - The NDEM map is used for comparison only and is not redistributed: https://ndem.nrsc.gov.in/documents/Disaster_Document/2024/AS/asflood50dsc23062024_1100hrs/asflood50dsc23062024_1100hrs_vap1.pdf
- **ASDMA reports.** ASDMA listed Barpeta and Morigaon among the worst-hit districts on 5 Jul 2024. Both hold the main flood clusters in our 29 Jun and 11 Jul maps.
- **No georeferenced official polygons** were available for 2024 (no Copernicus EMS activation for Assam), so no pixel score against an official map is possible.

## Sources of error and limitations
- **Paddy fields.** June–July is rice transplanting season, and flooded paddy is open water to the radar, so it is detected as "flood". It is real standing water, but not necessarily a flood impact. This is the main source of false positives in the scattered northern detections.
- **Flooded vegetation and shallow water among crops.** Flood water under crops or trees can raise VV backscatter (double bounce) instead of lowering it, so it is missed. This is the main reason flood recall (new water) is lower than precision.
- **Permanent water and channel migration.** Water present in the dry-season reference or in JRC (≥ 80%) is never labelled flood. Seasonal wetlands (beels) that are dry in Feb–Apr but routinely full in the monsoon are therefore labelled flood.
- **Terrain.** Hills are masked, and no detection is made there. Layover and shadow in the Bhutan foothills and Meghalaya/Karbi hills would otherwise create false water.
- **Urban areas.** Double bounce from buildings hides street flooding. Guwahati and town centres are effectively blind spots.
- **Wind and rain.** Wind roughens open water and heavy rain cells attenuate the signal. Both brighten water and cause misses on the main channel. The per-scene threshold absorbs part of this.
- **Revisit.** In 2024 Sentinel-1A covers the box every 12 days on orbit 41, so the 5 Jul peak was not imaged on that orbit. Reported areas are snapshots, not the maximum extent.
- **Recession-phase sandbars.** Wet sand and mud flats exposed as rivers fall are as dark as water in SAR. This is the main error source in the 21 Sep 2024 comparison.
- **Reference limitations.** Sentinel-2 MNDWI also calls saturated soil and paddy "water", and it is cloud-limited (scene classification masking misses some thin cloud). The best same-day pair is from Sep 2023, not from the July 2024 event: no usable cloud-free optical image exists during the July wave.
