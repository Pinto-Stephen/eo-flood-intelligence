# Study area and flood event

## Study area: central Assam, Brahmaputra floodplain
- **Bounding box (EPSG:4326)**: 90.5–92.5 °E, 25.9–26.9 °N, about 200 km × 110 km. Processing grid: UTM 46N (EPSG:32646).
- **Districts covered (wholly or partly)**: Barpeta, Nalbari, Bajali, Kamrup, Kamrup Metro (Guwahati), Darrang, Morigaon, Nagaon and parts of Sonitpur. The northern edge touches the Bhutan foothills; the southern edge touches the Meghalaya plateau and Karbi Anglong hills.
- **Why here**:
  1. **Recurring riverine flooding.** The Brahmaputra and its tributaries (Beki, Manas, Pagladiya, Puthimari, Kopili) flood every monsoon. That gives many independent flood observations for training and testing, not a single case study.
  2. **Radar-friendly terrain.** The floodplain sits at 40–80 m elevation (Copernicus DEM sample, `outputs/inventory/samples.json`) with almost no relief. Sentinel-1 water detection works best there; layover and shadow are confined to the hills at the box edges, which are masked.
  3. **Dense Sentinel-1 coverage.** Four relative orbits (41, 77, 114, 150) image the box. In Jun–Sep 2024 there were 36 distinct acquisition dates, and orbit 41 alone covers about 95% of the box every 12 days (`outputs/inventory/scenes.csv`).
  4. **Forecast archives exist.** GloFAS river-discharge forecasts are archived from 26 Jul 2023 and GFS precipitation forecasts from 1 Jan 2021. That allows a forecast set-up without future information for the 2023–2025 monsoons.
  5. **Authoritative references.** These are the ASDMA daily flood reports (district and revenue-circle impacts) and the NRSC/ISRO NDEM flood-inundation maps.

## Flood event: Assam monsoon floods, 2024
- **Timeline**:
  - The first wave followed the remnants of Cyclone Remal (late May) and continued into June. The NRSC published flood-inundation maps for Assam on 7 Jun 2024.
  - The **second wave peaked around 3–6 July 2024**. ASDMA reported 24,20,722 people affected in 30 districts and 63,490.97 ha of cropland inundated as of 5 Jul 2024.
  - In our box, Morigaon (1,46,045) and Barpeta (1,39,399) were among the most affected districts.
  - Waters receded from about 9 Jul (≈18.8 lakh affected). About 6 lakh were still affected in 18 districts on 14 Jul.
- **Sources**:
  - ASDMA Daily Flood Reports, e.g. https://asdma.gov.in/pdf/flood_report/2024/Daily_Flood_Report_06.07.2024.pdf
  - Figures as quoted by Business Standard (https://business-standard.com/india-news/assam-flood-situation-critical-2-45-million-affected-in-30-districts-124070600202_1.html)
  - OCHA ReliefWeb situation reports (https://reliefweb.int/report/india/situation-report-2-floods-north-east-india-5th-july-2024-1100-am-ist)
  - NRSC NDEM map: https://ndem.nrsc.gov.in/documents/Disaster_Document/2024/AS/asflood50dsc07062024_1100hrs/asflood50dsc07062024_1100hrs_vap1.pdf
  - The impact numbers are as reported by these sources, not independently verified.
- **Satellite observations of the event**:

| Role | Date (UTC) | Track | AOI cover |
|---|---|---|---|
| Dry-season reference | 18 Feb, 13 Mar, 25 Mar, 6 Apr, 18 Apr 2024 | S1A orbit 41 ascending | ~95% |
| Rising second wave | 29 Jun 2024 11:57 | orbit 41 | ~95% |
| Near peak (west of box) | 4 Jul 2024 12:05 | orbit 114 ascending | ~31% |
| Recession | 11 Jul 2024 11:57 | orbit 41 | ~95% |
| Cloud-free optical, pre-wave | 25 May 2024 | Sentinel-2 | full |
| Optical during the monsoon | 26–31 Jul, 16 Aug 2024 (14–35% cloud) | Sentinel-2 | partial |

  The national peak (5 Jul) falls between orbit-41 passes. This is a known revisit limitation of single-satellite Sentinel-1 operations in 2024 (Sentinel-1B failed in Dec 2021), and it is discussed in `data_readiness.md`.

## Evaluation periods
- **Detection (Phase 2)**: 29 Jun and 11 Jul 2024 (orbit 41), plus 4 Jul (orbit 114), each against the orbit-41 dry-season median.
- **Prediction (Phase 3)**:
  - Train on the 2023 monsoon (from 26 Jul 2023, the GloFAS forecast-archive start) and the 2025 monsoon.
  - Test on the whole 2024 monsoon (Jun–Sep), a held-out year containing the July event.
