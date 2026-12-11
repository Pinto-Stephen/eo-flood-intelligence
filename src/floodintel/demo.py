"""Phase 4 demo: one self-contained Folium HTML map with OBSERVED (Sentinel-1) and PREDICTED (experimental) layers.

Rasters are reprojected to WGS84 and embedded as PNG overlays (a few MB) instead of polygon GeoJSON.
"""

from pathlib import Path

import folium
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import colormaps

from . import detect, fetch

CLASS_RGBA = {detect.FLOOD: (220, 50, 32, 210), detect.PERM: (30, 80, 180, 200), detect.MASKED: (120, 120, 120, 40)}


def _to_wgs84(da):
    return da.rio.reproject("EPSG:4326", nodata=np.nan if da.dtype.kind == "f" else detect.NODATA)


def _bounds(da):
    w, s, e, n = da.rio.bounds()
    return [[s, w], [n, e]]


def class_overlay(path, name, show):
    da = _to_wgs84(fetch.read_raster(path))
    v = da.values
    rgba = np.zeros(v.shape + (4,), dtype="uint8")
    for cls, color in CLASS_RGBA.items():
        rgba[v == cls] = color
    return folium.raster_layers.ImageOverlay(rgba, bounds=_bounds(da), name=name, show=show, mercator_project=True)


def likelihood_overlay(p, labels, name, show):
    da = xr.DataArray(p, coords=dict(y=labels.y, x=labels.x), dims=("y", "x")).rio.write_crs(labels.attrs["crs"])
    da = _to_wgs84(da)
    rgba = (colormaps["YlOrRd"](np.nan_to_num(da.values)) * 255).astype("uint8")
    rgba[..., 3] = np.where(np.isfinite(da.values), (60 + 170 * np.nan_to_num(da.values)).clip(0, 230), 0)
    return folium.raster_layers.ImageOverlay(rgba, bounds=_bounds(da), name=name, show=show, mercator_project=True)


LEGEND = """
<div style="position:fixed;bottom:24px;left:12px;z-index:9999;background:white;padding:10px 12px;border:1px solid #888;
            border-radius:6px;font:12px/1.4 sans-serif;max-width:330px">
<b>Assam floods, 2024: EO Flood Intelligence demo</b><br>
<span style="color:#dc3220">■</span> OBSERVED flood (Sentinel-1 change detection)<br>
<span style="color:#1e50b4">■</span> pre-event / permanent water &nbsp;
<span style="color:#787878">■</span> masked hills<br>
<span style="background:linear-gradient(90deg,#ffffcc,#fd8d3c,#bd0026);padding:0 30px"></span>
PREDICTED flood likelihood (0 → 1)<br>
<i>Observed layers are satellite measurements at the acquisition time.
Predicted layers are EXPERIMENTAL forecasts made only from data available at the issue time;
they were validated on the 2024 hold-out against Sentinel-1 observations.</i><br>
Data: Copernicus Sentinel-1/2 (via Microsoft Planetary Computer), JRC GSW, Copernicus DEM, ESA WorldCover,
NASA IMERG &amp; SMAP, NOAA GFS, CEMS GloFAS.
</div>"""


def run(cfg):
    bbox = cfg["aoi"]["bbox"]
    m = folium.Map(location=[(bbox[1] + bbox[3]) / 2, (bbox[0] + bbox[2]) / 2], zoom_start=9, tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite (Esri)",
    ).add_to(m)
    folium.Rectangle([[bbox[1], bbox[0]], [bbox[3], bbox[2]]], color="black", weight=1, fill=False, name="Study area").add_to(m)

    det = Path(cfg["paths"]["outputs"]) / "detection"
    summary = pd.read_csv(det / "summary.csv")
    for i, (date, orbit) in enumerate(cfg["detection"]["events"]):
        t = pd.Timestamp(summary.loc[summary.date == date, "acquisition_utc"].iloc[0]).strftime("%Y-%m-%d %H:%M")
        km2 = summary.loc[summary.date == date, "flood_km2"].iloc[0]
        name = f"OBSERVED · Sentinel-1 {t} UTC (orbit {orbit}) · {km2:,.0f} km² flood"
        class_overlay(det / f"flood_classes_{date}_o{orbit}_90m.tif", name, show=i == len(cfg["detection"]["events"]) - 1).add_to(m)

    preds_path = Path(cfg["paths"]["data"]) / "features" / "predictions_2024.pkl"
    if preds_path.exists():
        labels = xr.open_dataset(Path(cfg["paths"]["data"]) / "labels" / "labels.nc").load()
        preds = pd.read_pickle(preds_path)
        valid = preds.valid_time.unique()
        target = valid[np.argmin(abs(pd.to_datetime(valid) - pd.Timestamp(cfg["demo"]["valid_time"])))]
        sub = preds[preds.valid_time == target]
        shape = (labels.sizes["y"], labels.sizes["x"])
        for h, g in sub.groupby("horizon_h"):
            p = np.full(shape, np.nan, dtype="float32")
            p[g.cell_y, g.cell_x] = g.p_flood
            issued, vt = g.issue_time.iloc[0], pd.Timestamp(target)
            name = f"PREDICTED (experimental) +{h} h · issued {issued:%Y-%m-%d %H:%M} → valid {vt:%Y-%m-%d %H:%M} UTC"
            likelihood_overlay(p, labels, name, show=False).add_to(m)
        obs = np.full(shape, np.nan, dtype="float32")
        obs[sub.cell_y, sub.cell_x] = sub.flood_frac
        likelihood_overlay(
            obs, labels, f"CHECK · observed flood fraction at valid time {pd.Timestamp(target):%Y-%m-%d %H:%M} UTC", show=False
        ).add_to(m)
    else:
        print(f"no {preds_path}: run `python -m floodintel train` to add the predicted layers")

    folium.LayerControl(collapsed=False).add_to(m)
    m.get_root().html.add_child(folium.Element(LEGEND))
    out = Path(cfg["paths"]["outputs"]) / "demo"
    out.mkdir(parents=True, exist_ok=True)
    m.save(out / "flood_map.html")
    return out / "flood_map.html"
