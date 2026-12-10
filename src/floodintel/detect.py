"""Phase 2: Sentinel-1 flood detection by change detection against a dry-season reference of the same orbit.

Classes in the output raster:
    0 dry land, 1 pre-event / permanent water, 2 flood (new water), 3 masked (steep terrain), 255 no data.
"""

import functools
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio.features
import rioxarray  # noqa: F401
import xarray as xr
from matplotlib.colors import ListedColormap
from scipy.ndimage import median_filter, uniform_filter
from shapely.geometry import shape
from skimage.morphology import remove_small_objects

from . import fetch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DRY, PERM, FLOOD, MASKED, NODATA = 0, 1, 2, 3, 255


def s1_items(cfg, start, end, orbit):
    """Sentinel-1 RTC items of one relative orbit (same viewing geometry, so backscatter is comparable)."""
    return [i for i in fetch.search("sentinel-1-rtc", cfg["aoi"]["bbox"], start, end) if i.properties["sat:relative_orbit"] == orbit]


def vv_db(cfg, items, res):
    """VV backscatter in dB, 3x3 median-filtered against speckle; dims (time, y, x)."""
    db = fetch.to_db(fetch.load("s1", cfg, None, None, res, items=items).vv)
    return xr.apply_ufunc(lambda a: median_filter(a, size=(1, 3, 3)), db, keep_attrs=True)


def water_threshold(db, water_ref, land_ref, fallback=-18.0, lo=-25.0, hi=-10.0):
    """Minimum-error threshold: the dB value that misclassifies the fewest reference pixels, with the water
    (JRC permanent water) and stable-land samples weighted equally. Returns `fallback` if either sample is tiny."""
    ok = np.isfinite(db)
    w, g = db[ok & water_ref], db[ok & land_ref]
    if min(w.size, g.size) < 1000:
        return fallback
    grid = np.arange(lo, hi + 0.05, 0.1)
    w_cdf = np.searchsorted(np.sort(w), grid) / w.size  # fraction of water darker than t (correct)
    g_cdf = np.searchsorted(np.sort(g), grid) / g.size  # fraction of land darker than t (wrong)
    return float(round(grid[np.argmin((1 - w_cdf) + g_cdf)], 1))


def classify(pre_db, event_db, jrc_occurrence, terrain_mask, thr, drop_db=-3.0, perm_occurrence=80, min_pixels=10):
    """Per-pixel class map. Flood = water now AND clearly darker than the dry reference AND not water before."""
    valid = np.isfinite(pre_db) & np.isfinite(event_db)
    water_now = event_db < thr
    water_before = (pre_db < thr) | (np.nan_to_num(jrc_occurrence) >= perm_occurrence)
    flood = water_now & ((event_db - pre_db) < drop_db) & ~water_before
    flood = remove_small_objects(flood & valid, max_size=min_pixels)  # isolated speckle
    out = np.full(event_db.shape, DRY, dtype="uint8")
    out[water_now & water_before] = PERM
    out[flood] = FLOOD
    out[terrain_mask] = MASKED
    out[~valid] = NODATA
    return out


def terrain_mask(dem, res, max_elevation_m, max_slope_deg, smooth_px=3):
    """Hills where SAR layover/shadow and non-floodplain terrain make water detection unreliable.

    Slope is taken from a smoothed DEM because the Copernicus DEM is a surface model: tree and building
    edges create spurious steep slopes on flat floodplain at 30 m."""
    z = uniform_filter(np.nan_to_num(np.asarray(dem, dtype="float64")), smooth_px)
    gy, gx = np.gradient(z, res)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    return (z > max_elevation_m) | (slope > max_slope_deg)


def polygons(classes, template, res, factor=3, min_area_m2=10_000):
    """Flood (class 2) polygons in EPSG:4326: coarsened by `factor` (majority) and simplified to keep the file small."""
    flood = (classes == FLOOD).astype("float32")
    h, w = (s // factor * factor for s in flood.shape)
    coarse = flood[:h, :w].reshape(h // factor, factor, w // factor, factor).mean((1, 3)) >= 0.5
    transform = template.rio.transform() * template.rio.transform().scale(factor, factor)
    geoms = [shape(g) for g, v in rasterio.features.shapes(coarse.astype("uint8"), mask=coarse, transform=transform) if v == 1]
    gdf = gpd.GeoDataFrame(geometry=geoms, crs=template.rio.crs)
    gdf = gdf[gdf.area >= min_area_m2]
    gdf["geometry"] = gdf.simplify(res * factor / 2)
    gdf["area_km2"] = (gdf.area / 1e6).round(3)
    return gdf.to_crs("EPSG:4326")


def dry_reference(cfg, orbit, res, year):
    """Median dry-season (Feb-Apr of `year`) VV (dB) for one orbit, cached in data/ and reused for every event
    date of that orbit and year (the Brahmaputra channels migrate, so each year gets its own reference)."""
    path = Path(cfg["paths"]["data"]) / "detection" / f"dry_median_{year}_o{orbit}_{res}m.tif"
    start, end = (f"{year}-{md}" for md in cfg["detection"]["dry_season"])
    items = s1_items(cfg, start, end, orbit)
    dates = sorted({str(i.datetime.date()) for i in items})
    if path.exists():
        return fetch.read_raster(path), dates
    if not items:
        raise ValueError(f"orbit {orbit}: no dry-season scenes")
    pre = vv_db(cfg, items, res).median("time")
    path.parent.mkdir(parents=True, exist_ok=True)
    pre.rio.to_raster(path, compress="deflate")
    return pre, dates


@functools.cache
def _static(bbox, crs, res):
    """JRC occurrence and the hill mask inputs on the processing grid (loaded once per resolution)."""
    cfg = {"aoi": {"bbox": list(bbox)}, "crs": crs}
    jrc = fetch.load("jrc", cfg, "2000-01-01", "2030-01-01", res).occurrence.isel(time=-1)
    dem = fetch.load("dem", cfg, "2000-01-01", "2030-01-01", res).data.isel(time=-1)
    return jrc.where(jrc <= 100).values, dem.values


def classify_scene(cfg, date, orbit, res):
    """Class map for one S1 scene (date, relative orbit). Returns (classes, event DataArray, threshold, dry dates)."""
    dc = cfg["detection"]
    ev_items = s1_items(cfg, date, date, orbit)
    if not ev_items:
        raise ValueError(f"orbit {orbit}: no scenes on {date}")
    pre, dry_dates = dry_reference(cfg, orbit, res, int(date[:4]))
    event = vv_db(cfg, ev_items, res).isel(time=0)
    # cached reference rasters are on the same grid; only float noise in the coordinates can differ
    pre = pre.rio.reproject_match(event) if pre.shape != event.shape else pre.assign_coords(x=event.x, y=event.y)
    jrc, dem = _static(tuple(cfg["aoi"]["bbox"]), cfg["crs"], res)
    hills = terrain_mask(dem, res, dc["max_elevation_m"], dc["max_slope_deg"])
    thr = water_threshold(event.values, np.nan_to_num(jrc) >= 90, (np.nan_to_num(jrc) == 0) & ~hills)
    classes = classify(pre.values, event.values, jrc, hills, thr, dc["drop_db"], dc["perm_occurrence"])
    return classes, event, pre, thr, dry_dates


def detect(cfg, date, orbit, res=None):
    """Detect flooding on `date` (YYYY-MM-DD) from one S1 orbit; writes raster, polygons, stats and a figure."""
    dc = cfg["detection"]
    res = res or dc["resolution_m"]
    classes, event, pre, thr, dry_dates = classify_scene(cfg, date, orbit, res)

    tag = f"{date}_o{orbit}" + ("" if res == dc["resolution_m"] else f"_{res}m")
    out, data = Path(cfg["paths"]["outputs"]) / "detection", Path(cfg["paths"]["data"]) / "detection"
    out.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    da = xr.DataArray(classes, coords=event.coords, dims=event.dims).rio.write_nodata(NODATA)
    da.rio.to_raster(data / f"flood_classes_{tag}.tif", compress="deflate")  # full-resolution raster (git-ignored)
    coarse = da.coarsen(x=3, y=3, boundary="trim").max()  # 90 m summary raster, small enough to commit
    coarse.rio.write_nodata(NODATA).rio.to_raster(out / f"flood_classes_{tag}_90m.tif", compress="deflate")
    gdf = polygons(classes, event, res)
    gdf.to_file(out / f"flood_{tag}.geojson", driver="GeoJSON")

    px_km2 = res * res / 1e6
    stats = dict(
        date=date,
        orbit=orbit,
        acquisition_utc=str(event.time.values)[:19],
        dry_reference_dates=dry_dates,
        resolution_m=res,
        water_threshold_db=round(thr, 2),
        valid_km2=round(float((classes != NODATA).sum() * px_km2), 1),
        flood_km2=round(float((classes == FLOOD).sum() * px_km2), 1),
        pre_event_water_km2=round(float((classes == PERM).sum() * px_km2), 1),
        masked_terrain_km2=round(float((classes == MASKED).sum() * px_km2), 1),
        flood_polygons=len(gdf),
    )
    (out / f"stats_{tag}.json").write_text(json.dumps(stats, indent=1))
    figure(pre, event, classes, stats, out / f"flood_{tag}.png")
    return stats


def figure(pre, event, classes, stats, path, step=4):
    fig, ax = plt.subplots(1, 3, figsize=(20, 5.2), sharex=True, sharey=True)
    ext = [float(pre.x.min()), float(pre.x.max()), float(pre.y.min()), float(pre.y.max())]
    for a, arr, title in (
        (ax[0], pre.values, f"Dry-season median VV (dB), {', '.join(stats['dry_reference_dates'])}"),
        (ax[1], event.values, f"Event VV (dB), {stats['acquisition_utc']} UTC"),
    ):
        a.imshow(arr[::step, ::step], cmap="gray", vmin=-25, vmax=0, extent=ext)
        a.set_title(title, fontsize=9)
    cmap = ListedColormap(["#f2efe6", "#1f4e9c", "#e8412c", "#9a9a9a", "white"])
    shown = np.where(classes == NODATA, 4, classes)[::step, ::step]
    ax[2].imshow(shown, cmap=cmap, vmin=0, vmax=4, interpolation="nearest", extent=ext)
    km2, thr = stats["flood_km2"], stats["water_threshold_db"]
    ax[2].set_title(f"Observed flood {km2} km² (red), pre-event water (blue), steep terrain (grey); threshold {thr} dB", fontsize=9)
    fig.suptitle(f"Sentinel-1 flood detection, orbit {stats['orbit']}, {stats['date']} (OBSERVED, EPSG:32646)")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def run(cfg):
    rows = [detect(cfg, d, o) for d, o in cfg["detection"]["events"]]
    pd.DataFrame(rows).drop(columns="dry_reference_dates").to_csv(Path(cfg["paths"]["outputs"]) / "detection" / "summary.csv", index=False)
    return rows
