"""Phase 3 feature table: one row per (label scene, horizon, grid cell).

For a label observed at valid time V and a horizon h, the forecast issue time is I = V - h. Every input carries the
time at which it would have been available operationally, and only inputs available at or before I are used
(`available_at <= issue_time`, asserted in `check_no_leakage` and tested in tests/test_features.py).
"""

import functools
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt

from . import detect, fetch

HOUR = pd.Timedelta(hours=1)


# ---------------------------------------------------------------- availability rules (leakage control)
def gfs_run_for(issue, publish_delay_h):
    """Latest GFS cycle (00/06/12/18 UTC) already published at `issue`."""
    return (issue - publish_delay_h * HOUR).floor("6h")


def imerg_days_available(issue, delay_h, n):
    """The n most recent IMERG daily totals available at `issue` (day D is available at D + 24 h + delay)."""
    last = (issue - (24 + delay_h) * HOUR).floor("D")
    return pd.date_range(end=last, periods=n, freq="D")


def glofas_issue_for(issue, delay_h):
    """Latest GloFAS forecast (issued 00 UTC daily) available at `issue`."""
    return (issue - delay_h * HOUR).floor("D")


def check_no_leakage(available_at, issue):
    """Raise if any input timestamp is later than the issue time."""
    bad = pd.to_datetime(pd.Series(available_at)) > issue
    if bad.any():
        raise AssertionError(f"leakage: {int(bad.sum())} inputs available after issue time {issue}")


# ---------------------------------------------------------------- grid helpers
def cell_lonlat(labels):
    xx, yy = np.meshgrid(labels.x.values, labels.y.values)
    return Transformer.from_crs(labels.attrs["crs"], "EPSG:4326", always_xy=True).transform(xx, yy)


def sample_regular(arr, west, north, dlon, dlat, lon, lat, window=0, reduce=np.nanmax):
    """Value of a north-up regular lon/lat grid at each (lon, lat); `window` > 0 reduces over a (2w+1)^2 neighbourhood."""
    col = np.floor((lon - west) / dlon).astype(int)
    row = np.floor((north - lat) / dlat).astype(int)
    out = np.full(lon.shape, np.nan, dtype="float64")
    for dr in range(-window, window + 1):
        for dc in range(-window, window + 1):
            r, c = row + dr, col + dc
            ok = (r >= 0) & (r < arr.shape[0]) & (c >= 0) & (c < arr.shape[1])
            v = np.full(lon.shape, np.nan)
            v[ok] = arr[r[ok], c[ok]]
            out = v if (dr, dc) == (-window, -window) else reduce(np.stack([out, v]), axis=0)
    return out


# ---------------------------------------------------------------- static features
def static_features(cfg, labels):
    """Terrain, water and land-cover descriptors per cell (from the 60 m grid used for the labels)."""
    lc, res = cfg["labels"], cfg["labels"]["resolution_m"]
    f = lc["cell_factor"]
    jrc, dem = detect._static(tuple(cfg["aoi"]["bbox"]), cfg["crs"], res)
    wc = fetch.load("worldcover", cfg, "2000-01-01", "2030-01-01", res)["map"].isel(time=-1).values
    water = np.nan_to_num(jrc) >= 50  # river / wetland network from 37 years of Landsat water occurrence
    dist, (ir, ic) = distance_transform_edt(~water, return_indices=True)
    hand = dem - dem[ir, ic]  # height above the nearest water pixel (a simple HAND proxy)
    gy, gx = np.gradient(dem.astype("float64"), res)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))

    def cells(a, how=np.nanmean):
        h, w = labels.sizes["y"] * f, labels.sizes["x"] * f
        return how(a[:h, :w].reshape(h // f, f, w // f, f).astype("float64"), axis=(1, 3))

    return dict(
        elev_m=cells(dem),
        slope_deg=cells(slope),
        hand_m=cells(hand),
        dist_water_km=cells(dist * res / 1000),
        jrc_occurrence=cells(np.nan_to_num(jrc)),
        frac_cropland=cells(wc == 40),
        frac_builtup=cells(wc == 50),
        frac_tree=cells(wc == 10),
        frac_wetland=cells(np.isin(wc, [80, 90])),
    )


# ---------------------------------------------------------------- dynamic inputs
@functools.cache
def _imerg(day, data):
    p = Path(data) / "met" / "imerg" / f"{day:%Y%m%d}.npz"
    return np.load(p)["precip_mm"] if p.exists() else None


@functools.cache
def _smap(day, data):
    p = Path(data) / "met" / "smap" / f"{day:%Y%m%d}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return z["sm_am"], z["sm_pm"]


def imerg_features(cfg, issue, lon, lat):
    """Observed rain (mm) summed over the 1, 3, 7 and 14 most recent IMERG days available at `issue`."""
    bbox, delay = cfg["aoi"]["bbox"], cfg["features"]["availability_h"]["imerg_daily_late"]
    days = imerg_days_available(issue, delay, 14)
    check_no_leakage(days + (24 + delay) * HOUR, issue)
    grids = [_imerg(d, cfg["paths"]["data"]) for d in days]
    vals = np.stack(
        [sample_regular(g, bbox[0], bbox[3], 0.1, 0.1, lon, lat) if g is not None else np.full(lon.shape, np.nan) for g in grids]
    )
    return {f"rain_obs_{n}d_mm": np.nansum(vals[-n:], axis=0) for n in (1, 3, 7, 14)} | {
        "rain_obs_days_missing": np.isnan(vals).all(axis=(1, 2)).sum() + 0 * lon
    }


def smap_features(cfg, issue, lon, lat, lookback_days=10):
    """Most recent valid SMAP soil moisture per cell available at `issue` (AM ~00 UTC, PM ~12 UTC), and its age."""
    delay = cfg["features"]["availability_h"]["smap_l3"]
    lat_ax, lon_ax = fetch.ease2_m09_axes()
    bbox = cfg["aoi"]["bbox"]
    r = np.where((lat_ax >= bbox[1]) & (lat_ax <= bbox[3]))[0]
    c = np.where((lon_ax >= bbox[0]) & (lon_ax <= bbox[2]))[0]
    rows = np.abs(lat[..., None] - lat_ax[r][None, None, :]).argmin(-1)
    cols = np.abs(lon[..., None] - lon_ax[c][None, None, :]).argmin(-1)
    sm, age = np.full(lon.shape, np.nan), np.full(lon.shape, np.nan)
    passes = []
    for d in pd.date_range(end=issue.floor("D"), periods=lookback_days, freq="D"):
        for k, t in ((0, d), (1, d + 12 * HOUR)):  # AM pass ~06 local = 00 UTC, PM ~18 local = 12 UTC
            if t + delay * HOUR <= issue:
                passes.append((t, d, k))
    check_no_leakage([t + delay * HOUR for t, _, _ in passes], issue)
    for t, d, k in sorted(passes, reverse=True):  # newest first
        g = _smap(d, cfg["paths"]["data"])
        if g is None:
            continue
        v = g[k][rows, cols]
        fill = np.isnan(sm) & np.isfinite(v)
        sm[fill], age[fill] = v[fill], (issue - t) / HOUR
    return dict(soil_moisture=sm, soil_moisture_age_h=age)


@functools.cache
def _gfs(run, fh, bbox, data):
    if fh <= 0:
        return None
    p = Path(data) / "gfs" / f"{run:%Y%m%d%H}_f{fh:03d}.npz"
    if not p.exists():
        arr, t, *_ = fetch.gfs_apcp(
            run.to_pydatetime(), fh, [bbox[0] - 0.25, bbox[1] - 0.25, bbox[2] + 0.25, bbox[3] + 0.25]
        )  # pad one GFS cell
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, apcp=arr, west=t.c, north=t.f, dlon=t.a, dlat=-t.e)
    return dict(np.load(p))


def gfs_features(cfg, issue, valid, lon, lat):
    """Forecast rain (mm) between issue and valid time from the latest GFS run published at issue."""
    delay = cfg["features"]["availability_h"]["gfs_publish"]
    run = gfs_run_for(issue, delay)
    check_no_leakage([run + delay * HOUR], issue)
    fh_i, fh_v = round((issue - run) / HOUR), round((valid - run) / HOUR)
    bbox, data = tuple(cfg["aoi"]["bbox"]), cfg["paths"]["data"]

    def acc(fh):
        g = _gfs(run, fh, bbox, data)
        return (
            0.0
            if g is None
            else sample_regular(g["apcp"], float(g["west"]), float(g["north"]), float(g["dlon"]), float(g["dlat"]), lon, lat)
        )

    return dict(rain_fc_mm=np.clip(acc(fh_v) - acc(fh_i), 0, None), gfs_lead_h=fh_v + 0 * lon)


@functools.cache
def glofas_all(data):
    """All downloaded GloFAS control forecasts as one Dataset (forecast_reference_time, forecast_period, lat, lon)."""
    files = sorted((Path(data) / "glofas").glob("glofas_fc_*.nc"))
    ds = xr.open_mfdataset(files, combine="by_coords") if len(files) > 1 else xr.open_dataset(files[0])
    return ds["avg_dis"].squeeze(drop=True).load()


def glofas_climatology(cfg, train_end):
    """Per-pixel median of the 24 h lead forecast over the training forecasts issued before `train_end` only."""
    q = glofas_all(cfg["paths"]["data"])
    q24 = q.sel(forecast_period=np.timedelta64(24, "h"))
    return q24.where(q24.forecast_reference_time < np.datetime64(train_end), drop=True).median("forecast_reference_time")


def glofas_features(cfg, issue, valid, lon, lat, clim):
    """River discharge forecast near each cell for the 24 h ending at (or just before) the valid time."""
    delay = cfg["features"]["availability_h"]["glofas"]
    q = glofas_all(cfg["paths"]["data"])
    g_issue = glofas_issue_for(issue, delay)
    check_no_leakage([g_issue + delay * HOUR], issue)
    if np.datetime64(g_issue) not in q.forecast_reference_time.values:
        return dict(
            discharge_fc=np.full(lon.shape, np.nan), discharge_ratio=np.full(lon.shape, np.nan), glofas_lead_h=np.full(lon.shape, np.nan)
        )
    leads = sorted(int(p / np.timedelta64(1, "h")) for p in q.forecast_period.values)
    need = int(np.ceil((valid - g_issue) / HOUR / 24) * 24)
    lead = min([x for x in leads if x >= need] or [leads[-1]])  # beyond the last lead: use the last step (documented)
    f = q.sel(forecast_reference_time=np.datetime64(g_issue), forecast_period=np.timedelta64(lead, "h"))
    lat_ax, lon_ax = f.latitude.values, f.longitude.values
    args = (float(lon_ax.min() - 0.025), float(lat_ax.max() + 0.025), 0.05, 0.05, lon, lat)
    dis = sample_regular(f.values, *args, window=2)  # max over ~25 km: the main river reach near the cell
    ratio = dis / sample_regular(clim.values, *args, window=2)
    return dict(discharge_fc=dis, discharge_ratio=ratio, glofas_lead_h=lead + 0 * lon)


def persistence_features(cfg, labels, k, issue, lookback_days=30):
    """Last observed flood fraction available at `issue` (S1 scene + latency), its age, and the 30-day maximum."""
    delay = cfg["features"]["availability_h"]["s1_label"]
    t = pd.to_datetime(labels.time.values)
    prior = np.where((t + delay * HOUR <= issue) & (t > issue - pd.Timedelta(days=lookback_days)))[0]
    check_no_leakage(t[prior] + delay * HOUR, issue)
    shape = labels.flood_frac.shape[1:]
    last, age, mx = np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, np.nan)
    for j in sorted(prior, key=lambda j: t[j], reverse=True):
        v = labels.flood_frac.values[j]
        fill = np.isnan(last) & np.isfinite(v)
        last[fill], age[fill] = v[fill], (issue - t[j]) / HOUR
        mx = np.fmax(mx, v)
    return dict(prev_flood_frac=last, prev_flood_age_h=age, max_flood_frac_30d=mx)


# ---------------------------------------------------------------- table
def build(cfg):
    data = Path(cfg["paths"]["data"])
    labels = xr.open_dataset(data / "labels" / "labels.nc").load()
    lon, lat = cell_lonlat(labels)
    static = static_features(cfg, labels)
    test_start = min(pd.Timestamp(s) for s, _ in cfg["monsoons"]["test"])
    clim = glofas_climatology(cfg, test_start)  # training-period forecasts only
    rows = []
    for k in range(labels.sizes["scene"]):
        valid = pd.Timestamp(labels.time.values[k])
        y = labels.flood_frac.values[k]
        ok = np.isfinite(y)
        if not ok.any():
            continue
        for h in cfg["horizons_h"]:
            issue = valid - h * HOUR
            cols = (
                static
                | persistence_features(cfg, labels, k, issue)
                | imerg_features(cfg, issue, lon, lat)
                | smap_features(cfg, issue, lon, lat)
                | gfs_features(cfg, issue, valid, lon, lat)
                | glofas_features(cfg, issue, valid, lon, lat, clim)
            )
            df = pd.DataFrame({name: np.broadcast_to(v, y.shape)[ok] for name, v in cols.items()})
            iy, ix = np.nonzero(ok)
            df.insert(0, "cell_y", iy)
            df.insert(1, "cell_x", ix)
            df.insert(0, "horizon_h", h)
            df.insert(0, "issue_time", issue)
            df.insert(0, "valid_time", valid)
            df.insert(0, "split", str(labels.split.values[k]))
            df["flood_frac"] = y[ok]
            df["flooded"] = (y[ok] > cfg["labels"]["flood_frac_min"]).astype("int8")
            rows.append(df)
        print(f"scene {k + 1}/{labels.sizes['scene']} {valid:%Y-%m-%d %H:%M}: {ok.sum()} cells", flush=True)
    table = pd.concat(rows, ignore_index=True)
    num = table.select_dtypes("float64").columns
    table[num] = table[num].astype("float32")  # ~5 M rows: halve memory
    out = data / "features"
    out.mkdir(parents=True, exist_ok=True)
    table.to_pickle(out / "table.pkl")
    return table


# ---------------------------------------------------------------- v2 additions (added to the v1 table, keyed by row)
def neighbourhood_features(prev, cell_km):
    """Flooding around each cell at the last pass: mean flood fraction in 3x3 / 7x7 windows, distance to a flooded cell."""
    from scipy import ndimage

    known = np.isfinite(prev)
    filled = np.where(known, prev, 0.0)
    out = {}
    for n in (3, 7):
        w = ndimage.uniform_filter(known.astype(float), n, mode="constant")
        out[f"nbr{n}_flood_frac"] = np.where(w > 0, ndimage.uniform_filter(filled, n, mode="constant") / np.maximum(w, 1e-9), np.nan)
    wet = filled > 0.1
    out["dist_prev_flood_km"] = ndimage.distance_transform_edt(~wet) * cell_km if wet.any() else np.full(prev.shape, np.nan)
    return out


def upstream_rain_features(cfg, issue):
    """Mean observed rain over the upstream catchment box, summed over the 3 and 7 most recent IMERG days at `issue`."""
    delay = cfg["features"]["availability_h"]["imerg_daily_late"]
    days = imerg_days_available(issue, delay, 7)
    check_no_leakage(days + (24 + delay) * HOUR, issue)
    means = []
    for d in days:
        p = Path(cfg["paths"]["data"]) / "met" / "imerg_up" / f"{d:%Y%m%d}.npz"
        means.append(float(np.nanmean(np.load(p)["precip_mm"])) if p.exists() else np.nan)
    means = np.array(means)
    return {f"rain_up_{n}d_mm": float(np.nansum(means[-n:])) if np.isfinite(means[-n:]).any() else np.nan for n in (3, 7)}


def add_v2(cfg, upstream=True):
    """Add neighbourhood (and upstream-rain) columns to the v1 table; writes table_v2.pkl, leaves table.pkl untouched."""
    data = Path(cfg["paths"]["data"])
    labels = xr.open_dataset(data / "labels" / "labels.nc").load()
    t = pd.to_datetime(labels.time.values)
    cell_km = cfg["labels"]["resolution_m"] * cfg["labels"]["cell_factor"] / 1000
    table = pd.read_pickle(data / "features" / "table.pkl")
    names = ["nbr3_flood_frac", "nbr7_flood_frac", "dist_prev_flood_km"] + (["rain_up_3d_mm", "rain_up_7d_mm"] if upstream else [])
    new = {n: np.full(len(table), np.nan, dtype="float32") for n in names}
    for (valid, issue), idx in table.groupby(["valid_time", "issue_time"]).indices.items():
        k = int(np.argmin(abs(t - valid)))
        prev = persistence_features(cfg, labels, k, issue)["prev_flood_frac"]
        cols = neighbourhood_features(prev, cell_km) | (upstream_rain_features(cfg, issue) if upstream else {})
        iy, ix = table.cell_y.to_numpy()[idx], table.cell_x.to_numpy()[idx]
        for n, v in cols.items():
            new[n][idx] = v[iy, ix] if np.ndim(v) else v
    for n, v in new.items():
        table[n] = v
    table.to_pickle(data / "features" / "table_v2.pkl")
    return table[names].describe().T
