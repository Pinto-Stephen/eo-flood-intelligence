"""Data discovery and download from open catalogues (Microsoft Planetary Computer STAC)."""

import csv
import time
from pathlib import Path

import numpy as np
import odc.stac
import pandas as pd
import planetary_computer
import pystac_client
import requests
from rasterio.io import MemoryFile
from rasterio.windows import from_bounds
from shapely.geometry import box, shape

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def catalog():
    return pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)


def search(collection, bbox, start, end, query=None):
    items = catalog().search(collections=[collection], bbox=bbox, datetime=f"{start}/{end}", query=query).item_collection()
    return sorted(items, key=lambda i: i.datetime or pd.Timestamp(i.properties["start_datetime"]))


def scene_table(cfg):
    """List S1 RTC and S2 L2A scenes for the dry reference and event windows -> CSV rows."""
    bbox, ev = cfg["aoi"]["bbox"], cfg["event"]
    aoi = box(*bbox)
    cover = lambda it: round(shape(it.geometry).intersection(aoi).area / aoi.area, 2)  # noqa: E731  (fraction of AOI)
    rows = []
    for window, (start, end) in (("dry_reference", ev["dry_reference"]), ("event", ev["window"])):
        for it in search("sentinel-1-rtc", bbox, start, end):
            p = it.properties
            rows.append(
                dict(
                    window=window,
                    sensor="S1-RTC",
                    datetime_utc=p["datetime"],
                    platform=p.get("platform"),
                    orbit=p.get("sat:relative_orbit"),
                    direction=p.get("sat:orbit_state"),
                    cloud_pct="",
                    aoi_cover=cover(it),
                    id=it.id,
                )
            )
        for it in search("sentinel-2-l2a", bbox, start, end, query={"eo:cloud_cover": {"lt": 40}}):
            p = it.properties
            rows.append(
                dict(
                    window=window,
                    sensor="S2-L2A",
                    datetime_utc=p["datetime"],
                    platform=p.get("platform"),
                    orbit=p.get("sat:relative_orbit"),
                    direction="",
                    cloud_pct=round(p["eo:cloud_cover"], 1),
                    aoi_cover=cover(it),
                    id=it.id,
                )
            )
    return rows


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


# ---- raster loading (reused by detection) ----
COLLECTIONS = {  # name -> (STAC collection, assets)
    "s1": ("sentinel-1-rtc", ["vv", "vh"]),
    "s2": ("sentinel-2-l2a", ["B03", "B08", "B11", "SCL"]),
    "dem": ("cop-dem-glo-30", ["data"]),
    "jrc": ("jrc-gsw", ["occurrence"]),
    "worldcover": ("esa-worldcover", ["map"]),
}


def load(kind, cfg, start, end, resolution, items=None, query=None):
    """Load a collection over the AOI onto the config CRS grid as an xarray Dataset (one time step per day)."""
    coll, bands = COLLECTIONS[kind]
    items = items if items is not None else search(coll, cfg["aoi"]["bbox"], start, end, query=query)
    if not items:
        raise ValueError(f"no {coll} items for {start}..{end}")
    return odc.stac.load(
        items, bands=bands, bbox=cfg["aoi"]["bbox"], crs=cfg["crs"], resolution=resolution, groupby="solar_day", chunks={}
    ).compute()


def read_raster(path):
    """Single-band GeoTIFF as an in-memory DataArray; the file is closed before returning (no open handles at exit)."""
    import rioxarray

    with rioxarray.open_rasterio(path) as da:
        return da.squeeze("band", drop=True).load()


def to_db(linear):
    """Sentinel-1 RTC gamma0 (linear power) -> dB; non-positive values become NaN."""
    return 10 * np.log10(linear.where(linear > 0))


GFS_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d:%Y%m%d}/{d:%H}/atmos/gfs.t{d:%H}z.pgrb2.0p25.f{fh:03d}"


def apcp_byte_range(idx_lines, fh):
    """Byte range of the 0..fh h total-precipitation message in a GFS .idx listing (end "" = to end of file)."""
    tags = [f":APCP:surface:0-{fh} hour acc"] + ([f":APCP:surface:0-{fh // 24} day acc"] if fh % 24 == 0 else [])
    i = next(k for k, line in enumerate(idx_lines) if any(t in line for t in tags))  # whole days are labelled "0-N day acc"
    end = int(idx_lines[i + 1].split(":")[1]) - 1 if i + 1 < len(idx_lines) else ""
    return int(idx_lines[i].split(":")[1]), end


def gfs_apcp(run, fh, bbox):
    """Total precipitation (kg m-2 = mm) accumulated 0..fh h from the GFS run issued at `run` (UTC datetime).

    Only the APCP GRIB message is downloaded (HTTP byte range found via the .idx file).
    GFS longitudes run 0-360; valid as-is for eastern-hemisphere AOIs such as Assam.
    Returns (array, affine transform, issue time, valid time)."""
    url = GFS_URL.format(d=run, fh=fh)
    idx = requests.get(url + ".idx", timeout=60)
    idx.raise_for_status()
    start, end = apcp_byte_range(idx.text.splitlines(), fh)
    msg = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
    msg.raise_for_status()
    blob = msg.content
    with MemoryFile(blob) as mf, mf.open() as src:
        w = from_bounds(*bbox, transform=src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=w)
        transform = src.window_transform(w)
    return arr, transform, pd.Timestamp(run), pd.Timestamp(run) + pd.Timedelta(hours=fh)


# ---- account-based sources (credentials in ~/.netrc / _netrc and ~/.cdsapirc, never in this repo) ----
def earthdata_files(short_name, version, start, end, bbox, dest):
    """Download granules from NASA Earthdata (IMERG: GPM_3IMERGHHL v07; SMAP: SPL3SMP_E v006)."""
    import earthaccess

    for attempt in range(4):  # the Earthdata login/search endpoints time out intermittently
        try:
            earthaccess.login(strategy="netrc")
            res = earthaccess.search_data(short_name=short_name, version=version, temporal=(start, end), bounding_box=tuple(bbox))
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    Path(dest).mkdir(parents=True, exist_ok=True)
    return [Path(p) for p in earthaccess.download(res, str(dest))]


def glofas_forecast(days, leads_h, bbox, dest):
    """GloFAS v4 control forecasts of mean river discharge over the previous 24 h, issued 00 UTC on each of `days`
    (one calendar year per request; the month x day lists are a cross product, extra days are harmless)."""
    import cdsapi

    days = pd.DatetimeIndex(days)
    assert days.year.nunique() == 1, "one year per request"
    w, s, e, n = bbox
    req = {
        "system_version": ["version_4_0"],
        "forcing": ["ecmwf_ifs"],
        "product_type": ["control_forecast"],
        "timespan": ["time_mean"],
        "variable": ["average_river_discharge_in_the_last_24_hours"],
        "year": [f"{days[0]:%Y}"],
        "month": sorted({f"{d:%m}" for d in days}),
        "day": sorted({f"{d:%d}" for d in days}),
        "leadtime_hour": [str(h) for h in leads_h],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": [n, w, s, e],
    }
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    cdsapi.Client().retrieve("cems-glofas-forecast", req, str(dest))
    return Path(dest)


def has_credentials():
    """True when both Earthdata (~/.netrc or ~/_netrc) and EWDS (~/.cdsapirc) credential files exist."""
    home = Path.home()
    return ((home / ".netrc").exists() or (home / "_netrc").exists()) and (home / ".cdsapirc").exists()


def imerg_subset(precip, lat, lon, bbox):
    """Cut an IMERG field stored as (lon, lat), lat ascending, to the bbox; return a north-up (lat, lon) array in mm/h.

    Negative fill values become NaN. Also returns cell-edge bounds (w, s, e, n) for the 0.1-degree grid."""
    w, s, e, n = bbox
    mlat, mlon = (lat >= s) & (lat <= n), (lon >= w) & (lon <= e)
    out = precip[np.ix_(mlon, mlat)].T[::-1].astype("float64")
    half = 0.05
    edges = (lon[mlon][0] - half, lat[mlat][0] - half, lon[mlon][-1] + half, lat[mlat][-1] + half)
    return np.where(out < 0, np.nan, out), tuple(float(x) for x in edges)


EASE2_M09 = dict(rows=1624, cols=3856, res=9008.055210146, x0=-17367530.44516138, y0=7314540.79258289)  # EPSG:6933


def ease2_m09_axes():
    """Latitude of every row and longitude of every column of the global EASE-Grid 2.0 9 km grid (cell centres)."""
    from pyproj import Transformer

    g, t = EASE2_M09, Transformer.from_crs("EPSG:6933", "EPSG:4326", always_xy=True)
    x = g["x0"] + (np.arange(g["cols"]) + 0.5) * g["res"]
    y = g["y0"] - (np.arange(g["rows"]) + 0.5) * g["res"]
    lon, _ = t.transform(x, np.zeros_like(x))
    _, lat = t.transform(np.zeros_like(y), y)
    return lat, lon


def smap_subset(sm, bbox):
    """Cut a SMAP L3 Enhanced (9 km EASE-2) field to the bbox on the fixed grid; fill values (<0) become NaN.

    Uses grid geometry, not the file's lat/lon fields, which are filled only where a retrieval exists."""
    assert sm.shape == (EASE2_M09["rows"], EASE2_M09["cols"]), sm.shape
    w, s, e, n = bbox
    lat, lon = ease2_m09_axes()
    out = sm[np.ix_((lat >= s) & (lat <= n), (lon >= w) & (lon <= e))].astype("float64")
    return np.where(out < 0, np.nan, out)


# ---- streamed daily meteorology (only the AOI chunks are read; files are 30-660 MB globally) ----
MET = {  # product -> (Earthdata short name, version)
    "imerg": ("GPM_3IMERGDL", "07"),  # IMERG Late daily precipitation (mm/day)
    "smap": ("SPL3SMP_E", "006"),  # SMAP L3 Enhanced soil moisture (m3/m3), AM and PM passes
    "imerg_up": ("GPM_3IMERGDL", "07"),  # same product, cut to the upstream catchment box (features.upstream_bbox)
}


def met_day(product, day, bbox, dest):
    """Stream one day of IMERG or SMAP, cut to the bbox, save as a small .npz; returns the path (None if no granule)."""
    import earthaccess
    import h5py

    short_name, version = MET[product]
    for attempt in range(4):
        try:
            earthaccess.login(strategy="netrc")
            res = earthaccess.search_data(short_name=short_name, version=version, temporal=(day, day))
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    if not res:
        return None
    with h5py.File(earthaccess.open(res[:1])[0]) as h:
        if product.startswith("imerg"):
            arr, _ = imerg_subset(h["precipitation"][0], h["lat"][:], h["lon"][:], bbox)
            out = dict(precip_mm=arr.astype("float32"))
        else:
            lat, lon = ease2_m09_axes()
            r = np.where((lat >= bbox[1]) & (lat <= bbox[3]))[0]
            c = np.where((lon >= bbox[0]) & (lon <= bbox[2]))[0]
            am = h["Soil_Moisture_Retrieval_Data_AM/soil_moisture"][r[0] : r[-1] + 1, c[0] : c[-1] + 1]
            pm = h["Soil_Moisture_Retrieval_Data_PM/soil_moisture_pm"][r[0] : r[-1] + 1, c[0] : c[-1] + 1]
            out = dict(sm_am=np.where(am < 0, np.nan, am).astype("float32"), sm_pm=np.where(pm < 0, np.nan, pm).astype("float32"))
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **out)
    return Path(dest)


def met_job(args, timeout_s=300):
    """Process-pool wrapper for met_day with a wall-clock limit.

    earthaccess builds its own HTTP session, so no socket timeout can be passed in; a stalled read once hung a
    run for 35 min. The read runs in a daemon thread instead: if it is not done in `timeout_s` the day is reported
    as failed and the worker moves on (a rerun retries missing days only)."""
    import threading

    product, day, bbox, dest = args
    out = {}

    def work():
        try:
            out["path"] = met_day(product, day, bbox, dest)
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        return f"{product} {day}: FAILED timeout after {timeout_s} s"
    return f"{product} {day}: FAILED {out['error']}" if "error" in out else f"{product} {day}: {out['path']}"
