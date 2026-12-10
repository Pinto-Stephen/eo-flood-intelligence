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
from shapely.geometry import box, shape
from rasterio.io import MemoryFile
from rasterio.windows import from_bounds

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
            rows.append(dict(window=window, sensor="S1-RTC", datetime_utc=p["datetime"], platform=p.get("platform"),
                             orbit=p.get("sat:relative_orbit"), direction=p.get("sat:orbit_state"), cloud_pct="", aoi_cover=cover(it), id=it.id))
        for it in search("sentinel-2-l2a", bbox, start, end, query={"eo:cloud_cover": {"lt": 40}}):
            p = it.properties
            rows.append(dict(window=window, sensor="S2-L2A", datetime_utc=p["datetime"], platform=p.get("platform"),
                             orbit=p.get("sat:relative_orbit"), direction="", cloud_pct=round(p["eo:cloud_cover"], 1), aoi_cover=cover(it), id=it.id))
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
    "s2": ("sentinel-2-l2a", ["B03", "B08", "SCL"]),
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
    return odc.stac.load(items, bands=bands, bbox=cfg["aoi"]["bbox"], crs=cfg["crs"],
                         resolution=resolution, groupby="solar_day", chunks={}).compute()


def to_db(linear):
    """Sentinel-1 RTC gamma0 (linear power) -> dB; non-positive values become NaN."""
    return 10 * np.log10(linear.where(linear > 0))


GFS_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d:%Y%m%d}/{d:%H}/atmos/gfs.t{d:%H}z.pgrb2.0p25.f{fh:03d}"


def apcp_byte_range(idx_lines, fh):
    """Byte range of the 0..fh h total-precipitation message in a GFS .idx listing (end "" = to end of file)."""
    tags = [f":APCP:surface:0-{fh} hour acc"] + ([f":APCP:surface:0-{fh // 24} day acc"] if fh % 24 == 0 else [])
    i = next(k for k, l in enumerate(idx_lines) if any(t in l for t in tags))  # whole days are labelled "0-N day acc"
    end = int(idx_lines[i + 1].split(":")[1]) - 1 if i + 1 < len(idx_lines) else ""
    return int(idx_lines[i].split(":")[1]), end


def gfs_apcp(run, fh, bbox):
    """Total precipitation (kg m-2 = mm) accumulated 0..fh h from the GFS run issued at `run` (UTC datetime).

    Only the APCP GRIB message is downloaded (HTTP byte range found via the .idx file).
    Returns (array, affine transform, issue time, valid time)."""
    url = GFS_URL.format(d=run, fh=fh)
    start, end = apcp_byte_range(requests.get(url + ".idx", timeout=60).text.splitlines(), fh)
    blob = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120).content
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


def glofas_forecast(day, leads_h, bbox, dest):
    """GloFAS v4 control forecast of 24 h river discharge issued at 00 UTC on `day` (EWDS)."""
    import cdsapi
    w, s, e, n = bbox
    req = {"system_version": ["version_4_0"], "forcing": ["ecmwf_ifs"], "product_type": ["control_forecast"],
           "timespan": ["time_mean"], "variable": ["average_river_discharge_in_the_last_24_hours"], "year": [f"{day:%Y}"], "month": [f"{day:%m}"], "day": [f"{day:%d}"],
           "leadtime_hour": [str(h) for h in leads_h], "data_format": "netcdf", "download_format": "unarchived", "area": [n, w, s, e]}
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    cdsapi.Client().retrieve("cems-glofas-forecast", req, str(dest))
    return Path(dest)
