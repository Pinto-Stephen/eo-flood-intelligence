"""Phase 1 data-readiness check: load a small sample of every anonymous dataset, verify georeferencing,
save GeoTIFFs (data/samples, git-ignored), a JSON summary and a quicklook figure (outputs/)."""
import json
from datetime import date, datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py
import numpy as np
import rioxarray  # noqa: F401  (registers .rio accessor)

from . import fetch

RES = 100  # m; coarse on purpose, this is a readiness sample


def describe(da, name, source, when):
    v = da.values.astype("float64")
    return dict(layer=name, source=source, time=when, crs=str(da.rio.crs), shape=list(da.shape),
                resolution_m=[abs(r) for r in da.rio.resolution()], bounds=[round(b, 1) for b in da.rio.bounds()],
                nodata_frac=round(float(np.isnan(v).mean()), 3),
                min=round(float(np.nanmin(v)), 2), max=round(float(np.nanmax(v)), 2))


def run(cfg):
    data, out = Path(cfg["paths"]["data"]) / "samples", Path(cfg["paths"]["outputs"])
    data.mkdir(parents=True, exist_ok=True)
    layers, rows = {}, []

    def keep(da, name, source, when):
        da.rio.to_raster(data / f"{name}.tif")
        layers[name] = da
        rows.append(describe(da, name, source, when))

    for name, (start, end) in {"s1_vv_db_pre": ("2024-04-01", "2024-04-06"), "s1_vv_db_event": ("2024-07-04", "2024-07-04")}.items():
        ds = fetch.load("s1", cfg, start, end, RES)
        keep(fetch.to_db(ds.vv.isel(time=0)), name, "Sentinel-1 RTC (Planetary Computer)", str(ds.time.values[0])[:19])
    s2 = fetch.load("s2", cfg, "2024-05-25", "2024-05-25", RES, query={"eo:cloud_cover": {"lt": 40}})
    g, n = s2.B03.isel(time=0).astype("float32"), s2.B08.isel(time=0).astype("float32")
    keep(((g - n) / (g + n)).where((g + n) > 0), "s2_ndwi", "Sentinel-2 L2A (Planetary Computer)", "2024-05-25")
    for kind, name, var in (("dem", "dem", "data"), ("jrc", "jrc_occurrence", "occurrence"), ("worldcover", "worldcover", "map")):
        ds = fetch.load(kind, cfg, "2000-01-01", "2030-01-01", RES)
        da = ds[var].isel(time=-1) if "time" in ds.dims else ds[var]  # latest version (WorldCover 2021)
        keep(da.astype("float32").where(da != ds[var].attrs.get("nodata", -32767)), name,
             f"{fetch.COLLECTIONS[kind][0]} (Planetary Computer)", "static")

    run_t, fh = datetime(2024, 7, 1, 0), 72
    arr, transform, issue, valid = fetch.gfs_apcp(run_t, fh, cfg["aoi"]["bbox"])
    rows.append(dict(layer="gfs_apcp_0_72h", source="NOAA GFS 0.25 deg (AWS open data)", time=f"issue {issue}, valid {valid}",
                     crs="EPSG:4326 (0-360 lon)", shape=list(arr.shape), resolution_m=["~27800", "~27800"],
                     bounds=[round(v, 2) for v in (transform.c, transform.f + transform.e * arr.shape[0], transform.c + transform.a * arr.shape[1], transform.f)],
                     nodata_frac=0.0, min=round(float(arr.min()), 1), max=round(float(arr.max()), 1)))

    try:
        rows += account_samples(cfg, data, out)
    except Exception as e:  # no Earthdata/EWDS credentials: open-data samples still stand
        print(f"account-based samples skipped: {e}")

    (out / "inventory").mkdir(parents=True, exist_ok=True)
    (out / "inventory" / "samples.json").write_text(json.dumps(rows, indent=1))
    fig, ax = plt.subplots(2, 4, figsize=(18, 7))
    cmaps = {"s1_vv_db_pre": "gray", "s1_vv_db_event": "gray", "s2_ndwi": "RdBu", "dem": "terrain", "jrc_occurrence": "Blues", "worldcover": "tab20"}
    for a, (name, da) in zip(ax.flat, layers.items()):
        da.plot(ax=a, cmap=cmaps[name], robust=True, add_labels=False)
        a.set_title(name); a.set_aspect("equal")
    im = ax.flat[6].imshow(arr, cmap="YlGnBu"); fig.colorbar(im, ax=ax.flat[6]); ax.flat[6].set_title(f"GFS APCP 0-{fh} h (mm), issued {issue:%Y-%m-%d %H}Z")
    ax.flat[7].axis("off")
    fig.suptitle("Phase 1 readiness samples, central Assam (EPSG:32646 at 100 m; GFS native 0.25 deg)")
    fig.tight_layout()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figures" / "phase1_samples.png", dpi=80)
    return rows


def _box(lat, lon, bbox):
    w, s, e, n = bbox
    return (lat >= s) & (lat <= n), (lon >= w) & (lon <= e)


def account_samples(cfg, data, out):
    """IMERG (Earthdata), SMAP (Earthdata) and GloFAS (EWDS) samples; needs ~/.netrc and ~/.cdsapirc."""
    bbox, rows, panels = cfg["aoi"]["bbox"], [], []

    f = fetch.earthdata_files("GPM_3IMERGHHL", "07", "2024-07-03T00:00:00", "2024-07-03T00:29:59", bbox, data / "imerg")[0]
    with h5py.File(f) as h:
        lat, lon = h["Grid/lat"][:], h["Grid/lon"][:]
        mlat, mlon = _box(lat, lon, bbox)
        pr = h["Grid/precipitation"][0][np.ix_(mlon, mlat)].T[::-1]  # (lon, lat) -> north-up (lat, lon)
    pr = np.where(pr < 0, np.nan, pr)
    rows.append(dict(layer="imerg_late_precip", source="NASA GPM IMERG Late V07 (GES DISC)", time="2024-07-03 00:00-00:30 UTC (available ~14 h later)",
                     crs="EPSG:4326", shape=list(pr.shape), resolution_m=["~11000", "~11000"], bounds=[float(lon[mlon][0]), float(lat[mlat][0]), float(lon[mlon][-1]), float(lat[mlat][-1])],
                     nodata_frac=round(float(np.isnan(pr).mean()), 3), min=round(float(np.nanmin(pr)), 2), max=round(float(np.nanmax(pr)), 2)))
    panels.append(("IMERG Late precip (mm/h), 3 Jul 2024 00:00Z", pr, "YlGnBu"))

    f = fetch.earthdata_files("SPL3SMP_E", "006", "2024-07-02", "2024-07-02", bbox, data / "smap")[0]
    with h5py.File(f) as h:  # PM pass: 95% of AOI valid on 2 Jul (AM: 3%)
        g = h["Soil_Moisture_Retrieval_Data_PM"]
        sm = g["soil_moisture_pm"][:]
        lat = np.nanmax(np.where(g["latitude_pm"][:] < -900, np.nan, g["latitude_pm"][:]), axis=1)  # lat/lon are filled only
        lon = np.nanmax(np.where(g["longitude_pm"][:] < -900, np.nan, g["longitude_pm"][:]), axis=0)  # where retrieved: use row/col max
    sm = sm[np.ix_((lat >= bbox[1]) & (lat <= bbox[3]), (lon >= bbox[0]) & (lon <= bbox[2]))]
    sm = np.where(sm < 0, np.nan, sm)
    rows.append(dict(layer="smap_soil_moisture_pm", source="NASA SMAP L3 Enhanced SPL3SMP_E v006 (NSIDC)", time="2024-07-02 PM overpass (~18:00 local); AOI coverage varies 0-95% per pass",
                     crs="EASE-Grid 2.0 global (EPSG:6933)", shape=list(sm.shape), resolution_m=[9000, 9000], bounds=[float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],
                     nodata_frac=round(float(np.isnan(sm).mean()), 3), min=round(float(np.nanmin(sm)), 3), max=round(float(np.nanmax(sm)), 3)))
    panels.append(("SMAP soil moisture (m3/m3), 2 Jul 2024 PM", sm, "BrBG"))

    p = data / "glofas" / "glofas_20240701.nc"
    if not p.exists():
        fetch.glofas_forecast(date(2024, 7, 1), [24, 48, 72], bbox, p)
    import xarray as xr
    with xr.open_dataset(p) as d:
        q = d["avg_dis"].squeeze()
        q72 = q.isel(forecast_period=-1).values
        rows.append(dict(layer="glofas_discharge_fc", source="Copernicus GloFAS v4 control forecast (EWDS)",
                         time=f"issue 2024-07-01 00Z, valid +{[int(x / np.timedelta64(1, 'h')) for x in d.forecast_period.values]} h",
                         crs="EPSG:4326", shape=list(q.shape), resolution_m=["~5500", "~5500"],
                         bounds=[float(d.longitude.min()), float(d.latitude.min()), float(d.longitude.max()), float(d.latitude.max())],
                         nodata_frac=round(float(np.isnan(q.values).mean()), 3), min=round(float(np.nanmin(q.values)), 1), max=round(float(np.nanmax(q.values)), 1)))
    panels.append(("GloFAS discharge fc +72 h (m3/s, log10), issued 1 Jul 2024", np.log10(np.where(q72 > 1, q72, np.nan)), "viridis"))

    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    for a, (title, arr, cmap) in zip(ax, panels):
        fig.colorbar(a.imshow(arr, cmap=cmap), ax=a); a.set_title(title, fontsize=10)
    fig.suptitle("Phase 1 readiness samples (account-based sources), central Assam AOI, native grids")
    fig.tight_layout(); fig.savefig(out / "figures" / "phase1_samples_accounts.png", dpi=80)
    return rows
