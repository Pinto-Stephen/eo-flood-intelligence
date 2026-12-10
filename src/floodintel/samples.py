"""Phase 1 data-readiness check: load a small sample of every dataset, verify georeferencing, and save
GeoTIFFs (data/samples, git-ignored), a JSON summary and quicklook figures (outputs/)."""

import json
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pandas as pd
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr

from . import fetch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after backend selection)


def _row(layer, source, time, crs, arr, resolution_m, bounds):
    """One line of outputs/inventory/samples.json: what was loaded, where it sits and its value range."""
    v = np.asarray(arr, dtype="float64")
    return dict(
        layer=layer,
        source=source,
        time=time,
        crs=crs,
        shape=list(v.shape),
        resolution_m=resolution_m,
        bounds=[round(float(b), 3) for b in bounds],
        nodata_frac=round(float(np.isnan(v).mean()), 3),
        min=round(float(np.nanmin(v)), 3),
        max=round(float(np.nanmax(v)), 3),
    )


def _da_row(da, layer, source, time):
    return _row(layer, source, time, str(da.rio.crs), da.values, [abs(r) for r in da.rio.resolution()], da.rio.bounds())


def open_samples(cfg, data):
    """Planetary Computer rasters on one grid (S1, S2, DEM, JRC, WorldCover) plus a GFS forecast; no account needed."""
    sc, res = cfg["samples"], cfg["samples"]["resolution_m"]
    layers, rows = {}, []

    def keep(da, name, source, time):
        da.rio.to_raster(data / f"{name}.tif")
        layers[name] = da
        rows.append(_da_row(da, name, source, time))

    for name, (start, end) in (("s1_vv_db_pre", sc["s1_pre"]), ("s1_vv_db_event", sc["s1_event"])):
        ds = fetch.load("s1", cfg, start, end, res)
        keep(fetch.to_db(ds.vv.isel(time=0)), name, "Sentinel-1 RTC (Planetary Computer)", str(ds.time.values[0])[:19])

    s2 = fetch.load("s2", cfg, sc["s2_day"], sc["s2_day"], res, query={"eo:cloud_cover": {"lt": 40}})
    green, nir = (s2[b].isel(time=0).astype("float32") for b in ("B03", "B08"))
    keep(((green - nir) / (green + nir)).where((green + nir) > 0), "s2_ndwi", "Sentinel-2 L2A (Planetary Computer)", sc["s2_day"])

    for kind, name, var in (("dem", "dem", "data"), ("jrc", "jrc_occurrence", "occurrence"), ("worldcover", "worldcover", "map")):
        ds = fetch.load(kind, cfg, "2000-01-01", "2030-01-01", res)
        da = ds[var].isel(time=-1) if "time" in ds.dims else ds[var]  # latest version (WorldCover 2021)
        nodata = ds[var].attrs.get("nodata", -32767)
        keep(da.astype("float32").where(da != nodata), name, f"{fetch.COLLECTIONS[kind][0]} (Planetary Computer)", "static")

    run, fh = pd.Timestamp(sc["gfs_run"]), sc["gfs_hours"]
    arr, t, issue, valid = fetch.gfs_apcp(run, fh, cfg["aoi"]["bbox"])
    bounds = (t.c, t.f + t.e * arr.shape[0], t.c + t.a * arr.shape[1], t.f)
    rows.append(
        _row(
            f"gfs_apcp_0_{fh}h",
            "NOAA GFS 0.25 deg (AWS open data)",
            f"issue {issue}, valid {valid}",
            "EPSG:4326 (0-360 lon)",
            arr,
            [0.25, 0.25],
            bounds,
        )
    )
    return layers, rows, (f"GFS APCP 0-{fh} h (mm), issued {issue:%Y-%m-%d %H}Z", arr, "YlGnBu")


def account_samples(cfg, data):
    """IMERG and SMAP (NASA Earthdata) and GloFAS (ECMWF EWDS); needs ~/.netrc (or _netrc) and ~/.cdsapirc."""
    sc, bbox = cfg["samples"], cfg["aoi"]["bbox"]
    rows, panels = [], []

    t0 = pd.Timestamp(sc["imerg_halfhour"])
    f = fetch.earthdata_files(
        "GPM_3IMERGHHL",
        "07",
        f"{t0:%Y-%m-%dT%H:%M:%S}",
        f"{t0 + pd.Timedelta(minutes=29, seconds=59):%Y-%m-%dT%H:%M:%S}",
        bbox,
        data / "imerg",
    )[0]
    with h5py.File(f) as h:
        pr, edges = fetch.imerg_subset(h["Grid/precipitation"][0], h["Grid/lat"][:], h["Grid/lon"][:], bbox)
    rows.append(
        _row(
            "imerg_late_precip",
            "NASA GPM IMERG Late V07 (GES DISC)",
            f"{t0} + 30 min UTC (available ~14 h later)",
            "EPSG:4326",
            pr,
            [0.1, 0.1],
            edges,
        )
    )
    panels.append((f"IMERG Late precip (mm/h), {t0:%d %b %Y %H:%M}Z", pr, "YlGnBu"))

    day = sc["smap_day"]
    f = fetch.earthdata_files("SPL3SMP_E", "006", day, day, bbox, data / "smap")[0]
    with h5py.File(f) as h:
        sm = fetch.smap_subset(h["Soil_Moisture_Retrieval_Data_PM/soil_moisture_pm"][:], bbox)
    rows.append(
        _row(
            "smap_soil_moisture_pm",
            "NASA SMAP L3 Enhanced SPL3SMP_E v006 (NSIDC)",
            f"{day} PM pass (~18:00 local); AOI coverage varies 0-95% per pass",
            "EASE-Grid 2.0 (EPSG:6933)",
            sm,
            [9000, 9000],
            bbox,
        )
    )
    panels.append((f"SMAP soil moisture (m3/m3), {day} PM", sm, "BrBG"))

    issue = pd.Timestamp(sc["glofas_issue"])
    p = data / "glofas" / f"glofas_{issue:%Y%m%d}.nc"
    if not p.exists():
        fetch.glofas_forecast([issue], sc["glofas_leads_h"], bbox, p)
    with xr.open_dataset(p) as d:
        q = d["avg_dis"].squeeze()
        leads = [int(x / np.timedelta64(1, "h")) for x in d.forecast_period.values]
        bounds = (d.longitude.min(), d.latitude.min(), d.longitude.max(), d.latitude.max())
        rows.append(
            _row(
                "glofas_discharge_fc",
                "Copernicus GloFAS v4 control forecast (EWDS)",
                f"issue {issue:%Y-%m-%d} 00Z, valid +{leads} h",
                "EPSG:4326",
                q.values,
                [0.05, 0.05],
                bounds,
            )
        )
        last = q.isel(forecast_period=-1).values
    panels.append(
        (f"GloFAS discharge +{leads[-1]} h (log10 m3/s), issued {issue:%d %b %Y}", np.log10(np.where(last > 1, last, np.nan)), "viridis")
    )
    return rows, panels


def run(cfg):
    data, out = Path(cfg["paths"]["data"]) / "samples", Path(cfg["paths"]["outputs"])
    for d in (data, out / "inventory", out / "figures"):
        d.mkdir(parents=True, exist_ok=True)

    layers, rows, gfs_panel = open_samples(cfg, data)
    cmaps = {
        "s1_vv_db_pre": "gray",
        "s1_vv_db_event": "gray",
        "s2_ndwi": "RdBu",
        "dem": "terrain",
        "jrc_occurrence": "Blues",
        "worldcover": "tab20",
    }
    fig, ax = plt.subplots(2, 4, figsize=(18, 7))
    for a, (name, da) in zip(ax.flat, layers.items(), strict=False):
        da.plot(ax=a, cmap=cmaps[name], robust=True, add_labels=False)
        a.set_title(name)
        a.set_aspect("equal")
    title, arr, cmap = gfs_panel
    fig.colorbar(ax.flat[6].imshow(arr, cmap=cmap), ax=ax.flat[6])
    ax.flat[6].set_title(title)
    ax.flat[7].axis("off")
    fig.suptitle(f"Phase 1 readiness samples, central Assam ({cfg['crs']} at {cfg['samples']['resolution_m']} m; GFS native 0.25 deg)")
    fig.tight_layout()
    fig.savefig(out / "figures" / "phase1_samples.png", dpi=80)

    if fetch.has_credentials():
        acc_rows, panels = account_samples(cfg, data)
        rows += acc_rows
        fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
        for a, (title, arr, cmap) in zip(ax, panels, strict=True):
            fig.colorbar(a.imshow(arr, cmap=cmap), ax=a)
            a.set_title(title, fontsize=10)
        fig.suptitle("Phase 1 readiness samples (account-based sources), central Assam AOI, native grids")
        fig.tight_layout()
        fig.savefig(out / "figures" / "phase1_samples_accounts.png", dpi=80)
    else:
        print("IMERG/SMAP/GloFAS samples skipped: no Earthdata (~/.netrc) or EWDS (~/.cdsapirc) credentials")

    (out / "inventory" / "samples.json").write_text(json.dumps(rows, indent=1))
    return rows
