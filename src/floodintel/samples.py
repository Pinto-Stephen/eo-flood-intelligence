"""Phase 1 data-readiness check: load a small sample of every anonymous dataset, verify georeferencing,
save GeoTIFFs (data/samples, git-ignored), a JSON summary and a quicklook figure (outputs/)."""
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
