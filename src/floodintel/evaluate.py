"""Phase 2 evaluation: Sentinel-1 water/flood map vs an independent same-day Sentinel-2 water map."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from . import detect, fetch

S2_INVALID_SCL = [0, 1, 3, 8, 9, 10]  # no data, saturated, cloud shadow, cloud medium/high, cirrus


def scores(pred, ref):
    """Binary agreement statistics; pred and ref are boolean arrays over the evaluated pixels."""
    tp, fp, fn, tn = (int(np.sum(a)) for a in (pred & ref, pred & ~ref, ~pred & ref, ~pred & ~ref))
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=round(p, 3),
        recall=round(r, 3),
        f1=round(2 * p * r / (p + r), 3) if p + r else float("nan"),
        iou=round(tp / (tp + fp + fn), 3) if tp + fp + fn else float("nan"),
        overall_accuracy=round((tp + tn) / (tp + fp + fn + tn), 3),
    )


def s2_water(cfg, date, template, res):
    """Sentinel-2 water on `date`: MNDWI = (green - SWIR1) / (green + SWIR1) > 0 (Xu 2006), cloud-masked with SCL.

    MNDWI rather than NDWI: the monsoon Brahmaputra is very turbid, sediment raises NIR reflectance and pushes
    NDWI below zero over open water, while SWIR stays low over water regardless of turbidity."""
    s2 = fetch.load("s2", cfg, date, date, res, query={"eo:cloud_cover": {"lt": 40}}).isel(time=0)
    s2 = s2.rio.write_crs(cfg["crs"]).rio.reproject_match(template)
    green, swir, scl = (s2[b].values.astype("float64") for b in ("B03", "B11", "SCL"))
    mndwi = np.where(green + swir > 0, (green - swir) / (green + swir), np.nan)
    valid = np.isfinite(mndwi) & ~np.isin(scl, S2_INVALID_SCL)
    return mndwi > 0, valid, mndwi


def evaluate(cfg, date, orbit, s2_date, res=None, n_points=500, seed=0):
    res = res or cfg["detection"]["resolution_m"]
    tag = f"{date}_o{orbit}" + ("" if res == cfg["detection"]["resolution_m"] else f"_{res}m")
    classes = fetch.read_raster(Path(cfg["paths"]["data"]) / "detection" / f"flood_classes_{tag}.tif")
    s2_wet, s2_ok, mndwi = s2_water(cfg, s2_date, classes, res)
    c = classes.values
    evaluated = s2_ok & ~np.isin(c, [detect.MASKED, detect.NODATA])
    s1_wet = np.isin(c, [detect.PERM, detect.FLOOD])

    # "new water" in S2 uses the same notion of before-water as the detector: present in the dry-season S1 median
    # or JRC permanent water (class PERM marks pixels that were water before AND are water now).
    jrc = fetch.load("jrc", cfg, "2000-01-01", "2030-01-01", res).occurrence.isel(time=-1).values
    pre, _ = detect.dry_reference(cfg, orbit, res, int(date[:4]))
    thr = json.loads((Path(cfg["paths"]["outputs"]) / "detection" / f"stats_{tag}.json").read_text())["water_threshold_db"]
    before = (pre.values < thr) | ((jrc >= cfg["detection"]["perm_occurrence"]) & (jrc <= 100))
    result = dict(
        date=date,
        orbit=orbit,
        resolution_m=res,
        s2_date=s2_date,
        reference="Sentinel-2 L2A MNDWI (B03, B11) > 0, SCL cloud/shadow masked",
        evaluated_km2=round(float(evaluated.sum() * res * res / 1e6), 1),
        all_water=scores(s1_wet[evaluated], s2_wet[evaluated]),
        new_water_flood=scores((c == detect.FLOOD)[evaluated & ~before], (s2_wet & ~before)[evaluated & ~before]),
    )

    # stratified point sample (half S1-water, half S1-dry) for transparency: every point is released with both labels
    rng = np.random.default_rng(seed)
    rows, cols = [], []
    for stratum in (s1_wet & evaluated, ~s1_wet & evaluated):
        r, k = np.nonzero(stratum)
        pick = rng.choice(r.size, min(n_points // 2, r.size), replace=False)
        rows += list(r[pick])
        cols += list(k[pick])
    x, y = classes.x.values[cols], classes.y.values[rows]
    lon, lat = Transformer.from_crs(cfg["crs"], "EPSG:4326", always_xy=True).transform(x, y)
    pts = pd.DataFrame(
        dict(
            lon=np.round(lon, 5),
            lat=np.round(lat, 5),
            s1_class=c[rows, cols],
            s1_water=s1_wet[rows, cols].astype(int),
            s2_mndwi=np.round(mndwi[rows, cols], 3),
            s2_water=s2_wet[rows, cols].astype(int),
        )
    )
    out = Path(cfg["paths"]["outputs"]) / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    pts.to_csv(out / f"points_{tag}.csv", index=False)
    result["points"] = dict(n=len(pts), **scores(pts.s1_water.values == 1, pts.s2_water.values == 1))
    (out / f"detection_vs_s2_{tag}.json").write_text(json.dumps(result, indent=1))
    return result


def run(cfg):
    """Detect, then score against Sentinel-2, for every validation pair in the config."""
    out = []
    for date, orbit, s2_date in cfg["detection"]["validation"]:
        detect.detect(cfg, date, orbit)
        out.append(evaluate(cfg, date, orbit, s2_date))
    return out


def sensitivity(cfg, drops=(-1.5, -2.0, -3.0), res=60):
    """Flood-detection skill vs the change threshold on the first validation pair (coarse grid for speed)."""
    import copy

    date, orbit, s2_date = cfg["detection"]["validation"][0]
    rows = []
    for drop in drops:
        c = copy.deepcopy(cfg)
        c["detection"]["drop_db"] = drop
        s = detect.detect(c, date, orbit, res=res)
        r = evaluate(c, date, orbit, s2_date, res=res)
        rows.append(
            dict(
                drop_db=drop,
                resolution_m=res,
                flood_km2=s["flood_km2"],
                **{f"new_{k}": r["new_water_flood"][k] for k in ("precision", "recall", "f1", "iou")},
                all_water_f1=r["all_water"]["f1"],
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(Path(cfg["paths"]["outputs"]) / "evaluation" / "sensitivity_drop_db.csv", index=False)
    return df


def zoom_figure(cfg, tag, lonlat_box, title, name):
    """Zoom of a detection over a lon/lat box (for side-by-side reading with a reference map, e.g. NRSC/NDEM)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    da = fetch.read_raster(Path(cfg["paths"]["data"]) / "detection" / f"flood_classes_{tag}.tif")
    z = da.rio.clip_box(*lonlat_box, crs="EPSG:4326").rio.reproject("EPSG:4326", nodata=detect.NODATA)
    shown = np.where(z.values == detect.NODATA, 4, z.values)
    fig, ax = plt.subplots(figsize=(10, 6))
    ext = [float(z.x.min()), float(z.x.max()), float(z.y.min()), float(z.y.max())]
    ax.imshow(
        shown,
        cmap=ListedColormap(["#f2efe6", "#1f4e9c", "#e8412c", "#9a9a9a", "white"]),
        vmin=0,
        vmax=4,
        extent=ext,
        interpolation="nearest",
    )
    ax.set_xlabel("longitude (°E)")
    ax.set_ylabel("latitude (°N)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    out = Path(cfg["paths"]["outputs"]) / "evaluation" / name
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out
