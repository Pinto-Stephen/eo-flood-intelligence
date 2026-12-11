"""Phase 3 targets: observed flood fraction on a ~1 km grid for every Sentinel-1 scene of the 2023-2025 monsoons.

Each scene is classified with the Phase 2 detector (src/floodintel/detect.py) on a coarser grid, then aggregated
to cells of `cell_factor` x `resolution_m` metres. Per-scene results are cached so an interrupted run resumes.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from . import detect, fetch


def scene_list(cfg):
    """One row per (acquisition date, relative orbit) in the train and test monsoon windows."""
    rows = []
    for split in ("train", "test"):
        for start, end in cfg["monsoons"][split]:
            for it in fetch.search("sentinel-1-rtc", cfg["aoi"]["bbox"], start, end):
                rows.append(dict(split=split, date=str(it.datetime.date()), orbit=it.properties["sat:relative_orbit"], time=it.datetime))
    df = pd.DataFrame(rows)
    # a pass over the AOI is split into frames: keep the first frame time for each (date, orbit)
    return df.groupby(["split", "date", "orbit"], as_index=False)["time"].min().sort_values("time").reset_index(drop=True)


def aggregate(classes, factor):
    """Counts per cell of `factor` x `factor` pixels: flood, pre-event water and valid (imaged, not masked) pixels."""
    h, w = (n // factor * factor for n in classes.shape)
    c = classes[:h, :w].reshape(h // factor, factor, w // factor, factor)
    valid = ~np.isin(c, [detect.MASKED, detect.NODATA])
    return ((c == detect.FLOOD).sum((1, 3)), (c == detect.PERM).sum((1, 3)), valid.sum((1, 3)))


def build(cfg):
    lc = cfg["labels"]
    res, f = lc["resolution_m"], lc["cell_factor"]
    cache = Path(cfg["paths"]["data"]) / "labels" / "scenes"
    cache.mkdir(parents=True, exist_ok=True)
    scenes = scene_list(cfg)
    for i, s in scenes.iterrows():
        path = cache / f"{s.date}_o{s.orbit}.npz"
        if path.exists():
            continue
        try:
            classes, event, *_ = detect.classify_scene(cfg, s.date, int(s.orbit), res)
        except ValueError as e:  # e.g. no dry-season scenes for this orbit and year
            print(f"skip {s.date} o{s.orbit}: {e}")
            continue
        flood, perm, valid = aggregate(classes, f)
        x = event.x.values[: flood.shape[1] * f].reshape(-1, f).mean(1)
        y = event.y.values[: flood.shape[0] * f].reshape(-1, f).mean(1)
        np.savez_compressed(path, flood=flood.astype("uint16"), perm=perm.astype("uint16"), valid=valid.astype("uint16"), x=x, y=y)
        print(f"[{i + 1}/{len(scenes)}] {s.date} o{s.orbit}: flood cells {(flood > lc['flood_frac_min'] * valid).sum()}", flush=True)
    return combine(cfg, scenes)


def combine(cfg, scenes):
    """Stack cached scenes into data/labels/labels.nc (dims: scene, y, x) and write a small summary to outputs/."""
    lc = cfg["labels"]
    cache = Path(cfg["paths"]["data"]) / "labels" / "scenes"
    have = [s for _, s in scenes.iterrows() if (cache / f"{s.date}_o{s.orbit}.npz").exists()]
    arrs = [np.load(cache / f"{s.date}_o{s.orbit}.npz") for s in have]
    npx = lc["cell_factor"] ** 2
    valid = np.stack([a["valid"] for a in arrs]) / npx
    flood = np.stack([a["flood"] for a in arrs]).astype("float32")
    perm = np.stack([a["perm"] for a in arrs]).astype("float32")
    with np.errstate(invalid="ignore", divide="ignore"):
        ff = np.where(valid >= lc["min_valid_frac"], flood / (valid * npx), np.nan)
        pf = np.where(valid >= lc["min_valid_frac"], perm / (valid * npx), np.nan)
    ds = xr.Dataset(
        dict(
            flood_frac=(("scene", "y", "x"), ff.astype("float32")),
            perm_frac=(("scene", "y", "x"), pf.astype("float32")),
            valid_frac=(("scene", "y", "x"), valid.astype("float32")),
        ),
        coords=dict(
            time=("scene", pd.to_datetime([s.time for s in have]).tz_localize(None)),
            orbit=("scene", [int(s.orbit) for s in have]),
            split=("scene", [s.split for s in have]),
            x=arrs[0]["x"],
            y=arrs[0]["y"],
        ),
        attrs=dict(crs=cfg["crs"], cell_m=lc["resolution_m"] * lc["cell_factor"], source="Sentinel-1 RTC change detection (OBSERVED)"),
    )
    ds.to_netcdf(Path(cfg["paths"]["data"]) / "labels" / "labels.nc")
    flooded = (ds.flood_frac > lc["flood_frac_min"]).sum(("y", "x")).values
    imaged = np.isfinite(ds.flood_frac).sum(("y", "x")).values
    summary = pd.DataFrame(
        dict(time=ds.time.values, orbit=ds.orbit.values, split=ds.split.values, imaged_cells=imaged, flooded_cells=flooded)
    )
    out = Path(cfg["paths"]["outputs"]) / "labels"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "label_scenes.csv", index=False)
    return ds
