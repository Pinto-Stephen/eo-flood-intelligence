"""CLI: python -m floodintel <step> [--config config.yaml]"""

import argparse
from pathlib import Path

import yaml

from . import demo, detect, evaluate, features, fetch, labels, model, samples, video


def cmd_scenes(cfg):
    rows = fetch.scene_table(cfg)
    out = fetch.write_csv(rows, Path(cfg["paths"]["outputs"]) / "inventory" / "scenes.csv")
    print(f"{len(rows)} scenes -> {out}")


def cmd_sample(cfg):
    for r in samples.run(cfg):
        print(r)


def cmd_glofas(cfg):
    """Download GloFAS control forecasts for every monsoon window in the config (queued at ECMWF; can take hours)."""
    import pandas as pd

    for start, end in cfg["monsoons"]["train"] + cfg["monsoons"]["test"]:
        days = pd.date_range(start, end, freq="D")
        for _, mdays in days.groupby(days.to_period("M")).items():
            for i in range(0, len(mdays), 8):  # 8 days x 4 leads per request stays under the EWDS cost limit
                chunk = mdays[i : i + 8]
                dest = Path(cfg["paths"]["data"]) / "glofas" / f"glofas_fc_{chunk[0]:%Y%m%d}_{chunk[-1]:%Y%m%d}.nc"
                if dest.exists():
                    print(f"exists: {dest}")
                    continue
                fetch.glofas_forecast(chunk, cfg["glofas_leads_h"], cfg["aoi"]["bbox"], dest)
                print(f"downloaded: {dest}")


def cmd_detect(cfg):
    for r in detect.run(cfg):
        print(r)


def cmd_validate(cfg):
    for r in evaluate.run(cfg):
        print(r)


def cmd_sensitivity(cfg):
    print(evaluate.sensitivity(cfg))


def cmd_labels(cfg):
    print(labels.build(cfg))


def cmd_met(cfg):
    """IMERG daily rain and SMAP soil moisture for every monsoon window plus a lead-in for antecedent features."""
    from concurrent.futures import ProcessPoolExecutor

    import pandas as pd

    jobs = []
    for start, end in cfg["monsoons"]["train"] + cfg["monsoons"]["test"]:
        for day in pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=cfg["features"]["lead_in_days"]), end, freq="D"):
            for product in fetch.MET:
                dest = Path(cfg["paths"]["data"]) / "met" / product / f"{day:%Y%m%d}.npz"
                if not dest.exists():
                    bbox = cfg["features"]["upstream_bbox"] if product == "imerg_up" else cfg["aoi"]["bbox"]
                    jobs.append((product, f"{day:%Y-%m-%d}", bbox, dest))
    print(f"{len(jobs)} product-days to fetch")
    with ProcessPoolExecutor(cfg["features"]["met_workers"]) as ex:
        for msg in ex.map(fetch.met_job, jobs):
            print(msg, flush=True)


def cmd_features(cfg):
    print(features.build(cfg).describe().T)


def cmd_train(cfg):
    print(model.run(cfg).to_string())
    print(model.evidence(cfg))


def cmd_add_v2(cfg):
    print(features.add_v2(cfg))


def cmd_ablation(cfg):
    print(model.ablation(cfg).to_string())


def cmd_evidence(cfg):
    print(model.evidence(cfg))


def cmd_demo(cfg):
    print(demo.run(cfg))


def cmd_video(cfg):
    print(video.run(cfg))


STEPS = {
    "scenes": cmd_scenes,
    "sample": cmd_sample,
    "glofas": cmd_glofas,
    "detect": cmd_detect,
    "validate": cmd_validate,
    "sensitivity": cmd_sensitivity,
    "labels": cmd_labels,
    "met": cmd_met,
    "features": cmd_features,
    "train": cmd_train,
    "evidence": cmd_evidence,
    "add_v2": cmd_add_v2,
    "ablation": cmd_ablation,
    "demo": cmd_demo,
    "video": cmd_video,
}


def main():
    ap = argparse.ArgumentParser(prog="floodintel")
    ap.add_argument("step", choices=STEPS)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    STEPS[a.step](yaml.safe_load(open(a.config)))


if __name__ == "__main__":
    main()
