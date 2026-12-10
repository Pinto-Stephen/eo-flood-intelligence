"""CLI: python -m floodintel <step> [--config config.yaml]"""

import argparse
from pathlib import Path

import yaml

from . import detect, evaluate, fetch, samples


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


STEPS = {
    "scenes": cmd_scenes,
    "sample": cmd_sample,
    "glofas": cmd_glofas,
    "detect": cmd_detect,
    "validate": cmd_validate,
    "sensitivity": cmd_sensitivity,
}


def main():
    ap = argparse.ArgumentParser(prog="floodintel")
    ap.add_argument("step", choices=STEPS)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    STEPS[a.step](yaml.safe_load(open(a.config)))


if __name__ == "__main__":
    main()
