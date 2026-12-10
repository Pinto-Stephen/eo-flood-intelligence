"""CLI: python -m floodintel <step> [--config config.yaml]"""
import argparse
from pathlib import Path

import yaml

from . import fetch


def cmd_scenes(cfg):
    rows = fetch.scene_table(cfg)
    out = fetch.write_csv(rows, Path(cfg["paths"]["outputs"]) / "inventory" / "scenes.csv")
    print(f"{len(rows)} scenes -> {out}")


STEPS = {"scenes": cmd_scenes}


def main():
    ap = argparse.ArgumentParser(prog="floodintel")
    ap.add_argument("step", choices=STEPS)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    STEPS[a.step](yaml.safe_load(open(a.config)))


if __name__ == "__main__":
    main()
