"""Data discovery and download from open catalogues (Microsoft Planetary Computer STAC)."""
import csv
from pathlib import Path

import planetary_computer
import pystac_client

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def catalog():
    return pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)


def search(collection, bbox, start, end, query=None):
    items = catalog().search(collections=[collection], bbox=bbox, datetime=f"{start}/{end}", query=query).item_collection()
    return sorted(items, key=lambda i: i.datetime)


def scene_table(cfg):
    """List S1 RTC and S2 L2A scenes for the dry reference and event windows -> CSV rows."""
    bbox, ev = cfg["aoi"]["bbox"], cfg["event"]
    rows = []
    for window, (start, end) in (("dry_reference", ev["dry_reference"]), ("event", ev["window"])):
        for it in search("sentinel-1-rtc", bbox, start, end):
            p = it.properties
            rows.append(dict(window=window, sensor="S1-RTC", datetime_utc=p["datetime"], platform=p.get("platform"),
                             orbit=p.get("sat:relative_orbit"), direction=p.get("sat:orbit_state"), cloud_pct="", id=it.id))
        for it in search("sentinel-2-l2a", bbox, start, end, query={"eo:cloud_cover": {"lt": 40}}):
            p = it.properties
            rows.append(dict(window=window, sensor="S2-L2A", datetime_utc=p["datetime"], platform=p.get("platform"),
                             orbit=p.get("sat:relative_orbit"), direction="", cloud_pct=round(p["eo:cloud_cover"], 1), id=it.id))
    return rows


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path
