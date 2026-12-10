import numpy as np
import xarray as xr

from floodintel import fetch
from floodintel.fetch import EASE2_M09, apcp_byte_range, ease2_m09_axes, imerg_subset, smap_subset, to_db

IDX = """596:430912397:d=2024070100:APCP:surface:66-72 hour acc fcst:
597:431284536:d=2024070100:APCP:surface:0-3 day acc fcst:
598:431700000:d=2024070100:ACPCP:surface:0-3 day acc fcst:""".splitlines()


def test_apcp_picks_total_accumulation_not_bucket():
    assert apcp_byte_range(IDX, 72) == (431284536, 431699999)


def test_apcp_hour_label_and_last_message():
    lines = ["1:100:d=2024070100:APCP:surface:0-6 hour acc fcst:"]
    assert apcp_byte_range(lines, 6) == (100, "")


def test_to_db():
    out = to_db(xr.DataArray(np.array([1.0, 0.1, 0.0])))
    assert np.allclose(out[:2], [0, -10]) and np.isnan(out[2])


def test_imerg_subset_is_north_up_and_masks_fill():
    lat = np.array([25.95, 26.05, 26.15])  # ascending, as stored
    lon = np.array([90.45, 90.55, 90.65, 90.75])
    precip = np.zeros((4, 3))  # stored (lon, lat)
    precip[1, 2] = 5.0  # lon 90.55, northernmost lat 26.15
    precip[3, 0] = -9999.9  # fill value
    out, edges = imerg_subset(precip, lat, lon, [90.5, 25.9, 92.5, 26.9])
    assert out.shape == (3, 3)  # (lat, lon) inside the box
    assert out[0, 0] == 5.0  # north-up: first row = northernmost, first column = westernmost
    assert np.isnan(out[2, 2])
    assert np.allclose(edges, (90.5, 25.9, 90.8, 26.2))


def test_smap_subset_uses_fixed_ease2_grid():
    lat, lon = ease2_m09_axes()
    sm = np.full((EASE2_M09["rows"], EASE2_M09["cols"]), -9999.0)
    r = np.where((lat >= 25.9) & (lat <= 26.9))[0]
    c = np.where((lon >= 90.5) & (lon <= 92.5))[0]
    sm[r[0], c[0]] = 0.4
    out = smap_subset(sm, [90.5, 25.9, 92.5, 26.9])
    assert out.shape == (r.size, c.size) == (12, 22)  # shape is fixed even when most cells are fill
    assert out[0, 0] == 0.4 and np.isnan(out).sum() == out.size - 1


def test_met_job_times_out_instead_of_hanging(monkeypatch):
    import time

    monkeypatch.setattr(fetch, "met_day", lambda *a: time.sleep(5))
    t = time.time()
    msg = fetch.met_job(("smap", "2024-07-01", [0, 0, 1, 1], "x.npz"), timeout_s=0.2)
    assert "FAILED timeout" in msg and time.time() - t < 2
    monkeypatch.setattr(fetch, "met_day", lambda *a: 1 / 0)
    assert "FAILED ZeroDivisionError" in fetch.met_job(("smap", "d", [0, 0, 1, 1], "x.npz"))
