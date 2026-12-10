import numpy as np
import xarray as xr

from floodintel.fetch import apcp_byte_range, to_db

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
