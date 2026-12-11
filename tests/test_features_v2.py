import numpy as np

from floodintel.features import neighbourhood_features


def test_neighbourhood_features():
    prev = np.zeros((9, 9))
    prev[4, 4] = 0.9  # one flooded cell
    prev[0, 0] = np.nan  # not imaged: ignored, not counted as dry
    f = neighbourhood_features(prev, cell_km=1.0)
    assert np.isclose(f["nbr3_flood_frac"][4, 5], 0.1)  # 0.9 spread over a full 3x3 window
    assert np.isclose(f["nbr3_flood_frac"][1, 1], 0.0)  # window holds the NaN cell: mean over the 8 known cells
    assert f["dist_prev_flood_km"][4, 4] == 0 and np.isclose(f["dist_prev_flood_km"][4, 7], 3.0)
