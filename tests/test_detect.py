import numpy as np

from floodintel.detect import DRY, FLOOD, MASKED, NODATA, PERM, classify, water_threshold


def test_water_threshold_separates_classes():
    rng = np.random.default_rng(1)
    water, land = rng.normal(-19, 1.5, 5000), rng.normal(-7, 2, 50000)  # land dominates, as in a real scene
    db = np.concatenate([water, land])
    w = np.r_[np.ones(5000, bool), np.zeros(50000, bool)]
    t = water_threshold(db, w, ~w)
    assert -16 < t < -12  # between the modes, not dragged towards the dominant land class


def test_classify_flood_vs_permanent_water():
    pre = np.full((40, 40), -7.0)
    ev = pre.copy()
    pre[:, :5] = ev[:, :5] = -20  # river present before and after -> permanent
    ev[10:30, 10:30] = -19  # new water, 12 dB darker -> flood
    ev[0, 39] = -19  # isolated speckle -> removed
    jrc = np.zeros_like(pre)
    hills = np.zeros(pre.shape, bool)
    hills[39, :] = True
    ev[35, 35] = np.nan
    out = classify(pre, ev, jrc, hills, thr=-15)
    assert (out[:, :5][:39] == PERM).all()
    assert (out[10:30, 10:30] == FLOOD).all()
    assert out[0, 39] == DRY and out[39, 20] == MASKED and out[35, 35] == NODATA
