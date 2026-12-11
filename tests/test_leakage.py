import pandas as pd
import pytest

from floodintel import features as F

ISSUE = pd.Timestamp("2024-07-03 09:00")


def test_gfs_run_is_published_before_issue():
    run = F.gfs_run_for(ISSUE, 5)
    assert run == pd.Timestamp("2024-07-03 00:00") and run + 5 * F.HOUR <= ISSUE
    assert F.gfs_run_for(pd.Timestamp("2024-07-03 04:59"), 5) == pd.Timestamp("2024-07-02 18:00")


def test_imerg_days_end_before_issue():
    days = F.imerg_days_available(ISSUE, 24, 14)
    assert len(days) == 14 and (days + 48 * F.HOUR <= ISSUE).all()
    assert days[-1] == pd.Timestamp("2024-07-01")


def test_glofas_issue_available():
    assert F.glofas_issue_for(ISSUE, 24) == pd.Timestamp("2024-07-02")


def test_check_no_leakage_raises_on_future_input():
    F.check_no_leakage([ISSUE], ISSUE)
    with pytest.raises(AssertionError):
        F.check_no_leakage([ISSUE + pd.Timedelta(minutes=1)], ISSUE)
