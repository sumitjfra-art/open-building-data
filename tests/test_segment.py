import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import segment_buildings as sb  # noqa: E402


def _profile(fn):
    ts = pd.date_range("2025-01-01", periods=35040, freq="15min", tz="UTC")
    loc = ts.tz_convert(sb.LOCAL_TZ)
    return pd.DataFrame({"timestamp_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "active_power_kw": fn(loc.hour.to_numpy(), loc.dayofweek.to_numpy())})


def test_flat_profile_is_continuous():
    f, shape = sb.features(_profile(lambda h, d: np.full(h.shape, 100.0)), 0.25)
    assert abs(f["load_factor"] - 1) < 1e-9 and sb.archetype(f) == "continuous_flat"
    assert np.allclose(shape, 1)


def test_day_weekday_profile():
    f, _ = sb.features(_profile(lambda h, d: np.where((d < 5) & (h >= 7) & (h < 17), 100.0, 5.0)), 0.25)
    assert sb.archetype(f) == "day_weekday"
    assert f["night_day_ratio"] < 0.1 and f["weekend_weekday_ratio"] < 0.2


def test_size_bracket():
    assert sb.size_bracket(50) == "S <100 kW" and sb.size_bracket(2500) == "XL >2 MW"
