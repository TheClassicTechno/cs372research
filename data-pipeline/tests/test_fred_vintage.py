from datetime import date
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "macro"))
import macro_quarter_builder as macro


def test_vintage_and_release_lag():
    end = date(2022, 12, 31)
    period = dict(realtime_start=str(end), realtime_end=str(end))
    client = macro.FredClient(None)
    with patch.object(macro.requests, "get") as get:
        obs = dict(period, date="2022-11-01", value="3.7")
        get.return_value.json.return_value = dict(period, observations=[obs])
        values = client.fetch("UNRATE", date(2022, 1, 1), end)
        assert client.value_on_or_before(values, end) == 3.7
        assert period.items() <= get.call_args.kwargs["params"].items()
        obs["realtime_start"] = "2023-01-06"
        with pytest.raises(ValueError):
            client.fetch("UNRATE", date(2022, 1, 1), end)
        get.return_value.json.return_value = {"observations": []}
        with pytest.raises(ValueError):
            client.fetch("UNRATE", date(2022, 1, 1), end)


def test_exact_prior_month():
    index = pd.to_datetime(["2021-11-01", "2021-12-01", "2022-11-01", "2023-01-01"])
    series = pd.Series([100, 103, 105, 999], index=index)
    assert macro.monthly_yoy(series, date(2022, 12, 31)) == pytest.approx(5)
    assert macro.monthly_yoy(series.iloc[1:], date(2022, 12, 31)) is None
