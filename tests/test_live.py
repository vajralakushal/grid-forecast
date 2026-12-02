import json

import numpy as np
import pandas as pd
import pytest

from gridfc import harness, live
from gridfc.models import REGISTRY


def fake_frame(days=120, future_wx_hours=48):
    """Hourly demand + 2-day-ahead weather; weather runs future_wx_hours past demand."""
    idx = pd.date_range("2025-01-01", periods=days * 24 + future_wx_hours, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    t = np.arange(len(idx))
    temp = 5 + 8 * np.sin(t * 2 * np.pi / (24 * 30)) + rng.normal(0, 1, len(idx))
    y = 100_000 + 10_000 * np.sin(t * 2 * np.pi / 24) - 800 * temp + rng.normal(0, 500, len(idx))
    f = pd.DataFrame({"demand": y, "operator_fcst": y, "wx_fcst_d2_temperature_2m": temp,
                      "wx_fcst_d2_apparent_temperature": temp - 1,
                      "wx_fcst_d2_wind_speed_10m": 10 + rng.normal(0, 2, len(idx)),
                      "wx_fcst_d2_shortwave_radiation": np.clip(300 * np.sin(t * 2 * np.pi / 24), 0, None),
                      "wx_actual_temperature_2m": temp}, index=idx)
    f.loc[f.index[-future_wx_hours:], ["demand", "operator_fcst"]] = np.nan
    return f


@pytest.mark.parametrize("name", ["weekly_naive", "linear", "lgbm"])
def test_live_matches_backtest_for_a_past_day(name):
    """forecast_one repeats the harness's steps: same forecast as run_backtest."""
    frame = fake_frame()
    day = "2025-04-20"
    bt = harness.run_backtest(REGISTRY[name](), frame, day, day, verbose=False)
    lv, facts = live.forecast_one(REGISTRY[name](), frame, live.issue_for(pd.Timestamp(day).date()))
    assert facts["hours_behind_cutoff"] == 0
    np.testing.assert_allclose(lv["mean"].values, bt["mean"].values, rtol=1e-9)
    assert (lv["target_time"].values == bt["target_time"].values).all()


def test_live_forecasts_tomorrow_from_future_weather_only():
    """Tomorrow has weather but no demand; the forecast uses demand up to the cutoff."""
    frame = fake_frame(future_wx_hours=48)
    last = frame["demand"].dropna().index[-1]  # pretend "now" is just after this hour
    issue = last + pd.Timedelta(hours=harness.DATA_LAG_H)
    target = (issue.tz_convert(harness.TZ_PJM) + pd.Timedelta(days=1)).date()
    issue = live.issue_for(target)
    pred, facts = live.forecast_one(REGISTRY["linear"](), frame, issue)
    assert len(pred) == 24 and pred["mean"].notna().all()
    assert pd.Timestamp(facts["last_demand_hour_utc"]) <= issue - pd.Timedelta(hours=2)


def test_live_refuses_missing_weather():
    frame = fake_frame(future_wx_hours=6)  # tomorrow's weather not downloaded
    last = frame["demand"].dropna().index[-1]
    target = (last.tz_convert(harness.TZ_PJM) + pd.Timedelta(days=1)).date()
    with pytest.raises(SystemExit, match="weather"):
        live.forecast_one(REGISTRY["linear"](), frame, live.issue_for(target))


def test_score_uses_full_days_only(tmp_path, monkeypatch):
    hours = pd.date_range("2025-03-02 05:00", periods=24, freq="h", tz="UTC")
    pjm = pd.DataFrame({"demand": 100.0, "operator_fcst_aligned": 98.0}, index=hours)
    (tmp_path / "clean").mkdir()
    pjm.to_parquet(tmp_path / "clean" / "pjm.parquet")
    fc = tmp_path / "forecasts"
    fc.mkdir()
    rec = {"target_date": "2025-03-02", "on_time": True, "hours_utc": [h.isoformat() for h in hours],
           "models": {"m": {"mean": [110.0] * 24}}}
    (fc / "2025-03-02.json").write_text(json.dumps(rec))
    monkeypatch.setattr(live, "CLEAN", tmp_path / "clean")
    monkeypatch.setattr(live, "FORECASTS", fc)
    live.cmd_score(None)
    s = pd.read_csv(fc / "scores.csv").set_index("model")["mape"]
    assert s["m"] == 10.0 and s["pjm_operator"] == 2.0
