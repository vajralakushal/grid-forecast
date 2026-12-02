"""Shared day-ahead backtest harness. Every model goes through this, so results compare.

Protocol (mirrors how PJM's day-ahead forecast is used):
  issue time   10:00 America/New_York on day D-1
  targets      the 24 hours of local day D (00:00-23:00 Eastern), stored in UTC
  demand seen  only hours ending at least DATA_LAG_H before the issue time
  weather seen only forecast columns made ~2 days ahead (wx_fcst_d2_*), plus calendar
               features. Actual weather and the operator's forecast are never given
               to models; the harness enforces this, not the model.

A model implements:
  name: str
  refit_every_days: int    # 0 = no fitting needed
  future_from_cutoff: bool # optional. True: X_future starts the hour after the demand
                           # cutoff instead of at day D, so sequence models get weather
                           # for the gap too. Every wx_fcst_d2 value for those hours was
                           # issued ~2 days earlier, so before the issue time. Rows
                           # before day D are dropped from the prediction.
  hist_weather: str        # optional. "forecast" (default) or "actual": in "actual" mode
                           # the history X shows observed weather (under the forecast
                           # column names) for hours at least ACTUAL_WX_LAG_D days before
                           # issue, and the d2 forecast after that. Targets always get
                           # the d2 forecast. Lets models train on years before 2024.
  fit(y, X)                # y: demand history (hourly Series), X: allowed features
  predict(y, X_hist, X_future) -> DataFrame indexed by target hours with
                           column 'mean' and optionally quantile columns QCOLS
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA_DIR

TZ_PJM = "America/New_York"
ISSUE_HOUR_LOCAL = 10
DATA_LAG_H = 2
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
QCOLS = [f"q{int(round(q * 100)):02d}" for q in QUANTILES]
ALLOWED_WEATHER_PREFIX = "wx_fcst_d2_"
ACTUAL_WX_LAG_D = 7  # observed weather (reanalysis) is published with a few days' delay
CLEAN = DATA_DIR / "clean"
OUT = DATA_DIR / "backtests"


def load_frame() -> pd.DataFrame:
    pjm = pd.read_parquet(CLEAN / "pjm.parquet")
    wx = pd.read_parquet(CLEAN / "weather.parquet")
    return pjm.join(wx, how="left")


def calendar_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    local = idx.tz_convert(TZ_PJM)
    return pd.DataFrame({
        "cal_hour": local.hour,
        "cal_dow": local.dayofweek,
        "cal_month": local.month,
        "cal_doy": local.dayofyear,
        "cal_weekend": (local.dayofweek >= 5).astype(int),
        "cal_holiday": holiday_flags(local),
        **holiday_types(local),
    }, index=idx)


def holiday_flags(local: pd.DatetimeIndex) -> np.ndarray:
    """1 on US federal holidays (observed dates), which PJM load follows."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    days = local.tz_localize(None).normalize()
    hol = USFederalHolidayCalendar().holidays(days.min(), days.max())
    return days.isin(hol).astype(int)


# most businesses close on these; the other federal holidays are partly working days
MAJOR_HOLIDAYS = {"New Year's Day", "Memorial Day", "Independence Day", "Labor Day",
                  "Thanksgiving Day", "Christmas Day"}


def holiday_types(local: pd.DatetimeIndex) -> dict:
    """Holidays split by how much they cut load.

    cal_hol_major: offices and factories mostly closed (Christmas, Thanksgiving, ...).
    cal_hol_minor: federal holidays many businesses work (MLK, Presidents', Columbus,
                   Veterans, Juneteenth).
    cal_hol_near:  not holidays, but load runs low: Dec 24, Dec 26-31, and the Friday
                   after Thanksgiving.
    """
    from pandas.tseries.holiday import USFederalHolidayCalendar
    days = local.tz_localize(None).normalize()
    start, end = days.min(), days.max()
    major, minor = set(), set()
    names = {r.name for r in USFederalHolidayCalendar.rules}
    assert MAJOR_HOLIDAYS <= names, MAJOR_HOLIDAYS - names  # pandas renames rules sometimes
    for rule in USFederalHolidayCalendar.rules:
        dates = set(rule.dates(start - pd.Timedelta(days=7), end + pd.Timedelta(days=7)))
        (major if rule.name in MAJOR_HOLIDAYS else minor).update(dates)
    thanksgiving = {d for d in major if d.month == 11}
    near = {d + pd.Timedelta(days=1) for d in thanksgiving}
    for y in range(start.year, end.year + 1):
        near.update(pd.Timestamp(y, 12, d) for d in [24, 26, 27, 28, 29, 30, 31])
    near -= major | minor
    return {"cal_hol_major": days.isin(list(major)).astype(int),
            "cal_hol_minor": days.isin(list(minor)).astype(int),
            "cal_hol_near": days.isin(list(near)).astype(int)}


def allowed_features(frame: pd.DataFrame) -> pd.DataFrame:
    wx = frame[[c for c in frame.columns if c.startswith(ALLOWED_WEATHER_PREFIX)]]
    assert not any(c.startswith("operator") for c in wx.columns)
    return wx.join(calendar_features(frame.index))


def actual_weather_history(frame: pd.DataFrame) -> pd.DataFrame:
    """allowed_features, but with observed weather under the d2 forecast column names."""
    X = allowed_features(frame)
    for c in [c for c in X.columns if c.startswith(ALLOWED_WEATHER_PREFIX)]:
        X[c] = frame["wx_actual_" + c[len(ALLOWED_WEATHER_PREFIX):]]
    return X


def issue_times(start: str, end: str) -> list[pd.Timestamp]:
    """10:00 Eastern on the calendar day before each target day.

    Works on wall-clock dates, then attaches the time zone: subtracting 24 absolute
    hours from a local midnight lands on the wrong day across a DST change.
    """
    days = pd.date_range(start, end, freq="D")  # naive calendar dates
    issues = days - pd.Timedelta(days=1) + pd.Timedelta(hours=ISSUE_HOUR_LOCAL)
    return list(issues.tz_localize(TZ_PJM).tz_convert("UTC"))


def target_hours(issue: pd.Timestamp) -> pd.DatetimeIndex:
    """Every hour of local day D: 24 hours, 23 on spring-forward day, 25 on fall-back day."""
    day = issue.tz_convert(TZ_PJM).tz_localize(None).normalize() + pd.Timedelta(days=1)
    start = day.tz_localize(TZ_PJM)
    end = (day + pd.Timedelta(days=1)).tz_localize(TZ_PJM)
    return pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")


def run_backtest(model, frame: pd.DataFrame, start: str, end: str,
                 verbose: bool = True) -> pd.DataFrame:
    y_all = frame["demand"]
    X_all = allowed_features(frame)
    mode = getattr(model, "hist_weather", "forecast")
    assert mode in ("forecast", "actual"), mode
    X_act = actual_weather_history(frame) if mode == "actual" else None
    rows, last_fit = [], None
    issues = issue_times(start, end)
    for i, issue in enumerate(issues):
        # match the frame's time unit: a ns/us mismatch makes each lookup ~1000x slower
        targets = target_hours(issue).as_unit(y_all.index.unit)
        if targets[-1] > y_all.index[-1]:
            break
        cutoff = issue - pd.Timedelta(hours=DATA_LAG_H)
        y_hist = y_all[:cutoff]
        X_hist = X_all[:cutoff]
        if X_act is not None:
            old = issue - pd.Timedelta(days=ACTUAL_WX_LAG_D)
            X_hist = pd.concat([X_act[:old], X_hist[X_hist.index > old]])
        if model.refit_every_days and (
                last_fit is None or (issue - last_fit).days >= model.refit_every_days):
            model.fit(y_hist, X_hist)
            last_fit = issue
        future = targets
        if getattr(model, "future_from_cutoff", False):
            future = pd.date_range(cutoff + pd.Timedelta(hours=1), targets[-1], freq="h")
        pred = model.predict(y_hist, X_hist, X_all.reindex(future))
        pred = pred.reindex(targets)
        pred["issue_time"] = issue
        pred["target_time"] = targets
        pred["lead_h"] = ((targets - issue) / pd.Timedelta(hours=1)).astype(int)
        pred["y"] = y_all.reindex(targets).values
        rows.append(pred.reset_index(drop=True))
        if verbose and i % 60 == 0:
            print(f"  {model.name}: {issue.date()} ({i + 1}/{len(issues)})", flush=True)
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "model", model.name)
    return out


def operator_benchmark(frame: pd.DataFrame, start: str, end: str,
                       column: str = "operator_fcst_aligned",
                       name: str = "pjm_operator") -> pd.DataFrame:
    """PJM's own day-ahead forecast on the same issue/target grid (point only).

    Default is the time-aligned series (see clean.py); 'operator_fcst' is as published.
    """
    rows = []
    for issue in issue_times(start, end):
        targets = target_hours(issue)
        if targets[-1] > frame.index[-1]:
            break
        rows.append(pd.DataFrame({
            "mean": frame[column].reindex(targets).values,
            "issue_time": issue, "target_time": targets,
            "lead_h": ((targets - issue) / pd.Timedelta(hours=1)).astype(int),
            "y": frame["demand"].reindex(targets).values,
        }))
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "model", name)
    return out
