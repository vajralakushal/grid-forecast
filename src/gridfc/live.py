"""Live day-ahead forecasts: tomorrow's 24 hours, saved before the actual load exists.

  uv run python -m gridfc.fetch_eia
  uv run python -m gridfc.fetch_weather --only forecast --live
  uv run python -m gridfc.clean
  uv run python -m gridfc.live forecast --models lgbm linear weekly_naive
  uv run python -m gridfc.live score

Same rules as the backtest (harness.py), applied to one issue time:
  - issue time 10:00 Eastern today; targets = every hour of tomorrow, Eastern
  - demand up to issue - 2 h, or the last hour EIA has published if that is earlier
  - weather only from wx_fcst_d2_* (made ~2 days ahead) plus calendar features
  - models fit on everything before the cutoff, every run

`forecast` writes forecasts/<target date>.json and refuses to overwrite one that
exists, so the first forecast for a day is the one that counts. A run after 10:00
Eastern still works but is marked on_time = false. `score` adds actual load and
PJM's forecast once EIA publishes them, and writes forecasts/scores.csv.

This module repeats the harness's per-issue steps instead of calling run_backtest,
so editing it never changes the backtest code. tests/test_live.py checks that both
give the same forecast for a past day.
"""
import argparse
import datetime as dt
import json
import subprocess

import pandas as pd

from .config import ROOT
from .harness import (CLEAN, DATA_LAG_H, ISSUE_HOUR_LOCAL, TZ_PJM, allowed_features,
                      target_hours)

FORECASTS = ROOT / "forecasts"
WEATHER_CHECK = "wx_fcst_d2_temperature_2m"


def live_frame() -> pd.DataFrame:
    """Clean demand + weather on the union of their hours, so tomorrow's weather
    forecast rows survive even though tomorrow has no demand yet."""
    pjm = pd.read_parquet(CLEAN / "pjm.parquet")
    wx = pd.read_parquet(CLEAN / "weather.parquet")
    idx = pjm.index.union(wx.index)
    return pjm.reindex(idx).join(wx)


def issue_for(target_day: dt.date) -> pd.Timestamp:
    """10:00 Eastern on the day before target_day, in UTC."""
    d = pd.Timestamp(target_day) - pd.Timedelta(days=1) + pd.Timedelta(hours=ISSUE_HOUR_LOCAL)
    return d.tz_localize(TZ_PJM).tz_convert("UTC")


def forecast_one(model, frame: pd.DataFrame, issue: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """One issue time, the harness's way. Returns (forecast rows, facts about the inputs)."""
    targets = target_hours(issue).as_unit(frame.index.unit)
    y_all = frame["demand"]
    X_all = allowed_features(frame)
    seen = y_all[:issue - pd.Timedelta(hours=DATA_LAG_H)].dropna()
    cutoff = seen.index[-1]  # = issue - 2 h when EIA is up to date
    y_hist, X_hist = y_all[:cutoff], X_all[:cutoff]
    if getattr(model, "hist_weather", "forecast") != "forecast":
        raise SystemExit(f"{model.name}: live runs support forecast-weather models only")
    future = targets
    if getattr(model, "future_from_cutoff", False):
        future = pd.date_range(cutoff + pd.Timedelta(hours=1), targets[-1], freq="h")
    X_future = X_all.reindex(future)
    missing = X_future[WEATHER_CHECK].isna()
    if missing.any():
        raise SystemExit(f"no 2-day-ahead weather forecast for {int(missing.sum())} of "
                         f"{len(future)} hours (first {future[missing.values][0]}); "
                         "run fetch_weather --only forecast --live, then clean")
    model.fit(y_hist, X_hist)
    pred = model.predict(y_hist, X_hist, X_future).reindex(targets)
    pred["issue_time"] = issue
    pred["target_time"] = targets
    pred["lead_h"] = ((targets - issue) / pd.Timedelta(hours=1)).astype(int)
    facts = {"last_demand_hour_utc": cutoff.isoformat(),
             "hours_behind_cutoff": int((issue - pd.Timedelta(hours=DATA_LAG_H) - cutoff)
                                        / pd.Timedelta(hours=1))}
    return pred.reset_index(drop=True), facts


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def cmd_forecast(args):
    from .models import REGISTRY
    now = pd.Timestamp.now(tz="UTC")
    today = now.tz_convert(TZ_PJM).date()
    target = dt.date.fromisoformat(args.target) if args.target else today + dt.timedelta(days=1)
    issue = issue_for(target)
    path = FORECASTS / f"{target}.json"
    if path.exists() and not args.force:
        raise SystemExit(f"{path.name} exists; the first forecast for a day is kept (--force to replace)")
    frame = live_frame()
    out = {"target_date": str(target), "issue_time_utc": issue.isoformat(),
           "run_time_utc": now.floor("s").isoformat(), "on_time": bool(now <= issue),
           "git_commit": git_commit(), "weather": "wx_fcst_d2 (made ~2 days ahead)",
           "hours_utc": [t.isoformat() for t in target_hours(issue)], "models": {}}
    for name in args.models:
        pred, facts = forecast_one(REGISTRY[name](), frame, issue)
        out.update(facts)
        out["models"][name] = {c: [None if pd.isna(v) else round(float(v), 1) for v in pred[c]]
                               for c in ["mean", "q10", "q90"] if c in pred}
        m = pred["mean"]
        print(f"{name:14s} peak {m.max() / 1000:6.1f} GW at "
              f"{pred.loc[m.idxmax(), 'target_time'].tz_convert(TZ_PJM):%H:%M} ET, "
              f"low {m.min() / 1000:6.1f} GW")
    FORECASTS.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    late = "" if out["on_time"] else "  (after 10:00 Eastern: marked on_time = false)"
    print(f"wrote {path.relative_to(ROOT)}; demand seen through "
          f"{pd.Timestamp(out['last_demand_hour_utc']).tz_convert(TZ_PJM):%b %d %H:%M} ET{late}")


def cmd_score(args):
    pjm = pd.read_parquet(CLEAN / "pjm.parquet")
    rows = []
    for p in sorted(FORECASTS.glob("20*.json")):
        f = json.loads(p.read_text())
        hours = pd.DatetimeIndex(f["hours_utc"]).as_unit(pjm.index.unit)
        y = pjm["demand"].reindex(hours)
        if y.isna().any():
            continue  # EIA has not published the whole day yet
        fc = {**{m: v["mean"] for m, v in f["models"].items()},
              "pjm_operator": pjm["operator_fcst_aligned"].reindex(hours).tolist()}
        for m, v in fc.items():
            v = pd.Series(v, index=hours, dtype=float)
            ape = ((y - v).abs() / y * 100).dropna()
            rows.append({"target_date": f["target_date"], "model": m, "on_time": f["on_time"],
                         "hours": len(ape), "mape": round(ape.mean(), 3) if len(ape) else None})
    if not rows:
        print("nothing to score yet: no forecast day has a full day of actual load")
        return
    s = pd.DataFrame(rows)
    s.to_csv(FORECASTS / "scores.csv", index=False)
    print(s.pivot(index="target_date", columns="model", values="mape").to_string())
    print("\nmean MAPE, on-time days:")
    print(s[s["on_time"]].groupby("model")["mape"].mean().round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forecast")
    f.add_argument("--models", nargs="+", default=["lgbm", "linear", "weekly_naive"])
    f.add_argument("--target", help="target date YYYY-MM-DD (default: tomorrow, Eastern)")
    f.add_argument("--force", action="store_true")
    f.set_defaults(fn=cmd_forecast)
    s = sub.add_parser("score")
    s.set_defaults(fn=cmd_score)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
