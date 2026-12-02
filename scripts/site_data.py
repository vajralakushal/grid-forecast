"""Export the numbers the results page needs (site/src/data/results.json).

  uv run python scripts/site_data.py

Same scoring rule as the reports and README: only hours that every listed model
forecast and that had a weather forecast. The page reads every number from this file,
so rerunning backtests and then this script updates the page.
"""
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridfc import harness
from gridfc.metrics import (average_precision, block_bootstrap_ci, confusion, daily_ape,
                            daily_peaks, dm_test, high_load_threshold, peak_scores, roc_auc,
                            score_table)

OUT = Path(__file__).resolve().parents[1] / "site" / "src" / "data" / "results.json"
TZ = harness.TZ_PJM
MODELS = ["pjm_operator", "pjm_operator_as_published", "timesfm3", "timesfm3_full",
          "chronos2", "lgbm", "linear", "weekly_naive"]
LABEL = {"pjm_operator": "PJM's own forecast", "pjm_operator_as_published": "PJM, as EIA labels it",
         "timesfm3": "TimesFM 3", "timesfm3_full": "TimesFM 3, more inputs",
         "chronos2": "Chronos-2", "lgbm": "LightGBM", "linear": "Ridge regression",
         "weekly_naive": "Same hour last week"}
KIND = {"pjm_operator": "shifted 1 hour", "pjm_operator_as_published": "as published",
        "timesfm3": "pretrained, not fine-tuned", "timesfm3_full": "pretrained, not fine-tuned",
        "chronos2": "pretrained, not fine-tuned", "lgbm": "trained every 30 days",
        "linear": "trained every day", "weekly_naive": "baseline"}
WEEK = ("2025-01-18", "2025-01-24")  # the January 2025 cold snap


def r(x, n=2):
    return None if x is None or pd.isna(x) else round(float(x), n)


def load():
    res = pd.concat([pd.read_parquet(harness.OUT / f"{m}.parquet") for m in MODELS])
    res = res.dropna(subset=["y", "mean"])
    res = res.drop_duplicates(["model", "issue_time", "target_time"])  # pre-DST-fix files
    frame = harness.load_frame()
    has_wx = frame["wx_fcst_d2_temperature_2m"].notna()
    res = res[has_wx.reindex(pd.DatetimeIndex(res["target_time"])).values]
    keys = res.groupby(["issue_time", "target_time"])["model"].nunique()
    common = keys[keys == len(MODELS)].index
    res = res.set_index(["issue_time", "target_time"]).loc[common].reset_index()
    lt = pd.DatetimeIndex(res["target_time"]).tz_convert(TZ)
    res["month"], res["hour"] = lt.month, lt.hour
    res["day"] = lt.tz_localize(None).normalize()
    return res, frame


def main():
    res, frame = load()
    one = res[res["model"] == "pjm_operator"]
    out = {"built": str(dt.date.today()),
           "period": {"first": str(one["day"].min().date()), "last": str(one["day"].max().date()),
                      "days": int(one["day"].nunique()), "hours": int(len(one))}}

    tab = score_table(res, "model")
    out["overall"] = [{"model": m, "label": LABEL[m], "kind": KIND[m],
                       "mape": r(tab.loc[m, "MAPE_%"]), "bias": r(tab.loc[m, "bias_%"]),
                       "cover80": r(tab.loc[m].get("cover80_%"), 1)} for m in MODELS]

    D = {m: daily_ape(g, TZ) for m, g in res.groupby("model")}
    out["sig"] = {}
    for part, months in [("all", range(1, 13)), ("summer", [6, 7, 8]), ("winter", [12, 1, 2])]:
        d = D["timesfm3"] - D["pjm_operator"]
        d = d[d.index.month.isin(list(months))]
        t = dm_test(d)
        lo, hi = block_bootstrap_ci(d)
        out["sig"][part] = {"diff": r(t["mean_diff"]), "lo": r(lo), "hi": r(hi),
                            "p": r(t["p_two_sided"], 3), "days": int(t["n_days"])}
        sub = res[res["month"].isin(list(months))]
        sc = score_table(sub, "model")["MAPE_%"]
        out["sig"][part]["pjm"] = r(sc["pjm_operator"])
        out["sig"][part]["timesfm3"] = r(sc["timesfm3"])

    d = D["timesfm3_full"] - D["pjm_operator"]
    t = dm_test(d)
    lo, hi = block_bootstrap_ci(d)
    out["sig_full"] = {"diff": r(t["mean_diff"]), "lo": r(lo), "hi": r(hi), "p": r(t["p_two_sided"], 3)}

    show = ["pjm_operator", "timesfm3", "lgbm"]
    mm = score_table(res, ["month", "model"])["MAPE_%"].unstack()
    out["by_month"] = {"x": list(range(1, 13)), "series": {m: [r(v) for v in mm[m]] for m in show}}
    hh = score_table(res, ["hour", "model"])["MAPE_%"].unstack()
    out["by_hour"] = {"x": list(range(24)), "series": {m: [r(v) for v in hh[m]] for m in show}}

    w = res[(res["day"] >= WEEK[0]) & (res["day"] <= WEEK[1])]
    act = w[w["model"] == "pjm_operator"].sort_values("target_time")
    t = pd.DatetimeIndex(act["target_time"]).tz_convert(TZ).tz_localize(None)
    out["week"] = {"t": [x.strftime("%Y-%m-%dT%H:%M") for x in t],
                   "actual": [r(v / 1000, 1) for v in act["y"]]}
    for m in ["pjm_operator", "timesfm3", "lgbm"]:
        s = w[w["model"] == m].set_index("target_time")["mean"].reindex(act["target_time"])
        out["week"][m] = [r(v / 1000, 1) for v in s]
    # same definition as the README and report: highest hour over Jan 20-22, each series
    core = w[(w["day"] >= "2025-01-20") & (w["day"] <= "2025-01-22")]
    i = int(np.argmax(act["y"].values))
    out["week"]["peak"] = {"t": out["week"]["t"][i], "actual": r(core["y"].max() / 1000, 1),
                           **{m: r(core.loc[core["model"] == m, "mean"].max() / 1000, 1)
                              for m in ["pjm_operator", "timesfm3", "timesfm3_full", "lgbm"]}}

    pk = {m: peak_scores(res[res["model"] == m], TZ) for m in MODELS}
    out["peaks"] = {m: {"mape": r(pk[m]["peak_MAPE_%"]), "exact": r(pk[m]["peak_hour_exact_%"], 1)}
                    for m in MODELS}

    thr = high_load_threshold(frame["demand"], TZ)
    out["alerts"] = {}
    for m in ["pjm_operator", "timesfm3", "lgbm"]:
        p = daily_peaks(res[res["model"] == m], TZ)
        p["thr"] = thr.reindex(p.index)
        p = p.dropna()
        y, s = p["actual"] >= p["thr"], p["forecast"] / p["thr"]
        c = confusion(y, s >= 1)
        out["alerts"][m] = {"auc": r(roc_auc(y, s), 3), "ap": r(average_precision(y, s), 3),
                            **{k: c[k] for k in ["TP", "FN", "FP", "TN"]}, "days": int(len(p))}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT} ({out['period']['days']} days)")


if __name__ == "__main__":
    main()
