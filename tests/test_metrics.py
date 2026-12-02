import numpy as np
import pandas as pd

from gridfc.harness import QCOLS
from gridfc.metrics import score


def test_partial_quantiles_score_what_they_can():
    """TimesFM has no q05/q95: 80% coverage is scored, 90% coverage and pinball are not."""
    y = np.array([100.0, 110.0, 90.0, 105.0])
    d = pd.DataFrame({"y": y, "mean": 100.0, "q10": 95.0, "q25": 98.0, "q50": 100.0,
                      "q75": 102.0, "q90": 106.0, "q05": np.nan, "q95": np.nan})
    s = score(d)
    assert s["cover80_%"] == 50.0  # 100 and 105 are inside 95-106
    assert "cover90_%" not in s and "pinball_%" not in s
    full = d.assign(q05=90.0, q95=110.0)
    assert set(["cover90_%", "pinball_%"]) <= set(score(full).index)
    assert score(full)["cover90_%"] == 100.0
    assert list(full[QCOLS].columns) == QCOLS


def test_dm_and_bootstrap_detect_a_real_gap():
    """A constant 0.2-point daily gap with noise is significant; pure noise is not."""
    from gridfc.metrics import block_bootstrap_ci, dm_test
    rng = np.random.default_rng(0)
    noise = pd.Series(rng.normal(0, 1, 600))
    gap = noise + 0.2
    assert dm_test(gap)["p_two_sided"] < 0.01
    lo, hi = block_bootstrap_ci(gap)
    assert lo > 0 and hi > lo
    assert dm_test(noise)["p_two_sided"] > 0.05


def test_peak_scores():
    from gridfc.metrics import peak_scores
    t = pd.date_range("2025-07-01 04:00", periods=48, freq="h", tz="UTC")  # 00:00 Eastern
    y = np.r_[np.arange(24.0), np.arange(24.0)] + 100  # peaks at 23:00 Eastern each day
    f = y.copy()
    f[22], f[23] = 130, 100  # day 1: forecast peak at 22:00, 130 vs actual 123
    d = pd.DataFrame({"target_time": t, "y": y, "mean": f})
    s = peak_scores(d, "America/New_York")
    assert s["n_days"] == 2 and s["peak_hour_exact_%"] == 50 and s["peak_hour_MAE_h"] == 0.5
    assert np.isclose(s["peak_MAPE_%"], (7 / 123 * 100) / 2)


def test_spa_finds_a_real_winner_among_noise():
    """One model truly better than the benchmark among 10 noise models: small p.
    Ten models with no real edge: large p, even though one of them looks best by luck."""
    from gridfc.metrics import spa_test
    rng = np.random.default_rng(1)
    noise = pd.DataFrame(rng.normal(-0.05, 1, (500, 10)), columns=[f"m{i}" for i in range(10)])
    assert spa_test(noise, reps=1000)["p_consistent"] > 0.10
    winner = noise.assign(good=rng.normal(0.25, 1, 500))
    r = spa_test(winner, reps=1000)
    assert r["p_consistent"] < 0.01 and r["best_model"] == "good"


def test_roc_auc_matches_brute_force_and_handles_ties():
    from gridfc.metrics import roc_auc, roc_curve_points
    rng = np.random.default_rng(2)
    y = rng.random(200) < 0.2
    s = np.round(rng.normal(y * 1.0, 1), 1)  # rounding makes ties
    pos, neg = s[y], s[~y]
    brute = ((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg))
    assert np.isclose(roc_auc(y, s), brute)
    fpr, tpr = roc_curve_points(y, s)
    assert fpr[0] == tpr[0] == 0 and fpr[-1] == tpr[-1] == 1
    assert np.isclose(np.trapezoid(tpr, fpr), brute)  # trapezoids give the same area
    assert roc_auc(y, y.astype(float)) == 1.0


def test_confusion_counts():
    from gridfc.metrics import confusion
    c = confusion([1, 1, 0, 0, 0], [1, 0, 1, 0, 0])
    assert (c["TP"], c["FN"], c["FP"], c["TN"]) == (1, 1, 1, 2)
    assert c["recall"] == 0.5 and c["precision"] == 0.5 and np.isclose(c["false_alarm_rate"], 1 / 3)


def test_high_load_threshold_uses_only_days_before_d_minus_1():
    """The threshold for day D must not move when days D-1 and D change."""
    from gridfc.metrics import high_load_threshold
    t = pd.date_range("2024-01-01 05:00", periods=24 * 400, freq="h", tz="UTC")
    rng = np.random.default_rng(3)
    dem = pd.Series(rng.normal(100, 10, len(t)), index=t)
    tz = "America/New_York"
    thr = high_load_threshold(dem, tz, window=30, min_days=30)
    d = pd.Timestamp("2024-06-01")
    bumped = dem.copy()
    lt = pd.DatetimeIndex(t).tz_convert(tz).tz_localize(None).normalize()
    bumped[np.asarray(lt >= d - pd.Timedelta(days=1))] += 1000  # D-1 onward spikes
    assert high_load_threshold(bumped, tz, window=30, min_days=30)[d] == thr[d]
    prev = dem.groupby(lt).max().loc[d - pd.Timedelta(days=31): d - pd.Timedelta(days=2)]
    assert np.isclose(thr[d], prev.quantile(0.9))


def test_average_precision_matches_sklearn():
    from sklearn.metrics import average_precision_score
    from gridfc.metrics import average_precision
    rng = np.random.default_rng(4)
    y = rng.random(300) < 0.1
    s = np.round(rng.normal(y * 1.5, 1), 1)
    assert np.isclose(average_precision(y, s), average_precision_score(y, s))
