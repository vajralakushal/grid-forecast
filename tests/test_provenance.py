import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridfc import provenance
from gridfc.models.baselines import SeasonalNaive

ROOT = Path(__file__).resolve().parents[1]


def frame(n=48):
    t = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"demand": np.arange(n, dtype=float)}, index=t)


def test_record_then_check_flags_changed_data_and_code(tmp_path):
    f = frame()
    rec = provenance.record("weekly_naive", SeasonalNaive(lag_h=168), f, "2025-01-01", "2025-01-02",
                            rows=24, seconds=1.0, out=tmp_path)
    assert rec["code_files"] == ["src/gridfc/harness.py", "src/gridfc/models/baselines.py"]
    assert len((tmp_path / "runs.jsonl").read_text().splitlines()) == 1
    assert provenance.check(["weekly_naive"], f, out=tmp_path).loc["weekly_naive", "status"] == "current"

    changed = f.copy()
    changed.iloc[5, 0] += 1  # one cleaned value differs
    assert provenance.check(["weekly_naive"], changed, out=tmp_path).loc["weekly_naive", "status"] == "data changed"

    meta = tmp_path / "weekly_naive.meta.json"
    m = json.loads(meta.read_text())
    m["code_hash"] = "0" * 16  # as if baselines.py or harness.py had been edited since
    meta.write_text(json.dumps(m))
    assert provenance.check(["weekly_naive"], f, out=tmp_path).loc["weekly_naive", "status"] == "code changed"
    assert provenance.check(["lgbm"], f, out=tmp_path).loc["lgbm", "status"] == "no record"


@pytest.mark.skipif(not (ROOT / "reports" / "build.py").exists(),
                    reason="reports/ is local only (gitignored)")
def test_report_rejects_typed_in_numbers(tmp_path):
    """Decimals in report text must be computed (\\V) or marked \\fixed; layout and
    comments are ignored."""
    sys.path.insert(0, str(ROOT / "reports"))
    import build
    tex = tmp_path / "t.tex"
    tex.write_text("\n".join([
        r"\includegraphics[width=0.85\linewidth]{x}",       # layout: ok
        r"MAPE is \V{lgbm_mape}\% (version \fixed{3.0.2})",  # computed / marked: ok
        r"% an old note: 2.94",                              # comment: ok
        r"PJM scores 2.54\% and runs 1.57\% low",            # typed in: flagged
        r"a 10\% share, then 4.12 later",                    # after an escaped \%: flagged
    ]))
    assert build.hardcoded_numbers(tex) == ["t.tex:4: 2.54, 1.57", "t.tex:5: 4.12"]
    for name in ["report.tex", "models.tex"]:
        assert build.hardcoded_numbers(ROOT / "reports" / name) == []
