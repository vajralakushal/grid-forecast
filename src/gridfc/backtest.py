"""Run one or more models through the shared harness and save results.

  uv run python -m gridfc.backtest --model weekly_naive
  uv run python -m gridfc.backtest --model all --start 2025-01-01
  uv run python -m gridfc.backtest --model linear --no-benchmark   # parallel runs

Each model writes data/backtests/<name>.parquet, so models can run in parallel
(separate terminals or machines) and be compared later with gridfc.report. Each run
also writes <name>.meta.json and appends to runs.jsonl (see provenance.py), so the
reports can flag results made with older code or data.
"""
import argparse
import time

from .harness import OUT, load_frame, operator_benchmark, run_backtest
from .models import REGISTRY
from .provenance import record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all", help=f"one of {list(REGISTRY)} or 'all'")
    ap.add_argument("--start", default="2025-01-01", help="first target day (Eastern)")
    ap.add_argument("--end", default="2100-01-01", help="last target day (Eastern)")
    ap.add_argument("--no-benchmark", action="store_true",
                    help="don't rewrite the PJM benchmark files (use when running in parallel)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    frame = load_frame()
    end = min(args.end, str(frame.index[-1].date()))

    if not args.no_benchmark:
        for name, column in [("pjm_operator", "operator_fcst_aligned"),
                             ("pjm_operator_as_published", "operator_fcst")]:
            t0 = time.time()
            res = operator_benchmark(frame, args.start, end, column=column, name=name)
            res.to_parquet(OUT / f"{name}.parquet", index=False)
            record(name, None, frame, args.start, end, len(res), time.time() - t0)

    names = list(REGISTRY) if args.model == "all" else [args.model]
    for name in names:
        print(f"backtesting {name} ...", flush=True)
        model = REGISTRY[name]()
        t0 = time.time()
        res = run_backtest(model, frame, args.start, end)
        res.to_parquet(OUT / f"{name}.parquet", index=False)
        record(name, model, frame, args.start, end, len(res), time.time() - t0)
        print(f"  wrote {len(res):,} rows")


if __name__ == "__main__":
    main()
