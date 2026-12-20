"""Walk-forward backtest.

For every test quarter and stage, the model is trained only on quarters whose results
were public by that stage's date, then predicts the test quarter. Nothing from the
future leaks in: features respect published_on, training respects reported_on.

Run:  python src/backtest.py --first-test FY24Q1
      python src/backtest.py --sample      (uses the synthetic sample data)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RESULTS, REVENUE_FILE, SIGNALS_FILE, load_companies  # noqa: E402
from model import SectorModel, all_quarters, baseline_predictions, build_features, load_revenue, load_signals  # noqa: E402

METHODS = ["model", "volume_only", "last_quarter_growth", "no_growth"]


def walk_forward(feats: pd.DataFrame, first_test: str) -> pd.DataFrame:
    quarters = sorted(feats["fiscal_quarter"].unique(), key=lambda q: (int(q[2:4]), int(q[-1])))
    tests = [q for q in quarters if (int(q[2:4]), int(q[-1])) >= (int(first_test[2:4]), int(first_test[-1]))]
    out = []
    for fq in tests:
        for stage in (1, 2, 3):
            test = feats[(feats["fiscal_quarter"] == fq) & (feats["stage"] == stage) & feats["target"].notna()]
            if test.empty:
                continue
            as_of = test["as_of"].iloc[0]
            train = feats[(feats["stage"] == stage) & (feats["reported_on"] <= as_of)]
            model = SectorModel().fit(train)
            pred = pd.concat([test, baseline_predictions(test), model.predict(test)], axis=1)
            out.append(pred)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def score(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # compare every method on the same rows: those the model could forecast
    preds = preds[preds["model"].notna()]
    for (sector, stage), g in preds.groupby(["sector", "stage"]):
        for m in METHODS:
            ok = g[g[m].notna()]
            if ok.empty:
                continue
            err = (ok[m] - ok["target"]) * 100  # percentage points of growth
            rows.append({
                "sector": sector, "stage": stage, "method": m, "n": len(ok),
                "mae_pp": err.abs().mean(), "median_ae_pp": err.abs().median(),
                # error on the revenue level, which is what a reader sees
                "mape_revenue_pct": (((1 + ok[m]) * ok["base_cr"] - ok["revenue_cr"]).abs() / ok["revenue_cr"]).mean() * 100,
                "coverage_80pct": ((ok["target"] >= ok["model_lo"]) & (ok["target"] <= ok["model_hi"])).mean() * 100 if m == "model" else np.nan,
            })
    return pd.DataFrame(rows).sort_values(["sector", "stage", "mae_pp"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-test", default="FY24Q1")
    ap.add_argument("--sample", action="store_true", help="run on data/sample instead of real data")
    args = ap.parse_args()

    rev_path = DATA / "sample" / "quarterly_revenue.csv" if args.sample else REVENUE_FILE
    sig_path = DATA / "sample" / "signals.csv" if args.sample else SIGNALS_FILE
    revenue, signals = load_revenue(rev_path), load_signals(sig_path)
    if revenue.empty:
        sys.exit(f"No revenue rows in {rev_path}. Fill it in first (see README).")

    feats = build_features(revenue, signals, all_quarters(revenue), load_companies())
    preds = walk_forward(feats, args.first_test)
    if preds.empty:
        sys.exit("No test quarters with results yet. Try an earlier --first-test.")
    scores = score(preds)

    tag = "sample_" if args.sample else ""
    RESULTS.mkdir(exist_ok=True)
    preds.to_csv(RESULTS / f"{tag}backtest_predictions.csv", index=False, date_format="%Y-%m-%d")
    scores.to_csv(RESULTS / f"{tag}backtest_scores.csv", index=False)
    pd.set_option("display.width", 140)
    print(scores.round(2).to_string(index=False))
    print(f"\nSaved to {RESULTS}/{tag}backtest_*.csv")


if __name__ == "__main__":
    main()
