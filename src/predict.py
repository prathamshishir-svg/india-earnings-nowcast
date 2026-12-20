"""Make live predictions for a quarter that hasn't reported yet, and save them with
today's date so they can be committed to GitHub before results come out.

Run:  python src/predict.py --quarter FY27Q3            (stage picked from today's date)
      python src/predict.py --quarter FY27Q3 --stage 3
Then: git add predictions && git commit -m "FY27Q3 stage 3 predictions" && git push
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, PREDICTIONS, REVENUE_FILE, SIGNALS_FILE, load_companies, stage_as_of  # noqa: E402
from model import SectorModel, all_quarters, baseline_predictions, build_features, load_revenue, load_signals  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quarter", required=True, help="fiscal quarter, e.g. FY27Q3 (Oct-Dec 2026)")
    ap.add_argument("--stage", type=int, choices=[1, 2, 3])
    ap.add_argument("--today", help="pretend today is this date (for testing)")
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()

    today = pd.Timestamp(args.today) if args.today else pd.Timestamp.today().normalize()
    if args.stage is None:
        ready = [s for s in (1, 2, 3) if stage_as_of(args.quarter, s) <= today]
        if not ready:
            sys.exit(f"Too early: stage 1 for {args.quarter} is on {stage_as_of(args.quarter, 1).date()}")
        args.stage = ready[-1]
    as_of = stage_as_of(args.quarter, args.stage)

    rev_path = DATA / "sample" / "quarterly_revenue.csv" if args.sample else REVENUE_FILE
    sig_path = DATA / "sample" / "signals.csv" if args.sample else SIGNALS_FILE
    revenue, signals = load_revenue(rev_path), load_signals(sig_path)
    # never peek at results for the target quarter, even if they are already in the file
    revenue_known = revenue[revenue["reported_on"] <= today]
    revenue_known = revenue_known[revenue_known["fiscal_quarter"] != args.quarter]

    feats = build_features(revenue_known, signals, all_quarters(revenue_known, [args.quarter]), load_companies())
    train = feats[(feats["stage"] == args.stage) & (feats["reported_on"] <= as_of)]
    target = feats[(feats["fiscal_quarter"] == args.quarter) & (feats["stage"] == args.stage)].copy()
    model = SectorModel().fit(train)
    target = pd.concat([target, baseline_predictions(target), model.predict(target)], axis=1)

    target["pred_revenue_cr"] = (1 + target["model"]) * target["base_cr"]
    target["pred_low_cr"] = (1 + target["model_lo"]) * target["base_cr"]
    target["pred_high_cr"] = (1 + target["model_hi"]) * target["base_cr"]
    cols = ["company_id", "sector", "fiscal_quarter", "stage", "as_of", "base_cr", "model", "model_lo",
            "model_hi", "pred_revenue_cr", "pred_low_cr", "pred_high_cr", "volume_only", "last_quarter_growth"]
    out = target[cols].sort_values(["sector", "company_id"])
    skipped = out.loc[out["model"].isna(), "company_id"].tolist()
    out = out[out["model"].notna()]  # publish only companies the model could forecast
    out.insert(0, "made_on", today.date())

    PREDICTIONS.mkdir(exist_ok=True)
    stem = f"{'sample_' if args.sample else ''}{args.quarter}_stage{args.stage}_{today.date()}"
    out.to_csv(PREDICTIONS / f"{stem}.csv", index=False, date_format="%Y-%m-%d")

    lines = [f"# Revenue forecasts for {args.quarter}, stage {args.stage}",
             "", f"Made on {today.date()} using data published by {as_of.date()}.",
             "Year-on-year growth in revenue. Educational project, not investment advice.", "",
             "| Company | Forecast growth | 80% range | Forecast revenue (Rs crore) |", "| --- | --- | --- | --- |"]
    for _, r in out.iterrows():
        if pd.isna(r["model"]):
            lines.append(f"| {r['company_id']} | no forecast (missing data) | | |")
            continue
        lines.append(f"| {r['company_id']} | {r['model']*100:+.1f}% | {r['model_lo']*100:+.1f}% to "
                     f"{r['model_hi']*100:+.1f}% | {r['pred_revenue_cr']:,.0f} |")
    if skipped:
        lines += ["", f"Not covered yet (no data collected): {', '.join(skipped)}."]
    (PREDICTIONS / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved predictions/{stem}.csv and .md. Commit and push them now so the date is public.")


if __name__ == "__main__":
    main()
