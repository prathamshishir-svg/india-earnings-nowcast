"""Score saved live predictions against actual results once companies report.

Run:  python src/score_live.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PREDICTIONS, RESULTS, REVENUE_FILE  # noqa: E402
from model import load_revenue  # noqa: E402


def main() -> None:
    files = sorted(p for p in PREDICTIONS.glob("FY*_stage*_*.csv"))
    if not files:
        sys.exit("No saved predictions yet.")
    preds = pd.concat([pd.read_csv(p).assign(file=p.name) for p in files], ignore_index=True)
    actual = load_revenue(REVENUE_FILE)[["company_id", "fiscal_quarter", "revenue_cr", "growth", "reported_on"]]
    m = preds.merge(actual, on=["company_id", "fiscal_quarter"], how="left")
    m = m[m["growth"].notna()]
    m["made_on"] = pd.to_datetime(m["made_on"])
    late = m[m["made_on"] >= m["reported_on"]]
    if not late.empty:
        print(f"Dropping {len(late)} predictions made on or after the results date (they don't count).")
        m = m[m["made_on"] < m["reported_on"]]
    for col in ("model", "volume_only", "last_quarter_growth"):
        m[f"err_{col}_pp"] = (m[col] - m["growth"]) * 100
    m["in_range"] = (m["growth"] >= m["model_lo"]) & (m["growth"] <= m["model_hi"])
    RESULTS.mkdir(exist_ok=True)
    m.to_csv(RESULTS / "live_scores.csv", index=False, date_format="%Y-%m-%d")
    summary = m.groupby(["fiscal_quarter", "stage"]).agg(
        n=("company_id", "count"),
        model_mae_pp=("err_model_pp", lambda s: s.abs().mean()),
        volume_only_mae_pp=("err_volume_only_pp", lambda s: s.abs().mean()),
        last_quarter_mae_pp=("err_last_quarter_growth_pp", lambda s: s.abs().mean()),
        in_80pct_range=("in_range", "mean"))
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
