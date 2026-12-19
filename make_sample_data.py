"""Generate SYNTHETIC data so the pipeline can be tested before real data is collected.

None of these numbers are real. They only have realistic shapes: trends, festive-season
peaks, a COVID crash in 2020, publication delays and restatement-free history.

Run:  python src/make_sample_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, fiscal_quarter, load_companies, quarter_end, quarter_months, quarter_range, split_list  # noqa: E402

rng = np.random.default_rng(7)
MONTHS = pd.date_range("2016-04-01", "2026-11-01", freq="MS")
LAST_REPORTED = "FY27Q2"   # Jul-Sep 2026 has reported; Oct-Dec 2026 has not
FESTIVE = {10: 1.18, 11: 1.08, 3: 1.10, 4: 0.92, 6: 0.94}


def covid(m: pd.Timestamp) -> float:
    return {pd.Timestamp("2020-04-01"): 0.05, pd.Timestamp("2020-05-01"): 0.35,
            pd.Timestamp("2020-06-01"): 0.7, pd.Timestamp("2020-07-01"): 0.85}.get(m, 1.0)


def volume_series(level: float, growth: float, cyc: float) -> np.ndarray:
    t = np.arange(len(MONTHS)) / 12
    cycle = 1 + cyc * np.sin(2 * np.pi * t / 4.5 + rng.uniform(0, 6))
    season = np.array([FESTIVE.get(m.month, 1.0) for m in MONTHS])
    noise = np.exp(rng.normal(0, 0.05, len(MONTHS)))
    shock = np.array([covid(m) for m in MONTHS])
    return level * (1 + growth) ** t * cycle * season * noise * shock


def main() -> None:
    companies = load_companies()
    sig_rows, rev_rows = [], []
    lag = {"vahan": 3, "sales": 1, "ici": 20, "rbi": 30}

    def add(series_id, values, kind, src):
        for m, v in zip(MONTHS, values):
            sig_rows.append({"series_id": series_id, "month": m.date(), "value": round(float(v), 1),
                             "published_on": (m + pd.offsets.MonthEnd(0) + pd.Timedelta(days=lag[kind])).date(),
                             "source": f"SYNTHETIC {src}"})

    ici = volume_series(100, 0.06, 0.05)
    add("ICI_cement", ici, "ici", "core industries")
    credit = {"RBI_nonfood_credit": volume_series(1e5, 0.13, 0.04) / np.array([FESTIVE.get(m.month, 1) for m in MONTHS]),
              "RBI_personal_loans": volume_series(2.5e4, 0.17, 0.05) / np.array([FESTIVE.get(m.month, 1) for m in MONTHS]),
              "RBI_industry": volume_series(3e4, 0.08, 0.06) / np.array([FESTIVE.get(m.month, 1) for m in MONTHS])}
    for sid, v in credit.items():
        add(sid, np.maximum.accumulate(v * 0.2) + v * 0.8, "rbi", "bank credit")

    quarters = quarter_range("FY17Q1", LAST_REPORTED)
    for _, c in companies.iterrows():
        cid, sector = c["company_id"], c["sector"]
        if sector == "autos":
            vol = volume_series(rng.uniform(2e4, 1.6e5), rng.uniform(0.03, 0.09), 0.08)
            for sid in split_list(c["sales_series"]):
                add(sid, vol * rng.uniform(0.3, 1.0), "sales", "monthly sales")
            add(f"VAHAN_{cid}", vol * rng.uniform(0.6, 0.9) * np.exp(rng.normal(0, 0.06, len(MONTHS))), "vahan", "Vahan")
            price_growth, unit_price = rng.uniform(0.03, 0.07), rng.uniform(0.0005, 0.002)  # Rs crore per unit
        elif sector == "cement":
            share = rng.uniform(0.05, 0.25) * (1 + rng.uniform(-0.01, 0.03)) ** (np.arange(len(MONTHS)) / 12)
            vol = ici * share * 1e5 * np.exp(rng.normal(0, 0.04, len(MONTHS)))
            for sid in split_list(c["sales_series"]):
                add(sid, vol / 1e4, "sales", "dispatch volumes")
            price_growth, unit_price = rng.uniform(0.01, 0.04), rng.uniform(0.0015, 0.003)
        else:
            series = split_list(c["rbi_series"])
            base = np.mean([credit[s] for s in series], axis=0)
            vol = base * rng.uniform(0.5, 3.0) * (1 + rng.uniform(-0.02, 0.04)) ** (np.arange(len(MONTHS)) / 12)
            price_growth, unit_price = rng.uniform(-0.01, 0.02), rng.uniform(0.006, 0.01)

        monthly = pd.Series(vol, index=MONTHS)
        for fq in quarters:
            months = quarter_months(fq)
            years = (months[0] - MONTHS[0]).days / 365.25
            price = unit_price * (1 + price_growth) ** years * np.exp(rng.normal(0, 0.025))
            revenue = monthly.reindex(months).sum() * price
            reported = quarter_end(fq) + pd.Timedelta(days=int(rng.integers(15, 45)))
            rev_rows.append({"company_id": cid, "fiscal_quarter": fq, "revenue_cr": round(revenue, 1),
                             "reported_on": reported.date(), "basis": c["revenue_basis"],
                             "comparable_prior_year_cr": "", "source_url": "SYNTHETIC", "note": "sample data"})

    out = DATA / "sample"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sig_rows).to_csv(out / "signals.csv", index=False)
    pd.DataFrame(rev_rows).to_csv(out / "quarterly_revenue.csv", index=False)
    print(f"Wrote {len(sig_rows)} signal rows and {len(rev_rows)} revenue rows to {out} (SYNTHETIC)")


if __name__ == "__main__":
    main()
