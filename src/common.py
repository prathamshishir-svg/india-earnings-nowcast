"""Shared paths and Indian fiscal-quarter helpers.

Indian fiscal year FY27 runs April 2026 to March 2027.
  Q1 = Apr-Jun, Q2 = Jul-Sep, Q3 = Oct-Dec, Q4 = Jan-Mar.
So FY27Q3 = October-December 2026, reported by 14 February 2027.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
DATA = ROOT / "data"
RAW = DATA / "raw"
SIGNALS_FILE = DATA / "signals" / "signals.csv"
REVENUE_FILE = DATA / "revenue" / "quarterly_revenue.csv"
PREDICTIONS = ROOT / "predictions"
RESULTS = ROOT / "results"

# Quarters to keep out of model training: the COVID shock and its base effect.
COVID_QUARTERS = {"FY21Q1", "FY21Q2", "FY21Q3", "FY21Q4", "FY22Q1"}


def load_companies() -> pd.DataFrame:
    df = pd.read_csv(CONFIG / "companies.csv", dtype=str).fillna("")
    return df


def split_list(cell: str) -> list[str]:
    return [x.strip() for x in str(cell).split("|") if x.strip()]


def fiscal_quarter(ts) -> str:
    """Calendar date -> fiscal quarter label like 'FY27Q3'."""
    ts = pd.Timestamp(ts)
    fy = ts.year + 1 if ts.month >= 4 else ts.year
    q = ((ts.month - 4) % 12) // 3 + 1
    return f"FY{fy % 100:02d}Q{q}"


def quarter_months(fq: str) -> list[pd.Timestamp]:
    """'FY27Q3' -> [2026-10-01, 2026-11-01, 2026-12-01]."""
    fy = 2000 + int(fq[2:4])
    q = int(fq[-1])
    start_month = 4 + 3 * (q - 1)  # 4, 7, 10, 13
    year = fy - 1
    if start_month > 12:
        start_month -= 12
        year += 1
    start = pd.Timestamp(year=year, month=start_month, day=1)
    return [start + pd.DateOffset(months=i) for i in range(3)]


def quarter_end(fq: str) -> pd.Timestamp:
    return quarter_months(fq)[-1] + pd.offsets.MonthEnd(0)


def shift_quarter(fq: str, n: int) -> str:
    """Move a fiscal quarter label by n quarters (n=-4 gives the same quarter last year)."""
    fy = int(fq[2:4])
    q = int(fq[-1]) - 1 + n
    fy += q // 4
    q = q % 4
    return f"FY{fy:02d}Q{q + 1}"


def quarter_range(first: str, last: str) -> list[str]:
    out, cur = [], first
    while True:
        out.append(cur)
        if cur == last:
            return out
        cur = shift_quarter(cur, 1)
        if len(out) > 400:
            raise ValueError(f"bad range {first}..{last}")


def stage_as_of(fq: str, stage: int) -> pd.Timestamp:
    """The date a forecast is made at each stage.

    stage 1, 2: 10 days after month 1 or 2 of the quarter ends (mid-quarter nowcasts)
    stage 3:    10 days after the quarter ends (all monthly data out, results not yet)
    """
    months = quarter_months(fq)
    return months[stage - 1] + pd.offsets.MonthEnd(0) + pd.Timedelta(days=10)
