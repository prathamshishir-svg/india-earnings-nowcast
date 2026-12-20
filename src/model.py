"""Features, baselines and the nowcasting model.

The target is year-on-year growth in quarterly revenue:
    growth = revenue(q) / revenue(same quarter last year) - 1
If a filing gives a restated "comparable prior-year" figure (after a merger), that
figure is used as the base instead.

A forecast is made at three stages of each quarter (see common.stage_as_of):
    stage 1: one month of signal data in,  stage 2: two months,  stage 3: all three.
Every feature only uses data with published_on on or before that stage's date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (COVID_QUARTERS, fiscal_quarter, load_companies, quarter_months,
                    shift_quarter, split_list, stage_as_of)

SIGNAL_TYPES = ["vahan", "sales", "ici", "rbi"]


# ------------------------------------------------------------- loading ----

def _require(path) -> None:
    from pathlib import Path
    if not Path(path).exists():
        raise SystemExit(f"Missing {path}. Collect the data first (README: 'Collecting the real data'), "
                         "or add --sample to use synthetic data.")


def load_revenue(path) -> pd.DataFrame:
    _require(path)
    rev = pd.read_csv(path, dtype={"company_id": str, "fiscal_quarter": str})
    rev["revenue_cr"] = pd.to_numeric(rev["revenue_cr"], errors="coerce")
    rev["comparable_prior_year_cr"] = pd.to_numeric(rev.get("comparable_prior_year_cr"), errors="coerce")
    rev["reported_on"] = pd.to_datetime(rev["reported_on"], errors="coerce")
    rev = rev.dropna(subset=["revenue_cr"]).drop_duplicates(["company_id", "fiscal_quarter"], keep="last")
    # base for growth: restated comparable figure if given, else last year's reported figure
    last_year = rev[["company_id", "fiscal_quarter", "revenue_cr"]].copy()
    last_year["fiscal_quarter"] = last_year["fiscal_quarter"].map(lambda q: shift_quarter(q, 4))
    last_year = last_year.rename(columns={"revenue_cr": "prior_year_reported_cr"})
    rev = rev.merge(last_year, on=["company_id", "fiscal_quarter"], how="left")
    rev["base_cr"] = rev["comparable_prior_year_cr"].fillna(rev["prior_year_reported_cr"])
    rev["growth"] = rev["revenue_cr"] / rev["base_cr"] - 1
    return rev


def load_signals(path) -> pd.DataFrame:
    _require(path)
    sig = pd.read_csv(path, parse_dates=["month", "published_on"])
    return sig


def company_series(companies: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    """company_id -> {signal type -> [series ids]}."""
    out = {}
    for _, c in companies.iterrows():
        out[c["company_id"]] = {
            "vahan": [f"VAHAN_{c['company_id']}"] if split_list(c["vahan_maker_patterns"]) else [],
            "sales": split_list(c["sales_series"]),
            "ici": split_list(c["ici_series"]),
            "rbi": split_list(c["rbi_series"]),
        }
    return out


# ------------------------------------------------------------ features ----

def _yoy_partial(sig_by_series: dict, series: str, fq: str, k: int, as_of: pd.Timestamp) -> float:
    """Growth of the first k months of quarter fq vs the same months a year earlier,
    using only values published on or before as_of."""
    s = sig_by_series.get(series)
    if s is None:
        return np.nan
    s = s[s["published_on"] <= as_of]
    if s.empty:
        return np.nan
    # Use whichever of the first k months are already out. Slow sources (Core Industries
    # ~20 days, RBI ~30 days) will have fewer months in than fast ones at the same date.
    cur_sum = prev_sum = 0.0
    used = 0
    for m in quarter_months(fq)[:k]:
        p = m - pd.DateOffset(years=1)
        if m in s.index and p in s.index:
            cur_sum += float(s.at[m, "value"])
            prev_sum += float(s.at[p, "value"])
            used += 1
    if used == 0 or prev_sum == 0:
        return np.nan
    return cur_sum / prev_sum - 1


def build_features(revenue: pd.DataFrame, signals: pd.DataFrame, quarters: list[str],
                   companies: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (company, quarter, stage) with features known at that stage's date."""
    companies = load_companies() if companies is None else companies
    series_map = company_series(companies)
    sig_by_series = {sid: g.set_index("month").sort_index() for sid, g in signals.groupby("series_id")}
    rev_idx = revenue.set_index(["company_id", "fiscal_quarter"])
    sector = companies.set_index("company_id")["sector"].to_dict()

    rows = []
    for cid, types in series_map.items():
        crev = revenue[revenue["company_id"] == cid].sort_values("fiscal_quarter")
        for fq in quarters:
            for stage in (1, 2, 3):
                as_of = stage_as_of(fq, stage)
                row = {"company_id": cid, "sector": sector[cid], "fiscal_quarter": fq,
                       "stage": stage, "as_of": as_of}
                for t in SIGNAL_TYPES:
                    vals = [_yoy_partial(sig_by_series, s, fq, stage, as_of) for s in types[t]]
                    vals = [v for v in vals if not np.isnan(v)]
                    row[f"sig_{t}"] = float(np.mean(vals)) if vals else np.nan
                # best available volume signal: wholesale sales (closest to revenue), else
                # registrations, else sector production or credit
                row["sig_volume"] = next((row[f"sig_{t}"] for t in ("sales", "vahan", "ici", "rbi")
                                          if not np.isnan(row[f"sig_{t}"])), np.nan)
                # latest revenue growth that was public on as_of
                known = crev[(crev["reported_on"] <= as_of) & crev["growth"].notna()]
                row["lag_growth"] = known["growth"].iloc[-1] if not known.empty else np.nan
                if (cid, fq) in rev_idx.index:
                    r = rev_idx.loc[(cid, fq)]
                    row.update(target=r["growth"], revenue_cr=r["revenue_cr"], base_cr=r["base_cr"],
                               reported_on=r["reported_on"])
                else:
                    last = rev_idx.loc[(cid, shift_quarter(fq, -4))] if (cid, shift_quarter(fq, -4)) in rev_idx.index else None
                    row.update(target=np.nan, revenue_cr=np.nan,
                               base_cr=last["revenue_cr"] if last is not None else np.nan,
                               reported_on=pd.NaT)
                rows.append(row)
    return pd.DataFrame(rows)


# -------------------------------------------------------------- models ----

# sig_volume carries wholesale sales where a company has them, so the model can use them
# even when only some companies in a sector do; sig_vahan is kept as a second view.
FEATURES = ["sig_volume", "sig_vahan", "sig_ici", "sig_rbi", "lag_growth"]


def baseline_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Simple rules the model has to beat."""
    out = pd.DataFrame(index=df.index)
    out["no_growth"] = 0.0
    out["last_quarter_growth"] = df["lag_growth"]
    # 'volume only': revenue grows exactly as the main volume signal does
    vol = df["sig_sales"].combine_first(df["sig_vahan"]).combine_first(df["sig_ici"]).combine_first(df["sig_rbi"])
    out["volume_only"] = vol
    return out


class SectorModel:
    """Ridge regression per sector and stage, on signal growth, last quarter's growth and
    a company effect (each company's typical price/mix drift on top of volume)."""

    def __init__(self, alpha: float = 1.0, min_coverage: float = 0.7, min_rows: int = 12):
        self.alpha, self.min_coverage, self.min_rows = alpha, min_coverage, min_rows
        self.fitted: dict = {}

    def _design(self, df, cols, companies):
        X = df[cols].copy()
        for c in companies:
            X[f"co_{c}"] = (df["company_id"] == c).astype(float)
        return X

    def fit(self, train: pd.DataFrame) -> "SectorModel":
        train = train[train["target"].notna() & ~train["fiscal_quarter"].isin(COVID_QUARTERS)]
        for (sector, stage), g in train.groupby(["sector", "stage"]):
            cols = [c for c in FEATURES if g[c].notna().mean() >= self.min_coverage]
            g = g.dropna(subset=cols)
            if not cols or len(g) < self.min_rows:
                continue
            companies = sorted(g["company_id"].unique())
            X = self._design(g, cols, companies)
            pipe = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(X, g["target"])
            resid = g["target"] - pipe.predict(X)
            self.fitted[(sector, stage)] = dict(pipe=pipe, cols=cols, companies=companies,
                                                 lo=float(resid.quantile(0.1)), hi=float(resid.quantile(0.9)),
                                                 n=len(g))
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index, columns=["model", "model_lo", "model_hi"], dtype=float)
        for (sector, stage), g in df.groupby(["sector", "stage"]):
            f = self.fitted.get((sector, stage))
            if f is None:
                continue
            ok = g.dropna(subset=f["cols"])
            if ok.empty:
                continue
            pred = f["pipe"].predict(self._design(ok, f["cols"], f["companies"]))
            out.loc[ok.index, "model"] = pred
            out.loc[ok.index, "model_lo"] = pred + f["lo"]
            out.loc[ok.index, "model_hi"] = pred + f["hi"]
        return out

    def describe(self) -> pd.DataFrame:
        rows = []
        for (sector, stage), f in self.fitted.items():
            coefs = f["pipe"][-1].coef_[: len(f["cols"])]
            rows.append({"sector": sector, "stage": stage, "rows": f["n"],
                         **{c: round(float(v), 4) for c, v in zip(f["cols"], coefs)}})
        return pd.DataFrame(rows)


def all_quarters(revenue: pd.DataFrame, extra: list[str] | None = None) -> list[str]:
    qs = set(revenue["fiscal_quarter"]) | set(extra or [])
    return sorted(qs, key=lambda q: (int(q[2:4]), int(q[-1])))


def current_quarter(today=None) -> str:
    return fiscal_quarter(pd.Timestamp(today) if today else pd.Timestamp.today())
