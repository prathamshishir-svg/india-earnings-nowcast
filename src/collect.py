"""Turn raw downloads and hand-entered sheets into one tidy signals file.

Every signal ends up in data/signals/signals.csv with these columns:
    series_id     e.g. VAHAN_MARUTI, MARUTI_total_units, ICI_cement, RBI_personal_loans
    month         first day of the month the value describes (YYYY-MM-01)
    value         the number
    published_on  the date this value became public. The backtest never uses a value
                  before this date, which is what stops look-ahead bias.
    source        where it came from

Run:  python src/collect.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, SIGNALS_FILE, load_companies, split_list  # noqa: E402

MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

# Typical delays from month end to the data being public. Override per row in the
# hand-entered sheets with a real published_on date whenever you know it.
DEFAULT_LAG_DAYS = {
    "vahan": 3,    # dashboard updates daily; allow a few days for late registrations
    "sales": 1,    # companies release on the 1st of the next month
    "ici": 20,     # Office of the Economic Adviser: about 20 days after month end
    "rbi": 30,     # RBI sectoral credit: about a month after month end
}


def _default_published(month: pd.Series, kind: str) -> pd.Series:
    return month + pd.offsets.MonthEnd(0) + pd.Timedelta(days=DEFAULT_LAG_DAYS[kind])


# ---------------------------------------------------------------- Vahan ----

def parse_vahan_file(path: Path) -> pd.DataFrame:
    """Parse one Vahan dashboard Excel export (Y-axis = Maker, X-axis = Month Wise).

    Name each file with its calendar year, e.g. vahan_2024.xlsx. The parser looks for
    the header row that contains month names, so title rows above it don't matter.
    """
    m = re.search(r"(20\d\d)", path.stem)
    if not m:
        raise ValueError(f"{path.name}: put the calendar year in the file name, e.g. vahan_2024.xlsx")
    year = int(m.group(1))

    raw = pd.read_excel(path, header=None) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path, header=None)
    header_idx = None
    for i, row in raw.iterrows():
        cells = [str(c).strip().upper()[:3] for c in row.tolist()]
        if sum(c in MONTHS for c in cells) >= 2:
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"{path.name}: no header row with month names found")

    # Vahan exports often split the header over two rows ("Maker | Month Wise" above,
    # "JAN | FEB | ..." below), so fill blanks in the month row from the rows above it.
    header = []
    for j, c in enumerate(raw.iloc[header_idx].tolist()):
        name = "" if pd.isna(c) else str(c).strip()
        k = header_idx - 1
        while not name and k >= 0 and k >= header_idx - 3:
            above = raw.iat[k, j]
            name = "" if pd.isna(above) else str(above).strip()
            k -= 1
        header.append(name or f"col{j}")
    seen = {}
    for j, name in enumerate(header):  # make every column name unique
        if name in seen:
            seen[name] += 1
            header[j] = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
    body = raw.iloc[header_idx + 1:].copy()
    body.columns = header
    maker_col = next((c for c in header if "MAKER" in c.upper()), None)
    if maker_col is None:
        # fall back to the column with the most text (maker names) in it
        text_share = {c: body[c].astype(str).str.contains("[A-Za-z]", regex=True).mean() for c in header
                      if c.strip().upper()[:3] not in MONTHS}
        maker_col = max(text_share, key=text_share.get)

    rows = []
    for col in header:
        mon = col.strip().upper()[:3]
        if mon not in MONTHS:
            continue
        month = pd.Timestamp(year=year, month=MONTHS.index(mon) + 1, day=1)
        vals = pd.to_numeric(body[col].astype(str).str.replace(",", ""), errors="coerce")
        rows.append(pd.DataFrame({"maker": body[maker_col].astype(str).str.strip().str.upper(),
                                  "month": month, "registrations": vals}))
    out = pd.concat(rows, ignore_index=True).dropna(subset=["registrations"])
    return out[out["maker"].ne("") & ~out["maker"].isin(["NAN", "TOTAL"])]


def collect_vahan() -> pd.DataFrame:
    files = sorted(p for p in (RAW / "vahan").glob("*") if p.suffix.lower() in (".xlsx", ".xls", ".csv"))
    if not files:
        return pd.DataFrame()
    makers = pd.concat([parse_vahan_file(p) for p in files], ignore_index=True)
    companies = load_companies()
    out = []
    for _, c in companies.iterrows():
        patterns = split_list(c["vahan_maker_patterns"])
        if not patterns:
            continue
        mask = makers["maker"].apply(lambda name: any(p.upper() in name for p in patterns))
        matched = makers[mask]
        if matched.empty:
            print(f"  warning: no Vahan makers matched {patterns} for {c['company_id']}")
            continue
        s = matched.groupby("month", as_index=False)["registrations"].sum()
        s["series_id"] = f"VAHAN_{c['company_id']}"
        s = s.rename(columns={"registrations": "value"})
        s["published_on"] = _default_published(s["month"], "vahan")
        s["source"] = "Vahan dashboard"
        out.append(s)
        print(f"  Vahan {c['company_id']}: matched {sorted(matched['maker'].unique())[:4]}")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ------------------------------------------------- hand-entered sheets ----

def collect_sheet(kind: str) -> pd.DataFrame:
    """Read every CSV in data/raw/<kind>/ with columns:
    series_id, month (YYYY-MM), value, published_on (optional, YYYY-MM-DD), source_url (optional)
    """
    files = sorted((RAW / kind).glob("*.csv"))
    frames = []
    for p in files:
        df = pd.read_csv(p, dtype=str)
        if df.empty:
            continue
        missing = {"series_id", "month", "value"} - set(df.columns)
        if missing:
            raise ValueError(f"{p}: missing columns {missing}")
        df["month"] = pd.to_datetime(df["month"]).dt.to_period("M").dt.to_timestamp()
        df["value"] = pd.to_numeric(df["value"].str.replace(",", ""), errors="coerce")
        pub = pd.to_datetime(df.get("published_on"), errors="coerce") if "published_on" in df else pd.NaT
        df["published_on"] = pub
        df["published_on"] = df["published_on"].fillna(_default_published(df["month"], kind))
        df["source"] = df["source_url"] if "source_url" in df else kind
        frames.append(df[["series_id", "month", "value", "published_on", "source"]].dropna(subset=["value"]))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    parts = []
    print("Vahan files ...")
    parts.append(collect_vahan())
    for kind in ("sales", "ici", "rbi"):
        print(f"{kind} sheets ...")
        parts.append(collect_sheet(kind))
    parts = [p for p in parts if not p.empty]
    if not parts:
        print("No raw data found. See README: 'Collecting the data'.")
        return
    signals = pd.concat(parts, ignore_index=True)
    dupes = signals.duplicated(["series_id", "month"], keep="last")
    if dupes.any():
        print(f"  note: {dupes.sum()} duplicate series/month rows; keeping the last one")
        signals = signals[~dupes]
    signals = signals.sort_values(["series_id", "month"])
    SIGNALS_FILE.parent.mkdir(parents=True, exist_ok=True)
    signals.to_csv(SIGNALS_FILE, index=False, date_format="%Y-%m-%d")
    summary = signals.groupby("series_id")["month"].agg(["min", "max", "count"])
    print(summary.to_string())
    print(f"Wrote {len(signals)} rows to {SIGNALS_FILE}")


if __name__ == "__main__":
    main()
