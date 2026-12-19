# India earnings nowcast

Forecasts year-on-year quarterly revenue growth for Indian listed companies from public
monthly data (vehicle registrations, monthly sales, cement production, bank credit),
**before** the companies report. Every forecast is saved with its date and committed to
GitHub, so the track record can't be faked.

Educational project, not investment advice. It publishes revenue forecasts only, never
buy or sell calls.

## How it works

1. **Signals.** Monthly data is collected into `data/signals/signals.csv`. Each value carries
   `published_on`, the date it became public.
2. **Features.** For each company, quarter and stage, the year-on-year growth of each signal
   is computed using only values published by that stage's date:
   - stage 1: 10 days after month 1 of the quarter
   - stage 2: 10 days after month 2
   - stage 3: 10 days after the quarter ends
   Last quarter's reported revenue growth is also a feature.
3. **Model.** A ridge regression per sector and stage, with a company effect for each
   company's usual price and mix drift. COVID quarters (FY21, FY22Q1) are left out of training.
4. **Baselines.** The model has to beat: no growth, last quarter's growth, and volume growth
   alone ("revenue grows as volumes do").
5. **Walk-forward backtest.** Each test quarter is predicted by a model trained only on
   results that were public at the time.

Fiscal quarters follow the Indian year: FY27Q3 = October to December 2026.

## Setup

```
pip install -r requirements.txt
```

## Try it on sample data first

The sample data is **synthetic**: realistic shapes, made-up numbers.

```
python src/make_sample_data.py
python src/backtest.py --sample --first-test FY24Q1
python src/predict.py --sample --quarter FY27Q3 --today 2026-12-19
streamlit run app.py -- --sample
```

## Collecting the real data

Company list and settings: `config/companies.csv`. Record every adjustment in
`data/notes/data_notes.md`.

### 1. Quarterly revenue: `data/revenue/quarterly_revenue.csv`

One row per company per quarter, from the official results filing (NSE/BSE) or the
company's results press release. Aim for FY17Q1 onwards.

| column | what to enter |
| --- | --- |
| company_id | as in `config/companies.csv` |
| fiscal_quarter | e.g. FY26Q3 |
| revenue_cr | Rs crore, on the basis in `companies.csv` (e.g. consolidated revenue from operations) |
| reported_on | the date results were announced, YYYY-MM-DD |
| basis | the line item you used |
| comparable_prior_year_cr | only if the filing restates last year's figure after a merger; otherwise leave empty |
| source_url, note | link to the filing, anything unusual |

Use the **same line item every quarter**. The same quarter often appears with several
different "revenue" numbers in the news.

### 2. Vahan registrations: `data/raw/vahan/`

On the [Vahan dashboard](https://vahan.parivahan.gov.in/vahan4dashboard/vahan/dashboardview.xhtml),
set Y-axis = Maker, X-axis = Month Wise, state = All, and pick a calendar year. Download the
Excel and save it as `vahan_<year>.xlsx` (e.g. `vahan_2024.xlsx`). Repeat for 2016 to 2026.
`collect.py` matches maker names using `vahan_maker_patterns` in `companies.csv`; check its
printout and fix any pattern that matched nothing.

### 3. Monthly sales and volumes: `data/raw/sales/monthly_sales.csv`

From each company's monthly sales press release (1st of each month), or quarterly volumes
in results releases for cement. Columns: `series_id, month (YYYY-MM), value, published_on, source_url`.
Series names must match `sales_series` in `companies.csv`, e.g. `MARUTI_total_units`.

### 4. Core Industries cement index: `data/raw/ici/core_industries.csv`

Monthly cement index from the Office of the Economic Adviser press releases
([eaindustry.nic.in](https://eaindustry.nic.in)). Series `ICI_cement`. Use the release date
as `published_on`. The base year changed to 2022-23: join the old and new series using
growth rates, not levels, and note how you did it.

### 5. RBI bank credit: `data/raw/rbi/sectoral_credit.csv`

From RBI's monthly "Sectoral Deployment of Bank Credit" releases. Series
`RBI_nonfood_credit`, `RBI_personal_loans`, `RBI_industry` (outstanding, Rs crore). RBI
moved to end-of-month data from December 2025: note the break.

Then:

```
python src/collect.py
python src/backtest.py --first-test FY24Q1
```

## Making live forecasts

```
python src/predict.py --quarter FY27Q3
git add predictions && git commit -m "FY27Q3 forecasts" && git push
```

The stage is picked from today's date. Commit **before** each company's results date. After
results come in, add them to the revenue file and run `python src/score_live.py`.

## Known limits

- Government data gets revised. Values downloaded today may differ from what was first
  published, so the backtest is slightly optimistic. Live forecasts don't have this problem.
- About 30 quarters per company is little data. Keep the model simple.
- Mergers and restatements must be handled by hand in the revenue file.

## Project layout

```
config/companies.csv         companies, sectors, signal mapping
data/raw/                    your downloads and hand-entered sheets
data/signals/signals.csv     built by collect.py
data/revenue/                quarterly revenue (the answers)
data/notes/data_notes.md     every adjustment, per company
src/collect.py               raw data -> signals.csv
src/model.py                 features, baselines, model
src/backtest.py              walk-forward backtest
src/predict.py               live forecasts, saved with date
src/score_live.py            score live forecasts against results
src/make_sample_data.py      synthetic data for testing
app.py                       Streamlit dashboard
```
