# Nowcasting quarterly revenue of Indian automakers

A model that forecasts each company's year-on-year revenue growth **before the company reports**, using public monthly data: vehicle registrations (Vahan) and wholesale dispatches. Every live forecast is committed to this repo with its date, so the track record can be checked.

Educational project. Revenue forecasts only, no buy or sell recommendations, not investment advice.

## Results

**Walk-forward backtest**, October 2022 to September 2026, 7 listed automakers, 110 forecasts per stage. Each forecast uses only data that was public on the forecast date, and the model is retrained each quarter on results available by then.

| When the forecast is made | Model | Last quarter's growth | Volume growth only | No growth |
| --- | --- | --- | --- | --- |
| One month into the quarter | **9.9** | 12.6 | 13.7 | 19.1 |
| Two months in | **8.7** | 8.8 | 9.9 | 19.1 |
| Ten days after quarter end | **7.4** | 8.8 | 8.7 | 19.1 |

*Average absolute error, in percentage points of year-on-year revenue growth. Lower is better.*

- Ten days after quarter end, the revenue forecast is on average **6.2% away** from the reported figure.
- The 80% forecast ranges contained the actual result **87–92%** of the time.
- Adding wholesale dispatch data for Bajaj Auto cut its error from 10.3 to **6.3** points (−39%). Registrations miss exports and dealer stock changes; dispatches do not.

April–September 2022 is left out of the headline numbers: those quarters are compared against the 2021 COVID lockdown, giving growth of up to 186% that no model trained on normal years can predict.

## Live forecasts

### October–December 2026 (FY27Q3), made 20 December 2026

Made two months into the quarter, before December sales data existed and before any company reported. Committed in [`4d6ec88`](https://github.com/prathamshishir-svg/india-earnings-nowcast/commit/4d6ec88).

| Company | Forecast growth | 80% range | Forecast revenue (₹ crore) |
| --- | --- | --- | --- |
| Ashok Leyland | +12.5% | −4.5% to +27.6% | 12,916 |
| Bajaj Auto | +12.5% | −4.5% to +27.5% | 16,176 |
| Eicher Motors | +2.0% | −15.0% to +17.0% | 6,117 |
| Hero MotoCorp | +0.0% | −17.0% to +15.1% | 12,331 |
| Mahindra & Mahindra | +4.0% | −13.1% to +19.0% | 40,481 |
| Maruti Suzuki | +10.4% | −6.6% to +25.4% | 55,092 |
| TVS Motor | +13.0% | −4.0% to +28.0% | 14,093 |

Scores will be added here as results come out (deadline 14 February 2027).

## How it works

1. **Target:** year-on-year growth in quarterly revenue, on one consistent line item per company (see `config/companies.csv` and `data/notes/data_notes.md`).
2. **Signals:** monthly registrations from the Vahan dashboard, matched to each maker, and monthly wholesale dispatches from company releases. Each value carries the date it became public.
3. **Forecast stages:** 10 days after month 1, after month 2, and after the quarter ends. Each stage uses only data published by then.
4. **Model:** ridge regression per sector and stage on volume growth, registration growth and last quarter's revenue growth, with a company effect for each company's usual price and mix drift. COVID quarters are excluded from training.
5. **Baselines:** no growth, last quarter's growth, and volume growth alone.

## Data and adjustments

- **Revenue:** Screener.in (recent 13 quarters) and Moneycontrol (back to 2017), checked against each other on overlapping quarters. Bajaj, Eicher and Ashok Leyland use net sales because "other operating income" is missing for some quarters; two Maruti quarters with the same gap are excluded.
- **Before July 2017** revenue included excise duty, so history starts after GST.
- **Results dates:** where the exact date was not collected, the legal filing deadline is used. This can only delay what the model knows, never leak future data.
- **Vahan:** [vahan.parivahan.gov.in](https://vahan.parivahan.gov.in/vahan4dashboard/), maker-wise monthly registrations, 2016–2026.
- **Bajaj wholesale:** monthly sales pages on [bajajauto.com](https://www.bajajauto.com/report/bajaj-report-2026.html).

## Limitations

- About 30 quarters per company is little data, so the model is kept simple.
- Government data can be revised after first release; the backtest uses today's values, so it is slightly optimistic. Live forecasts do not have this problem.
- Registrations measure retail sales, but revenue follows wholesale dispatches. Only Bajaj has wholesale data so far.

## Repository layout

```
config/companies.csv        companies, revenue line item, signal mapping
data/raw/                   Vahan exports and monthly sales sheets
data/revenue/               quarterly revenue (the answers)
data/notes/data_notes.md    every adjustment, per company
predictions/                dated live forecasts
results/                    backtest output
src/collect.py              raw data -> signals
src/model.py                features, baselines, model
src/backtest.py             walk-forward backtest
src/predict.py              live forecast for the current quarter
src/score_live.py           score live forecasts once results are out
app.py                      Streamlit dashboard
```

## Run it

```
pip install -r requirements.txt
python src/collect.py
python src/backtest.py --first-test FY23Q3
python src/predict.py --quarter FY27Q3
streamlit run app.py
```
