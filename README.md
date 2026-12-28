# Sales forecaster

[![Run](https://github.com/Rakibul475/sales-forecaster/actions/workflows/run.yml/badge.svg)](https://github.com/Rakibul475/sales-forecaster/actions/workflows/run.yml)

Forecasts daily store sales 90 days ahead and checks whether a machine-learning model beats simple baselines on a held-out period.

## Results (last 90 days held out, synthetic data)

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Seasonal naive (repeat last week) | 40.2 | 49.7 | 12.9% |
| Same day last year | 44.2 | 58.9 | 13.5% |
| **Gradient boosting** | **34.7** | **45.3** | **11.4%** |

Gradient boosting cuts error by about 14% versus the best baseline. Most of the gain is in the December holiday stretch, where the naive forecast misses the spike entirely (see `forecast.png`). The data has about 8% random noise built in, so no model can get MAPE much below roughly 6 to 7%.

![forecast](forecast.png)

## How it works

- **Data**: 4 years (2022 to 2025) of synthetic daily sales with an upward trend, weekly and yearly seasonality, random promotions (8% of days, +25%) and a pre-Christmas spike. Saved as `data_synthetic.csv`.
- **Features**: day of week, month, day of year, promo flag, a pre-Christmas flag, sales lags (1, 2, 3, 7, 14, 28, 364 days) and 7/28-day rolling means.
- **Model**: scikit-learn `HistGradientBoostingRegressor`. It predicts sales *relative to the trailing 28-day average*, because tree models can't extrapolate a rising trend on their own.
- **Forecasting**: recursive. Each predicted day is fed back as a lag for the next, so the 90-day test never sees actual values it wouldn't have in real life. Promo and holiday flags are treated as known in advance (planned).

## Run it

```bash
pip install -r requirements.txt
python forecast.py                       # synthetic data
python forecast.py --csv my_sales.csv    # your data: columns date,sales and optional promo
python forecast.py --horizon 30          # shorter holdout
```

Outputs: `metrics.csv`, `holdout_forecast.csv` (day-by-day predictions) and `forecast.png`.
