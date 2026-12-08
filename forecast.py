"""Daily sales forecaster: seasonal-naive baseline vs. gradient boosting.

Usage:
    python forecast.py                      # synthetic retail data
    python forecast.py --csv my_sales.csv   # your data: columns date,sales[,promo]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

OUT = Path(__file__).parent
LAGS = [1, 2, 3, 7, 14, 28, 364]


def synthetic_sales(start="2022-01-01", end="2025-12-31", seed=42):
    """Three years of daily store sales with trend, weekly/yearly seasonality,
    promotions, holiday spikes and noise."""
    rng = np.random.default_rng(seed)
    d = pd.date_range(start, end, freq="D")
    t = np.arange(len(d))
    trend = 200 + 0.08 * t
    weekly = np.array([0.9, 0.85, 0.9, 0.95, 1.1, 1.35, 1.2])[d.dayofweek]
    yearly = 1 + 0.15 * np.sin(2 * np.pi * (d.dayofyear - 80) / 365.25)
    promo = (rng.random(len(d)) < 0.08).astype(int)
    holiday = ((d.month == 12) & (d.day >= 15) & (d.day <= 24)).astype(float)
    sales = trend * weekly * yearly * (1 + 0.25 * promo) * (1 + 0.5 * holiday)
    sales = sales * rng.lognormal(0, 0.08, len(d))
    return pd.DataFrame({"date": d, "sales": sales.round(1), "promo": promo})


def features(df):
    """Calendar features plus lagged sales. Uses only past values of `sales`."""
    X = pd.DataFrame(index=df.index)
    d = df["date"]
    X["dow"] = d.dt.dayofweek
    X["month"] = d.dt.month
    X["doy"] = d.dt.dayofyear
    X["dom"] = d.dt.day
    X["t"] = (d - d.iloc[0]).dt.days
    X["promo"] = df["promo"]
    X["xmas_window"] = ((d.dt.month == 12) & d.dt.day.between(15, 24)).astype(int)
    for lag in LAGS:
        X[f"lag_{lag}"] = df["sales"].shift(lag)
    X["roll7"] = df["sales"].shift(1).rolling(7).mean()
    X["roll28"] = df["sales"].shift(1).rolling(28).mean()
    return X


def recursive_forecast(model, history, future):
    """Forecast day by day, feeding each prediction back in as a lag."""
    df = pd.concat([history, future.assign(sales=np.nan)], ignore_index=True)
    for i in range(len(history), len(df)):
        x = features(df.iloc[: i + 1]).iloc[[-1]]
        df.loc[i, "sales"] = model.predict(x)[0] * x["roll28"].iloc[0]
    return df["sales"].iloc[len(history):].to_numpy()


def metrics(y, p):
    return {
        "MAE": np.mean(np.abs(y - p)),
        "RMSE": np.sqrt(np.mean((y - p) ** 2)),
        "MAPE %": 100 * np.mean(np.abs(y - p) / y),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="CSV with columns date,sales and optional promo")
    ap.add_argument("--horizon", type=int, default=90, help="holdout days")
    args = ap.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv, parse_dates=["date"]).sort_values("date")
        df = df.set_index("date").asfreq("D").reset_index()
        df["sales"] = df["sales"].interpolate()
        df["promo"] = df.get("promo", pd.Series(0, index=df.index)).fillna(0)
    else:
        df = synthetic_sales()
        df.to_csv(OUT / "data_synthetic.csv", index=False)

    train, test = df.iloc[: -args.horizon], df.iloc[-args.horizon:].reset_index(drop=True)
    y = test["sales"].to_numpy()

    # Baseline: seasonal naive, i.e. repeat the last observed week.
    last_week = train["sales"].iloc[-7:].to_numpy()
    naive = np.resize(last_week, len(test))

    # Baseline 2: same day last year (364 days back keeps the weekday).
    full = df["sales"].to_numpy()
    yoy = full[len(train) - 364 : len(train) - 364 + len(test)]

    # ML model on lag + calendar features.
    X = features(train).dropna()
    model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=0)
    # Target is sales relative to the trailing 28-day mean, so the trees learn
    # shape (weekday, promo, season) rather than an absolute level they can't extrapolate.
    model.fit(X, train.loc[X.index, "sales"] / X["roll28"])
    ml = recursive_forecast(model, train, test.drop(columns="sales"))

    results = pd.DataFrame({
        "Seasonal naive (last week)": metrics(y, naive),
        "Same day last year": metrics(y, yoy),
        "Gradient boosting": metrics(y, ml),
    }).T.round(2)
    print(results.to_string())
    results.to_csv(OUT / "metrics.csv")
    pd.DataFrame({"date": test["date"], "actual": y, "seasonal_naive": naive,
                  "last_year": yoy, "gradient_boosting": ml.round(1)}
                 ).to_csv(OUT / "holdout_forecast.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    recent = train.iloc[-120:]
    ax.plot(recent["date"], recent["sales"], color="#9aa0a6", lw=1, label="History")
    ax.plot(test["date"], y, color="#202124", lw=1.4, label="Actual")
    ax.plot(test["date"], naive, color="#e8710a", lw=1, ls="--", label="Seasonal naive")
    ax.plot(test["date"], ml, color="#1a73e8", lw=1.6, label="Gradient boosting")
    ax.axvline(test["date"].iloc[0], color="#9aa0a6", lw=0.8, ls=":")
    mape = results["MAPE %"]
    ax.set_title(f"{args.horizon}-day holdout forecast  |  MAPE: boosting "
                 f"{mape['Gradient boosting']}% vs naive {mape['Seasonal naive (last week)']}%",
                 loc="left", fontsize=11)
    ax.set_ylabel("Daily sales")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "forecast.png", dpi=150)


if __name__ == "__main__":
    main()
