"""Forecast each store and product family from the last four weeks."""

import numpy as np
import pandas as pd

KEY = ["store_nbr", "family"]


def forecast(history, future):
    start = future.date.min()
    if history.empty or history.date.max() >= start:
        raise ValueError("History must be nonempty and strictly before the forecast.")
    recent = history.loc[history.date >= start - pd.Timedelta(days=28)].copy()
    if recent.empty:
        raise ValueError("No observations in the last four weeks.")
    recent["weekday"] = recent.date.dt.dayofweek
    recent["log_sales"] = np.log1p(recent.sales)
    rows = future[KEY].copy()
    rows["weekday"] = future.date.dt.dayofweek
    # Use progressively broader groups when a new series has no exact match.
    for keys, column in [
        (KEY + ["weekday"], "weekly"),
        (KEY, "series"),
        (["family"], "family_mean"),
    ]:
        means = recent.groupby(keys)["log_sales"].mean().rename(column)
        rows = rows.join(means, on=keys, validate="many_to_one")
    estimate = rows.weekly.fillna(rows.series).fillna(rows.family_mean)
    return np.expm1(estimate.fillna(recent.log_sales.mean())).clip(lower=0)


def main():
    train = pd.read_csv(
        "train.csv", parse_dates=["date"], usecols=["date", *KEY, "sales"]
    )
    test = pd.read_csv("test.csv", parse_dates=["date"])
    # Hold out a contiguous window as long as the competition test period.
    horizon = test.date.max() - test.date.min() + pd.Timedelta(days=1)
    cutoff = train.date.max() + pd.Timedelta(days=1) - horizon
    valid = train.loc[train.date >= cutoff]
    pred = forecast(train.loc[train.date < cutoff], valid)
    error = np.log1p(pred) - np.log1p(valid.sales)
    print(f"Holdout RMSLE ({horizon.days} days): {np.sqrt((error ** 2).mean()):.5f}")
    result = pd.DataFrame({"id": test.id, "sales": forecast(train, test)})
    result.to_csv("submission.csv", index=False)


if __name__ == "__main__":
    main()
