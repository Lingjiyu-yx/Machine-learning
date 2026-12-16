"""Measure how shuffling raw Titanic columns affects held-out accuracy."""
import argparse

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
from train import TARGET, make_model


def explain(data, repeats=10):
    model, columns = make_model(data)
    x, y = data[columns], data[TARGET]
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    drops = []
    for fold, (tr, va) in enumerate(folds.split(x, y), start=1):
        model.fit(x.iloc[tr], y.iloc[tr])
        result = permutation_importance(
            model, x.iloc[va], y.iloc[va], scoring="accuracy",
            n_repeats=repeats, random_state=42 + fold,
        )
        drops.append(result.importances_mean)
    # Each column now represents one fold, averaged over its repetitions.
    table = pd.DataFrame(drops, columns=columns).T
    table.columns = [f"fold_{i}" for i in range(1, 6)]
    report = table.copy()
    report["mean_drop"] = table.mean(axis=1)
    report["fold_std"] = table.std(axis=1, ddof=0)
    return report.rename_axis("feature").sort_values("mean_drop", ascending=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--output", default="importance.csv")
    args = parser.parse_args()
    report = explain(pd.read_csv(args.train))
    print(report.round(4).to_string())
    report.to_csv(args.output)
