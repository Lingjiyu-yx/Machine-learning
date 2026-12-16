"""House Prices baseline. Usage: python train.py --train train.csv --test test.csv"""

import argparse
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score

TARGET = "SalePrice"
ID = "Id"


def make_model(frame):
    cols = [c for c in frame if c not in (TARGET, ID)]
    nums = frame[cols].select_dtypes(include="number").columns.tolist()
    cats = [c for c in cols if c not in nums]
    prep = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("fill", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                nums,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("fill", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cats,
            ),
        ]
    )
    return Pipeline([("prep", prep), ("model", Ridge(alpha=20))]), cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--test", default="test.csv")
    ap.add_argument("--output", default="submission.csv")
    a = ap.parse_args()
    tr = pd.read_csv(a.train)
    te = pd.read_csv(a.test)
    model, cols = make_model(tr)
    X = tr[cols]
    y = np.log(tr[TARGET])
    s = cross_val_score(
        model,
        X,
        y,
        cv=KFold(5, shuffle=True, random_state=42),
        scoring="neg_root_mean_squared_error",
    )
    print(f"5-fold log-RMSE: {-s.mean():.4f} ± {s.std():.4f}")
    model.fit(X, y)
    pred = np.exp(model.predict(te[cols]))
    pd.DataFrame({"Id": te[ID], "SalePrice": pred}).to_csv(a.output, index=False)


if __name__ == "__main__":
    main()
