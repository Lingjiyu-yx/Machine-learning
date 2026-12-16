"""比较房价预测模型，并生成等权融合提交文件。"""

import argparse
import train as baseline


import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--test", default="test.csv")
    parser.add_argument("--output", default="submission_ensemble.csv")
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)

    ridge, columns = baseline.make_model(train)
    trees = clone(ridge).set_params(
        model=ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=2,
        )
    )
    features = train[columns]
    target = np.log(train[baseline.TARGET])
    models = {"Ridge": ridge, "ExtraTrees": trees}
    oof = {name: np.empty(len(train)) for name in models}
    folds = KFold(n_splits=5, shuffle=True, random_state=42)

    # 每折克隆整个 Pipeline，让预处理仅在训练折拟合。
    for train_idx, valid_idx in folds.split(features):
        for name, template in models.items():
            model = clone(template)
            model.fit(features.iloc[train_idx], target.iloc[train_idx])
            oof[name][valid_idx] = model.predict(features.iloc[valid_idx])

    oof["Ensemble"] = (oof["Ridge"] + oof["ExtraTrees"]) / 2
    for name, predictions in oof.items():
        rmse = np.sqrt(mean_squared_error(target, predictions))
        print(f"{name} OOF log RMSE: {rmse:.6f}")

    test_predictions = []
    for template in models.values():
        model = clone(template)
        model.fit(features, target)
        test_predictions.append(model.predict(test[columns]))

    log_prediction = np.mean(test_predictions, axis=0)
    submission = pd.DataFrame(
        {baseline.ID: test[baseline.ID], baseline.TARGET: np.exp(log_prediction)}
    )
    submission.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
