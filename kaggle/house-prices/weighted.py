"""用交叉验证选择房价模型的对数预测融合权重。"""

import argparse

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold

import train as baseline


def make_models(frame):
    ridge, columns = baseline.make_model(frame)
    trees = clone(ridge).set_params(
        model=ExtraTreesRegressor(
            n_estimators=50,
            n_jobs=2,
            random_state=42,
        )
    )
    return [ridge, trees], columns


def select_weight(models, features, target):
    """返回 Ridge 的权重，树模型的权重为 1 减去该值。"""
    folds = KFold(n_splits=3, shuffle=True, random_state=42)
    predictions = np.empty((len(target), 2))
    for train_idx, valid_idx in folds.split(features):
        for index, template in enumerate(models):
            model = clone(template)
            model.fit(features.iloc[train_idx], target.iloc[train_idx])
            predictions[valid_idx, index] = model.predict(features.iloc[valid_idx])

    difference = predictions[:, 0] - predictions[:, 1]
    residual = target.to_numpy() - predictions[:, 1]
    denominator = np.dot(difference, difference)
    if denominator == 0:
        return 0.5
    return float(np.clip(np.dot(difference, residual) / denominator, 0, 1))


def fit_predict(models, train_features, target, predict_features):
    predictions = []
    for template in models:
        model = clone(template)
        model.fit(train_features, target)
        predictions.append(model.predict(predict_features))
    return np.column_stack(predictions)


def evaluate(models, features, target):
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    equal_predictions = np.empty(len(target))
    weighted_predictions = np.empty(len(target))
    for train_idx, valid_idx in folds.split(features):
        train_features = features.iloc[train_idx]
        train_target = target.iloc[train_idx]
        weight = select_weight(models, train_features, train_target)
        predictions = fit_predict(
            models, train_features, train_target, features.iloc[valid_idx]
        )
        equal_predictions[valid_idx] = predictions.mean(axis=1)
        weighted_predictions[valid_idx] = (
            weight * predictions[:, 0] + (1 - weight) * predictions[:, 1]
        )
        print(f"Ridge weight: {weight:.4f}")

    for name, predictions in [
        ("Equal", equal_predictions),
        ("Weighted", weighted_predictions),
    ]:
        rmse = np.sqrt(np.mean((target.to_numpy() - predictions) ** 2))
        print(f"{name} OOF log RMSE: {rmse:.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--test", default="test.csv")
    parser.add_argument("--output", default="submission_weighted.csv")
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    models, columns = make_models(train)
    features = train[columns]
    target = np.log(train[baseline.TARGET])
    evaluate(models, features, target)

    weight = select_weight(models, features, target)
    print(f"Full data Ridge weight: {weight:.4f}")
    predictions = fit_predict(models, features, target, test[columns])
    log_prediction = weight * predictions[:, 0] + (1 - weight) * predictions[:, 1]
    submission = pd.DataFrame(
        {baseline.ID: test[baseline.ID], baseline.TARGET: np.exp(log_prediction)}
    )
    submission.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
