"""Titanic 基线：交叉验证、训练模型并生成 Kaggle 提交文件。"""

import argparse

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DROP_COLUMNS = ["Name", "Ticket", "Cabin", "PassengerId"]
TARGET = "Survived"


def make_model(frame):
    feature_columns = [
        column
        for column in frame.columns
        if column not in DROP_COLUMNS and column != TARGET
    ]
    numeric_columns = (
        frame[feature_columns].select_dtypes(include="number").columns.tolist()
    )
    categorical_columns = [
        column for column in feature_columns if column not in numeric_columns
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("fill", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ]
    )
    model = Pipeline(
        steps=[
            ("prep", preprocessing),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    return model, feature_columns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--test", default="test.csv")
    parser.add_argument("--output", default="submission.csv")
    args = parser.parse_args()

    train_data = pd.read_csv(args.train)
    test_data = pd.read_csv(args.test)
    model, feature_columns = make_model(train_data)
    features = train_data[feature_columns]
    target = train_data[TARGET]

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, features, target, cv=folds, scoring="accuracy")
    print(f"5 折准确率：{scores.mean():.4f} ± {scores.std():.4f}")

    model.fit(features, target)
    predictions = model.predict(test_data[feature_columns]).astype(int)
    submission = pd.DataFrame(
        {"PassengerId": test_data["PassengerId"], "Survived": predictions}
    )
    submission.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
