"""Run beside train.csv and test.csv from NLP with Disaster Tweets."""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline


def main():
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    text = train["text"].fillna("")
    target = train["target"]
    # Keep duplicates together even if capitalization and spacing differ.
    groups = text.str.lower().str.split().str.join(" ")
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    pred = cross_val_predict(model, text, target, groups=groups, cv=folds)
    print(f"Out-of-fold F1: {f1_score(target, pred):.4f}")
    model.fit(text, target)
    labels = model.predict(test["text"].fillna(""))
    pd.DataFrame({"id": test.id, "target": labels}).to_csv(
        "submission.csv", index=False
    )


if __name__ == "__main__":
    main()
