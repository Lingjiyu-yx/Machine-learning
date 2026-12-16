"""Digit Recognizer: run from the directory containing train.csv and test.csv."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


def main():
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    pixels = [f"pixel{i}" for i in range(784)]
    X = train[pixels].to_numpy(dtype=np.uint8)
    y = train["label"]
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    forest = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=2)
    forest.fit(X_train, y_train)
    pred = forest.predict(X_valid)
    print("Accuracy:", accuracy_score(y_valid, pred))
    print("Rows = actual, columns = predicted")
    print(confusion_matrix(y_valid, pred, labels=range(10)))

    # Kaggle orders images by row, with the first ImageId equal to 1.
    forest.fit(X, y)
    labels = forest.predict(test[pixels].to_numpy(dtype=np.uint8))
    pd.DataFrame({"ImageId": np.arange(1, len(test) + 1), "Label": labels}).to_csv(
        "submission.csv", index=False
    )


if __name__ == "__main__":
    main()
