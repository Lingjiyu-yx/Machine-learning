"""Offline integration checks for text classification and fixed-horizon forecasting."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run(name, train, test):
    with TemporaryDirectory() as tmp:
        train.to_csv(Path(tmp) / "train.csv", index=False)
        test.to_csv(Path(tmp) / "test.csv", index=False)
        subprocess.run([sys.executable, ROOT / name / "train.py"], cwd=tmp, check=True)
        result = pd.read_csv(Path(tmp) / "submission.csv")
        assert result.id.equals(test.id)
        return result


def check_text():
    texts = [
        f"{word} report area{i}" for i in range(24) for word in ("concert", "flood")
    ]
    train = pd.DataFrame({"text": texts * 2, "target": [0, 1] * 48})
    test = pd.DataFrame(
        {"id": [7, 4, 9], "text": ["flood report", "concert report", None]}
    )
    result = run("disaster-tweets", train, test)
    assert list(result) == ["id", "target"]
    assert result.target.isin([0, 1]).all()
    assert result.target.tolist()[:2] == [1, 0]


def check_sales():
    dates = pd.date_range("2025-01-01", periods=56)
    train = pd.DataFrame(
        {"date": dates, "family": "A", "store_nbr": 1, "sales": dates.dayofweek}
    )
    test = pd.DataFrame(
        {
            "date": ["2025-02-27", "2025-02-26", "2025-02-26", "2025-02-27"],
            "family": ["A", "A", "A", "B"],
            "store_nbr": [1, 1, 2, 3],
            "id": [8, 2, 7, 3],
        }
    )
    result = run("store-sales", train, test)
    assert list(result) == ["id", "sales"]
    fallback = np.expm1(np.log1p(np.arange(7)).mean())
    np.testing.assert_allclose(result.sales, [3, 2, fallback, fallback])


if __name__ == "__main__":
    check_text()
    check_sales()
    print("Text and forecast checks passed.")
