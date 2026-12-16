"""Run both command-line workflows without downloading competition data."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def check(folder, identifier, target, labels):
    frame = pd.DataFrame({
        identifier: range(30),
        "Age": [20, 35, np.nan] * 10,
        "Group": ["A", "B"] * 15,
        target: labels,
    })
    test = frame.drop(columns=target).iloc[[2, 0, 1]].copy()
    test[identifier] = [72, 70, 71]
    test.loc[2, "Group"] = "unseen"

    with TemporaryDirectory() as tmp:
        frame.to_csv(Path(tmp) / "train.csv", index=False)
        test.to_csv(Path(tmp) / "test.csv", index=False)
        subprocess.run([sys.executable, ROOT / folder / "train.py"], cwd=tmp, check=True)
        result = pd.read_csv(Path(tmp) / "submission.csv")

    assert list(result.columns) == [identifier, target]
    assert result[identifier].tolist() == test[identifier].tolist()
    assert np.isfinite(result[target]).all()
    if target == "Survived":
        assert result[target].isin([0, 1]).all()
    else:
        assert (result[target] > 0).all()


if __name__ == "__main__":
    check("titanic", "PassengerId", "Survived", [0, 1, 1, 0, 0, 1] * 5)
    check("house-prices", "Id", "SalePrice", np.arange(30) * 1000 + 90000)
    print("Both synthetic submission checks passed.")
