"""Confirm that raw feature permutation detects a known signal."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
target = np.arange(200) % 2
data = pd.DataFrame({
    "PassengerId": np.arange(200),
    "Survived": target,
    "Age": rng.normal(30, 6, 200),
    "Sex": np.where(target, "female", "male"),
    "Embarked": rng.choice(["A", "B", None], 200),
})
data.loc[::7, "Age"] = np.nan
script = Path(__file__).resolve().parents[1] / "titanic" / "explain.py"
with TemporaryDirectory() as tmp:
    data.to_csv(Path(tmp) / "train.csv", index=False)
    subprocess.run([sys.executable, script], cwd=tmp, check=True)
    table = pd.read_csv(Path(tmp) / "importance.csv", index_col="feature")
    assert set(table.index) == {"Age", "Sex", "Embarked"}
    assert table.index[0] == "Sex" and table.mean_drop.iloc[0] > 0.3
    folds = table.filter(regex=r"^fold_[1-5]$")
    assert folds.shape == (3, 5)
    np.testing.assert_allclose(folds.mean(axis=1), table.mean_drop)
    np.testing.assert_allclose(folds.std(axis=1, ddof=0), table.fold_std)
    print("Synthetic importance checks passed")
