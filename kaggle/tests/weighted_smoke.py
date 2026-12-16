"""Validate log-space blending and the submission format without Kaggle files."""
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

script = Path(__file__).resolve().parents[1] / "house-prices" / "weighted.py"
rng = np.random.default_rng(42)
area = rng.uniform(40, 200, 70)
train = pd.DataFrame({
    "Id": np.arange(70),
    "Area": area,
    "Zone": rng.choice(["A", "B", None], 70),
    "SalePrice": 50000 + 800 * area + 10000 * (area > 100),
})
train.loc[::8, "Area"] = np.nan
test = pd.DataFrame({"Id": [202, 105, 301], "Area": [60, 170, np.nan], "Zone": ["A", "A", "new"]})
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    train.to_csv(root / "train.csv", index=False)
    test.to_csv(root / "test.csv", index=False)
    subprocess.run([sys.executable, script], cwd=root, check=True)
    result = pd.read_csv(root / "submission_weighted.csv")
    assert list(result) == ["Id", "SalePrice"]
    assert result.Id.equals(test.Id)
    assert np.isfinite(result.SalePrice).all() and (result.SalePrice > 0).all()
    assert result.SalePrice.iloc[0] < result.SalePrice.iloc[1]
    assert not (root / "submission.csv").exists()
    print("Weighted submission checks passed")
