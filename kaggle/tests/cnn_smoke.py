"""Offline CLI test with a 28 by 28 synthetic ten-class dataset."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

script = Path(__file__).resolve().parents[1] / "digit-recognizer" / "cnn.py"
with TemporaryDirectory() as directory:
    root = Path(directory)
    pixels = np.zeros((100, 28, 28), dtype=np.uint8)
    labels = np.arange(100) % 10
    for i, digit in enumerate(labels):
        pixels[i, 2 * digit:2 * digit + 3, :] = 255
    data = pd.DataFrame(pixels.reshape(100, -1), columns=[f"pixel{i}" for i in range(784)])
    data.assign(label=labels).to_csv(root / "train.csv", index=False)
    data.iloc[:12].to_csv(root / "test.csv", index=False)
    subprocess.run([sys.executable, script, "--epochs", "1"], cwd=root, check=True)
    result = pd.read_csv(root / "submission_cnn.csv")
    assert list(result) == ["ImageId", "Label"]
    assert result.ImageId.tolist() == list(range(1, 13))
    assert result.Label.isin(range(10)).all()
    print("CNN submission check passed")
