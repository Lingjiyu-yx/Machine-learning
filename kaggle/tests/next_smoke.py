"""Exercise both CLIs with competition-shaped synthetic data."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run(folder, train, test):
    with TemporaryDirectory() as tmp:
        train.to_csv(Path(tmp) / "train.csv", index=False)
        test.to_csv(Path(tmp) / "test.csv", index=False)
        subprocess.run([sys.executable, ROOT / folder / "train.py"], cwd=tmp, check=True)
        return pd.read_csv(Path(tmp) / "submission.csv")


def check_digits():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.integers(0, 256, (100, 784)),
                     columns=[f"pixel{i}" for i in range(784)])
    result = run("digit-recognizer", X.assign(label=np.arange(100) % 10), X.iloc[:3])
    assert list(result) == ["ImageId", "Label"]
    assert result.ImageId.tolist() == [1, 2, 3]
    assert result.Label.isin(range(10)).all()


def check_ship():
    frame = pd.DataFrame({
        "PassengerId": [f"{i//2:04}_{i%2+1:02}" for i in range(40)],
        "Age": [20, 40, None, 25] * 10,
        "Cabin": ["A/1/P", None, "B/2/S", "B/3/P"] * 10,
        "CryoSleep": [True, False, None, False] * 10,
        "VIP": False, "Destination": "Earth", "HomePlanet": "Mars",
    })
    for col in ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]:
        frame[col] = [0, 10, 20, None] * 10
    test = frame.iloc[:3].assign(HomePlanet="unseen", PassengerId=["9000_01","9001_02","9001_01"])
    result = run("spaceship-titanic", frame.assign(Transported=[True,False]*20), test)
    assert list(result) == ["PassengerId", "Transported"]
    assert result.PassengerId.tolist() == test.PassengerId.tolist()
    assert result.Transported.dtype == bool


if __name__ == "__main__":
    check_digits()
    check_ship()
    print("Both submission formats passed.")
