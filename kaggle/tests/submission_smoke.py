"""Exercise six CSV formats, including malformed submissions, without a Kaggle account."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chapter"))
from check_submission import COMPETITIONS, check_submission


def run():
    examples = {
        "titanic": (1, 2),
        "house-prices": (180000.5, 0),
        "digit-recognizer": (9, 3.2),
        "disaster-tweets": (0, -1),
        "spaceship-titanic": ("True", "yes"),
        "store-sales": (0, -0.2),
    }
    with TemporaryDirectory() as tmp:
        test = Path(tmp) / "test.csv"
        sub = Path(tmp) / "submission.csv"
        for name, (good, bad) in examples.items():
            key, target, _ = COMPETITIONS[name]
            ids = ["0001_01", "0002_01"] if name == "spaceship-titanic" else [1, 2]
            raw = {"pixel0": [0, 255]} if name == "digit-recognizer" else {key: ids}
            pd.DataFrame(raw).to_csv(test, index=False)
            valid = pd.DataFrame({key: ids, target: [good, good]})
            valid.to_csv(sub, index=False)
            assert not check_submission(name, test, sub), name
            invalid = [
                valid.iloc[::-1], valid.iloc[:1], valid.iloc[:0],
                valid.rename(columns={target: "other"}),
                valid.assign(**{key: [ids[0], ids[0]]}),
                valid.assign(**{target: [good, bad]}),
                valid.assign(**{target: [good, None]}),
                valid.assign(**{target: [good, "inf"]}),
            ]
            for index, frame in enumerate(invalid):
                frame.to_csv(sub, index=False)
                assert check_submission(name, test, sub), (name, index)
            print(name, "valid accepted and", len(invalid), "invalid cases rejected")


if __name__ == "__main__":
    run()
