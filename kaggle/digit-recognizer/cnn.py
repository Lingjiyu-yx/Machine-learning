"""Train a CPU CNN beside the Kaggle Digit Recognizer CSVs."""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PIXELS = [f"pixel{i}" for i in range(784)]


def images(frame):
    pixels = frame[PIXELS].to_numpy(dtype=np.float32)
    return torch.from_numpy(pixels).reshape(-1, 1, 28, 28) / 255


def fit(x, y, epochs):
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 10),
    )
    batches = DataLoader(TensorDataset(x, y), batch_size=128, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for xb, yb in batches:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def predict(model, x):
    return torch.cat([model(batch).argmax(1) for batch in x.split(256)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.set_num_threads(2)
    train = pd.read_csv("train.csv")
    x = images(train)
    y = torch.tensor(train.label.values, dtype=torch.long)
    tr, va = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y.numpy(), random_state=42
    )
    model = fit(x[tr], y[tr], args.epochs)
    print("Validation accuracy:", (predict(model, x[va]) == y[va]).float().mean().item())
    model = fit(x, y, args.epochs)
    labels = predict(model, images(pd.read_csv("test.csv"))).numpy()
    pd.DataFrame({"ImageId": np.arange(1, len(labels) + 1), "Label": labels}).to_csv(
        "submission_cnn.csv", index=False
    )


if __name__ == "__main__":
    main()
