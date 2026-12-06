"""Train a small PyTorch classifier on the Iris dataset.

Usage: uv run python iris.py
"""

from pathlib import Path

import torch
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

SEED = 0
EPOCHS = 200
OUTPUT_DIR = Path("outputs")


def main() -> None:
    torch.manual_seed(SEED)

    # 150 flowers, 4 measurements each, 3 species.
    features, species = load_iris(return_X_y=True)
    train_x, test_x, train_y, test_y = train_test_split(
        features, species, test_size=0.2, stratify=species, random_state=SEED
    )

    scaler = StandardScaler().fit(train_x)
    train_x = torch.tensor(scaler.transform(train_x), dtype=torch.float32)
    test_x = torch.tensor(scaler.transform(test_x), dtype=torch.float32)
    train_y = torch.tensor(train_y)

    model = nn.Sequential(nn.Linear(4, 16),nn.ReLU(),nn.Linear(16, 8),nn.Dropout(p=0.2), nn.Linear(8, 3))
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        loss = loss_function(model(train_x), train_y)
        loss.backward()
        optimizer.step()
        if epoch % 50 == 0:
            print(f"epoch {epoch:3d}  loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        predicted = model(test_x).argmax(dim=1)
    print(f"test accuracy: {accuracy_score(test_y, predicted):.2f} on {len(test_y)} flowers")
    print(model)

    OUTPUT_DIR.mkdir(exist_ok=True)
    # The example input fixes the shape in the file: one flower, 4 measurements.
    torch.onnx.export(
        model,
        (test_x[:1],),
        OUTPUT_DIR / "iris.onnx",
        input_names=["measurements"],
        output_names=["scores"],
        external_data=False,
    )
    print(f"Wrote {OUTPUT_DIR / 'iris.onnx'}")
    torch.save(model.state_dict(), OUTPUT_DIR / "iris.pt")

if __name__ == "__main__":
    main()
