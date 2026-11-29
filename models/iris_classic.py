"""Train a k-nearest-neighbours classifier on Iris and convert it to ONNX.

Usage: uv run python iris_classic.py
"""

from pathlib import Path

import numpy as np
from skl2onnx import to_onnx
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
NEIGHBOURS = 5
OUTPUT_DIR = Path("outputs")


def main() -> None:
    # Same split as iris.py, so the two models see the same test flowers.
    features, species = load_iris(return_X_y=True)
    train_x, test_x, train_y, test_y = train_test_split(
        features, species, test_size=0.2, stratify=species, random_state=SEED
    )

    # The scaler is part of the pipeline, so it ends up inside the ONNX file.
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=NEIGHBOURS))
    model.fit(train_x, train_y)
    print(f"test accuracy: {accuracy_score(test_y, model.predict(test_x)):.2f} on {len(test_y)} flowers")

    OUTPUT_DIR.mkdir(exist_ok=True)
    # The example input sets the input type: float32, 4 measurements per flower.
    onnx_model = to_onnx(model, test_x[:1].astype(np.float32))
    path = OUTPUT_DIR / "iris_knn.onnx"
    path.write_bytes(onnx_model.SerializeToString())
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
