
import csv
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parents[2]

# 今回の学習結果
HISTORY_PATH = (
    PROJECT_DIR
    / "classification"
    / "results"
    / "run_20261128_210552"
    / "training_history.csv"
)

OUTPUT_PATH = HISTORY_PATH.parent / "learning_curve.png"


epochs = []
losses = []
accuracies = []

with open(HISTORY_PATH, "r", encoding="utf-8-sig") as f:

    reader = csv.DictReader(f)

    for row in reader:
        epochs.append(int(row["epoch"]))
        losses.append(float(row["loss"]))
        accuracies.append(float(row["training_accuracy"]))


fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Loss
axes[0].plot(epochs, losses, marker="o")
axes[0].set_title("Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].grid(True)

# Accuracy
axes[1].plot(epochs, accuracies, marker="o")
axes[1].set_title("Training Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].grid(True)

plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=150)
plt.show()

print(f"グラフ保存先: {OUTPUT_PATH}")
