
import json
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GRAPHS = RESULTS / "graphs"
GRAPHS.mkdir(exist_ok=True)


def load_json(filename):
    with open(RESULTS / filename, "r", encoding="utf-8") as file:
        return json.load(file)


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(GRAPHS / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {GRAPHS / filename}")


# 1. Training and validation accuracy
history = load_json("history_cnn.json")

epochs = [item["epoch"] for item in history]
train_accuracy = [item["train_accuracy"] * 100 for item in history]
val_accuracy = [item["validation_accuracy"] * 100 for item in history]

plt.figure(figsize=(9, 5))
plt.plot(epochs, train_accuracy, marker="o", label="Training Accuracy")
plt.plot(epochs, val_accuracy, marker="s", label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Training and Validation Accuracy")
plt.xticks(epochs)
plt.grid(True, alpha=0.3)
plt.legend()
save_plot("training_validation_accuracy.png")


# 2. Training and validation loss
train_loss = [item["train_loss"] for item in history]
val_loss = [item["validation_loss"] for item in history]

plt.figure(figsize=(9, 5))
plt.plot(epochs, train_loss, marker="o", label="Training Loss")
plt.plot(epochs, val_loss, marker="s", label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.xticks(epochs)
plt.grid(True, alpha=0.3)
plt.legend()
save_plot("training_validation_loss.png")


# 3. Original test confusion matrix
original_matrix_path = RESULTS / "confusion_matrix_cnn.png"

if original_matrix_path.exists():
    print(f"Existing original confusion matrix: {original_matrix_path}")
else:
    print("Original confusion matrix image was not found.")


# 4. External test confusion matrix
external = load_json("external_test_results.json")
matrix = np.array(external["confusion_matrix"])

plt.figure(figsize=(6, 5))
plt.imshow(matrix, interpolation="nearest")
plt.title("External Test Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks([0, 1], ["Closed", "Open"])
plt.yticks([0, 1], ["Closed", "Open"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, str(matrix[i, j]),
                 ha="center", va="center", fontsize=14)

plt.colorbar(label="Number of Images")
save_plot("external_test_confusion_matrix.png")


# 5. Synthetic partial-eye prediction distribution
partial_path = RESULTS / "partial_test_results.csv"

with open(partial_path, "r", encoding="utf-8") as file:
    partial_results = list(csv.DictReader(file))

counts = {"closed": 0, "open": 0}

for item in partial_results:
    prediction = item["prediction"].strip().lower()
    if prediction in counts:
        counts[prediction] += 1

plt.figure(figsize=(7, 5))
labels = ["Predicted Closed", "Predicted Open"]
values = [counts["closed"], counts["open"]]

bars = plt.bar(labels, values)
plt.title("Synthetic Partial-Eye Prediction Distribution")
plt.ylabel("Number of Images")
plt.ylim(0, max(values) + 3)

for bar, value in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.2,
             str(value), ha="center")

save_plot("synthetic_partial_eye_distribution.png")


print("\n========== GRAPH GENERATION COMPLETE ==========")
print(f"Graphs folder: {GRAPHS}")
print(f"Synthetic partial images: {len(partial_results)}")
print(f"Predicted Closed: {counts['closed']}")
print(f"Predicted Open: {counts['open']}")
