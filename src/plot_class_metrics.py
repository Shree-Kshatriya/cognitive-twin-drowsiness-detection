
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Load actual evaluation metrics
with open(RESULTS / "metrics_mrl_cnn.json", "r") as file:
    metrics = json.load(file)

classes = ["Closed", "Open"]

precision = [
    metrics["precision_closed"] * 100,
    metrics["precision_open"] * 100
]

recall = [
    metrics["recall_closed"] * 100,
    metrics["recall_open"] * 100
]

f1 = [
    metrics["f1_closed"] * 100,
    metrics["f1_open"] * 100
]

x = np.arange(len(classes))
width = 0.24

plt.figure(figsize=(10, 6))

bars1 = plt.bar(
    x - width, precision, width,
    label="Precision"
)

bars2 = plt.bar(
    x, recall, width,
    label="Recall"
)

bars3 = plt.bar(
    x + width, f1, width,
    label="F1-score"
)

# Add percentage labels
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.7,
            f"{height:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9
        )

plt.title("MRL CNN - Precision, Recall and F1-score")
plt.xlabel("Eye State Class")
plt.ylabel("Performance (%)")

plt.xticks(x, classes)
plt.ylim(0, 105)

plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

output = RESULTS / "precision_recall_f1_mrl_cnn.png"

plt.savefig(output, dpi=300, bbox_inches="tight")
plt.close()

print("Class performance graph generated successfully!")
print(f"Saved at: {output}")
