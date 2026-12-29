
import json
import os
import matplotlib.pyplot as plt

# Load actual training history
HISTORY_PATH = "results/history_mrl_cnn.json"
OUTPUT_DIR = "results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(HISTORY_PATH, "r") as file:
    history = json.load(file)

epochs = [item["epoch"] for item in history]

train_acc = [item["train_accuracy"] * 100 for item in history]
val_acc = [item["validation_accuracy"] * 100 for item in history]

train_loss = [item["train_loss"] for item in history]
val_loss = [item["validation_loss"] for item in history]

# Best checkpoint epoch
best_epoch = 11

# GRAPH 1: Accuracy
plt.figure(figsize=(10, 6))

plt.plot(epochs, train_acc, marker="o",
         linewidth=2, label="Training Accuracy")

plt.plot(epochs, val_acc, marker="s",
         linewidth=2, label="Validation Accuracy")

plt.axvline(best_epoch, linestyle="--",
            label="Best Checkpoint (Epoch 11)")

plt.title("MRL CNN - Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.xticks(epochs)
plt.ylim(0, 100)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "training_validation_accuracy.png"),
    dpi=300
)
plt.close()

# GRAPH 2: Loss
plt.figure(figsize=(10, 6))

plt.plot(epochs, train_loss, marker="o",
         linewidth=2, label="Training Loss")

plt.plot(epochs, val_loss, marker="s",
         linewidth=2, label="Validation Loss")

plt.axvline(best_epoch, linestyle="--",
            label="Best Checkpoint (Epoch 11)")

plt.title("MRL CNN - Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(epochs)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "training_validation_loss.png"),
    dpi=300
)
plt.close()

print("Training graphs generated successfully!")

print("\nSaved files:")
print("1. results/training_validation_accuracy.png")
print("2. results/training_validation_loss.png")
