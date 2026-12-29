
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_utils import EyeImageDataset
from model import load_checkpoint


def main():
    checkpoint_path = ROOT / "models" / "best_mrl_cnn.pth"
    dataset_root = ROOT / "dataset_mrl_clean"
    results_dir = ROOT / "results"

    device = torch.device("cpu")
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    print("\nLoading trained MRL CNN model...")

    model, checkpoint = load_checkpoint(
        checkpoint_path,
        device=device
    )

    image_size = checkpoint.get("image_size", 128)

    dataset = EyeImageDataset(
        dataset_root,
        "test",
        image_size,
        train=False
    )

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    y_true = []
    y_score = []

    model.eval()

    print("Generating predictions for ROC curve...")

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)

            y_true.extend(labels.numpy().tolist())
            y_score.extend(
                probabilities[:, 1].cpu().numpy().tolist()
            )

    # Calculate ROC curve and AUC
    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_score,
        pos_label=1
    )

    auc_value = roc_auc_score(y_true, y_score)

    # Compare with previously saved AUC
    metrics_path = results_dir / "metrics_mrl_cnn.json"

    with open(metrics_path, "r") as file:
        previous_metrics = json.load(file)

    previous_auc = previous_metrics["roc_auc_open"]

    print(f"\nPreviously recorded ROC-AUC: {previous_auc * 100:.2f}%")
    print(f"Recalculated ROC-AUC       : {auc_value * 100:.2f}%")

    # Plot ROC curve
    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"MRL CNN (AUC = {auc_value:.4f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.5,
        label="Random Classifier"
    )

    plt.title("ROC Curve - MRL CNN")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.xlim(0, 1)
    plt.ylim(0, 1.02)

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")

    plt.tight_layout()

    output_path = results_dir / "roc_curve_mrl_cnn.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nROC CURVE GENERATED SUCCESSFULLY")
    print(f"ROC-AUC: {auc_value * 100:.2f}%")
    print(f"Saved at: {output_path}")


if __name__ == "__main__":
    main()
