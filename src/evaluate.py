
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_utils import EyeImageDataset, get_class_counts
from model import load_checkpoint


def main():
    batch_size = 16

    checkpoint_path = ROOT / "models" / "best_mrl_cnn.pth"
    dataset_root = ROOT / "dataset_mrl_clean"
    results_dir = ROOT / "results"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"MRL checkpoint not found: {checkpoint_path}"
        )

    print("\n" + "=" * 65)
    print("COGNITIVE TWIN - MRL FINAL TEST EVALUATION")
    print("=" * 65)

    device = torch.device("cpu")
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    model, checkpoint = load_checkpoint(
        checkpoint_path,
        device=device
    )

    image_size = checkpoint.get("image_size", 128)

    print(f"Checkpoint       : {checkpoint_path}")
    print(f"Best epoch       : {checkpoint.get('best_epoch', 'Unknown')}")
    print(f"Image size       : {image_size} x {image_size}")
    print(f"Device           : {device}")
    print("Test dataset     : MRL Eye Dataset")
    print("Class mapping    : Closed=0, Open=1")

    counts = get_class_counts(dataset_root, "test")

    print(f"\nTest class counts: {counts}")

    if counts["closed"] != 500 or counts["open"] != 500:
        raise RuntimeError(
            "Unexpected test dataset counts. Expected 500 Closed and 500 Open."
        )

    dataset = EyeImageDataset(
        dataset_root,
        "test",
        image_size,
        train=False
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    y_true = []
    y_pred = []
    y_score = []

    model.eval()

    print("\nEvaluating test images...")

    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(loader, start=1):
            images = images.to(device)

            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)

            predictions = logits.argmax(dim=1)

            y_true.extend(labels.numpy().tolist())
            y_pred.extend(predictions.cpu().numpy().tolist())
            y_score.extend(probabilities[:, 1].cpu().numpy().tolist())

            if batch_index % 10 == 0 or batch_index == len(loader):
                print(
                    f"\rProcessed batches: {batch_index}/{len(loader)}",
                    end="",
                    flush=True
                )

    print("\n")

    metrics = {
        "dataset": "MRL Eye Dataset",
        "model": "SmallCNN",
        "checkpoint": "best_mrl_cnn.pth",
        "best_epoch": checkpoint.get("best_epoch"),
        "test_images": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_open": precision_score(
            y_true, y_pred, pos_label=1, zero_division=0
        ),
        "recall_open": recall_score(
            y_true, y_pred, pos_label=1, zero_division=0
        ),
        "f1_open": f1_score(
            y_true, y_pred, pos_label=1, zero_division=0
        ),
        "precision_closed": precision_score(
            y_true, y_pred, pos_label=0, zero_division=0
        ),
        "recall_closed": recall_score(
            y_true, y_pred, pos_label=0, zero_division=0
        ),
        "f1_closed": f1_score(
            y_true, y_pred, pos_label=0, zero_division=0
        ),
        "roc_auc_open": roc_auc_score(y_true, y_score)
    }

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Closed", "Open"],
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    results_dir.mkdir(exist_ok=True)

    metrics_path = results_dir / "metrics_mrl_cnn.json"
    report_path = results_dir / "classification_report_mrl_cnn.txt"
    matrix_path = results_dir / "confusion_matrix_mrl_cnn.png"

    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(cm, interpolation="nearest")
    ax.set_title("MRL CNN - Test Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    ax.set_xticks([0, 1], ["Closed", "Open"])
    ax.set_yticks([0, 1], ["Closed", "Open"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center"
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(matrix_path, dpi=160)
    plt.close(fig)

    print("=" * 65)
    print("FINAL TEST METRICS")
    print("=" * 65)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:25}: {value * 100:.2f}%")
        else:
            print(f"{key:25}: {value}")

    print("\nCLASSIFICATION REPORT")
    print(report)

    print("CONFUSION MATRIX")
    print(cm)

    print("\nSAVED RESULTS")
    print(metrics_path)
    print(report_path)
    print(matrix_path)

    print("\nFINAL TEST EVALUATION COMPLETED.")
    print("=" * 65)


if __name__ == "__main__":
    main()
