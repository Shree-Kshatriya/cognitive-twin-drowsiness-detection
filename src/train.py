
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_utils import EyeImageDataset, get_class_counts
from model import build_model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def format_time(seconds):
    minutes = int(seconds // 60)
    seconds = int(seconds % 60)
    return f"{minutes}m {seconds}s"


def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)

    total_loss = 0.0
    correct = 0
    total_samples = 0
    start_time = time.time()
    total_batches = len(loader)

    stage = "Training" if training else "Validation"

    for batch_index, (images, labels) in enumerate(loader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total_samples += batch_size

        if batch_index == 1 or batch_index % max(1, total_batches // 20) == 0:
            elapsed = time.time() - start_time
            percent = batch_index / total_batches * 100
            accuracy = correct / total_samples * 100
            print(
                f"\r{stage}: {percent:5.1f}% "
                f"| Batch {batch_index}/{total_batches} "
                f"| Loss {total_loss / total_samples:.4f} "
                f"| Accuracy {accuracy:.2f}% "
                f"| Elapsed {format_time(elapsed)}",
                end="",
                flush=True
            )

    print()

    return (
        total_loss / total_samples,
        correct / total_samples,
        time.time() - start_time
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive.")

    seed_everything(args.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cpu")

    data_root = ROOT / "dataset_mrl_clean"

    print("\n" + "=" * 65)
    print("COGNITIVE TWIN - MRL DATASET TRAINING")
    print("=" * 65)
    print("Device          : CPU")
    print("Model           : SmallCNN")
    print("Dataset         : MRL Eye Dataset")
    print(f"Epochs          : {args.epochs}")
    print(f"Batch size      : {args.batch_size}")
    print(f"Image size      : {args.image_size} x {args.image_size}")
    print(f"Learning rate   : {args.learning_rate}")
    print("Class mapping   : Closed=0, Open=1")
    print("=" * 65)

    for split in ("train", "validation"):
        counts = get_class_counts(data_root, split)
        print(f"{split.capitalize()} counts: {counts}")

        if counts["closed"] == 0 or counts["open"] == 0:
            raise RuntimeError(f"Missing class images in {split} split.")

    train_ds = EyeImageDataset(
        data_root, "train", args.image_size, train=True
    )
    val_ds = EyeImageDataset(
        data_root, "validation", args.image_size, train=False
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    model = build_model("cnn").to(device)

    counts = get_class_counts(data_root, "train")
    class_counts = torch.tensor(
        [counts["closed"], counts["open"]],
        dtype=torch.float32
    )
    weights = class_counts.sum() / (2.0 * class_counts)
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate
    )

    models_dir = ROOT / "models"
    results_dir = ROOT / "results"
    models_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    checkpoint_path = models_dir / "best_mrl_cnn.pth"
    history_path = results_dir / "history_mrl_cnn.json"

    best_val_loss = float("inf")
    best_epoch = 0
    history = []
    total_start = time.time()

    print("\nStarting training...\n")

    for epoch in range(1, args.epochs + 1):
        print("\n" + "=" * 65)
        print(f"EPOCH {epoch}/{args.epochs}")
        print("=" * 65)

        train_loss, train_acc, train_time = run_epoch(
            model, train_loader, criterion, optimizer, device, True
        )

        val_loss, val_acc, val_time = run_epoch(
            model, val_loader, criterion, optimizer, device, False
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "validation_loss": val_loss,
            "validation_accuracy": val_acc,
            "training_time_seconds": train_time,
            "validation_time_seconds": val_time
        }
        history.append(row)

        print("\nEPOCH SUMMARY")
        print(f"Training loss       : {train_loss:.4f}")
        print(f"Training accuracy   : {train_acc * 100:.2f}%")
        print(f"Validation loss     : {val_loss:.4f}")
        print(f"Validation accuracy : {val_acc * 100:.2f}%")
        print(f"Training time       : {format_time(train_time)}")
        print(f"Validation time     : {format_time(val_time)}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch

            checkpoint = {
                "model_name": "cnn",
                "model_state": model.state_dict(),
                "class_names": ["closed", "open"],
                "image_size": args.image_size,
                "seed": args.seed,
                "pretrained": False,
                "validation_loss": val_loss,
                "dataset": "MRL Eye Dataset",
                "best_epoch": epoch
            }

            torch.save(checkpoint, checkpoint_path)
            print("Best MRL checkpoint saved.")

        history_path.write_text(
            json.dumps(history, indent=2),
            encoding="utf-8"
        )

    total_time = time.time() - total_start

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)
    print(f"Best epoch          : {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Total time          : {format_time(total_time)}")
    print(f"Checkpoint          : {checkpoint_path}")
    print(f"Training history    : {history_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
