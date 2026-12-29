import argparse
import json
import random
import shutil
from pathlib import Path
from collections import Counter
from PIL import Image
from data_utils import IMAGE_EXTENSIONS

ALIASES = {
    "open": {"open", "opened", "alert", "awake"},
    "closed": {"closed", "close", "shut", "drowsy"},
}

def find_class_folder(source, target):
    candidates = []
    for path in source.iterdir():
        if path.is_dir() and path.name.lower() in ALIASES[target]:
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(
            f"Could not find the '{target}' folder in {source}. "
            f"Expected folders such as Open and Closed."
        )
    return candidates[0]

def valid_images(folder):
    paths = []
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            try:
                with Image.open(path) as image:
                    image.verify()
                paths.append(path)
            except Exception:
                print(f"Skipping unreadable image: {path}")
    return paths

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="raw_dataset")
    parser.add_argument("--output", default="dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--validation", type=float, default=0.15)
    args = parser.parse_args()

    if args.train <= 0 or args.validation <= 0 or args.train + args.validation >= 1:
        raise ValueError("Train and validation fractions must be positive and sum to less than 1.")

    source, output = Path(args.source), Path(args.output)
    if not source.exists():
        raise FileNotFoundError(f"Source folder not found: {source.resolve()}")

    random.seed(args.seed)
    summary = {"seed": args.seed, "splits": {}, "source": str(source.resolve())}

    if output.exists():
        shutil.rmtree(output)
    for split in ("train", "validation", "test"):
        for cls in ("open", "closed"):
            (output / split / cls).mkdir(parents=True, exist_ok=True)

    for cls in ("open", "closed"):
        folder = find_class_folder(source, cls)
        images = valid_images(folder)
        if len(images) < 3:
            raise RuntimeError(f"Need at least 3 valid images in {folder}; found {len(images)}.")
        random.shuffle(images)
        n = len(images)
        n_train = int(n * args.train)
        n_val = int(n * args.validation)
        partitions = {
            "train": images[:n_train],
            "validation": images[n_train:n_train+n_val],
            "test": images[n_train+n_val:],
        }
        for split, paths in partitions.items():
            for index, path in enumerate(paths):
                # Unique sequential names avoid collisions from nested source folders.
                destination = output / split / cls / f"{cls}_{index:07d}{path.suffix.lower()}"
                shutil.copy2(path, destination)
            summary["splits"].setdefault(split, {})[cls] = len(paths)

    summary["total_images"] = sum(
        summary["splits"][split][cls]
        for split in summary["splits"] for cls in ("open", "closed")
    )
    summary["note"] = (
        "Random stratified image split. This is not participant-independent unless "
        "the source dataset was already grouped by participant/session and folders "
        "were prepared accordingly."
    )
    (output / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\nDataset preparation completed.")

if __name__ == "__main__":
    main()
