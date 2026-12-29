
from pathlib import Path
from collections import defaultdict
import csv
import random
import re
import shutil

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "mrl_dataset_original" / "mrlEyes_2018_01"
OUTPUT = ROOT / "dataset_mrl_clean"

SEED = 42

# Exact participant allocation from the approved planning report.
SPLITS = {
    "train": [
        "s0001", "s0002", "s0003", "s0005", "s0006",
        "s0011", "s0012", "s0013", "s0014", "s0015",
        "s0016", "s0017", "s0018", "s0019", "s0021",
        "s0023", "s0024", "s0025", "s0028", "s0029",
        "s0030", "s0031", "s0032", "s0036", "s0037",
    ],
    "validation": [
        "s0010", "s0020", "s0026", "s0027", "s0035",
    ],
    "test": [
        "s0007", "s0009", "s0022", "s0033", "s0034",
    ],
}

TARGETS = {
    "train": 2000,
    "validation": 500,
    "test": 500,
}

PATTERN = re.compile(
    r"^(s\d+)_(\d+)_([01])_([01])_([01])_([012])_([01])_(\d+)\.png$",
    re.IGNORECASE,
)

def main():
    if not SOURCE.is_dir():
        raise SystemExit(f"Source folder not found: {SOURCE}")

    if OUTPUT.exists():
        raise SystemExit(
            f"Output already exists: {OUTPUT}\n"
            "Do not overwrite it. Inspect or rename it first."
        )

    # Confirm that each participant appears in exactly one split.
    all_participants = [
        p for members in SPLITS.values() for p in members
    ]
    if len(all_participants) != len(set(all_participants)):
        raise SystemExit("Participant overlap detected.")

    # Collect images by split and eye class.
    buckets = {
        split: {"Open": defaultdict(list), "Closed": defaultdict(list)}
        for split in SPLITS
    }

    for path in SOURCE.rglob("*.png"):
        match = PATTERN.match(path.name)
        if not match:
            continue

        participant = match.group(1).lower()
        eye_state = match.group(5)

        for split, members in SPLITS.items():
            if participant in members:
                label = "Closed" if eye_state == "0" else "Open"
                buckets[split][label][participant].append(path)
                break

    # Check capacity before creating output.
    print("\nCAPACITY VERIFICATION")
    for split in SPLITS:
        for label in ("Open", "Closed"):
            available = sum(
                len(items) for items in buckets[split][label].values()
            )
            required = TARGETS[split]
            print(f"{split:10} {label:6}: {available:6,} available; "
                  f"{required:,} required")
            if available < required:
                raise SystemExit("Insufficient images. Nothing copied.")

    rng = random.Random(SEED)
    manifest = []
    summary = defaultdict(int)

    # Create the selected balanced dataset.
    for split in ("train", "validation", "test"):
        for label in ("Open", "Closed"):
            participant_buckets = buckets[split][label]

            # Shuffle each participant's images.
            for images in participant_buckets.values():
                rng.shuffle(images)

            # Round-robin selection gives participants fair representation.
            selected = []
            participants = sorted(participant_buckets)
            rng.shuffle(participants)

            while len(selected) < TARGETS[split]:
                made_progress = False

                for participant in participants:
                    images = participant_buckets[participant]
                    if images and len(selected) < TARGETS[split]:
                        selected.append((participant, images.pop()))
                        made_progress = True

                if not made_progress:
                    raise SystemExit("Could not complete selection.")

            destination = OUTPUT / split / label
            destination.mkdir(parents=True, exist_ok=True)

            for participant, source_path in selected:
                target_path = destination / source_path.name
                shutil.copy2(source_path, target_path)

                manifest.append({
                    "split": split,
                    "label": label,
                    "participant": participant,
                    "filename": source_path.name,
                    "source": str(source_path),
                    "destination": str(target_path),
                })
                summary[(split, label)] += 1

    # Save the complete image-selection record.
    manifest_path = OUTPUT / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)

    print("\nDATASET CREATED SUCCESSFULLY")
    print("=" * 50)

    for split in ("train", "validation", "test"):
        opened = summary[(split, "Open")]
        closed = summary[(split, "Closed")]
        print(f"{split:10}: Open={opened:,}, "
              f"Closed={closed:,}, Total={opened + closed:,}")

    print(f"\nTotal images: {len(manifest):,}")
    print(f"Manifest: {manifest_path}")
    print(f"Dataset: {OUTPUT}")

if __name__ == "__main__":
    main()
