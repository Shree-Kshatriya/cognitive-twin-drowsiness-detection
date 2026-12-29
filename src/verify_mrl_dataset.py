
from pathlib import Path
from collections import defaultdict
import csv
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset_mrl_clean"

counts = defaultdict(int)
participants = defaultdict(set)
errors = []

manifest = DATASET / "manifest.csv"

with manifest.open("r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    split = row["split"]
    label = row["label"]
    participant = row["participant"]
    path = Path(row["destination"])

    counts[(split, label)] += 1
    participants[split].add(participant)

    try:
        with Image.open(path) as image:
            image.verify()
    except Exception as error:
        errors.append((str(path), str(error)))

print("\nIMAGE COUNTS")
for split in ("train", "validation", "test"):
    for label in ("Open", "Closed"):
        print(f"{split:10} {label:6}: {counts[(split, label)]}")

print("\nTOTAL IMAGES:", len(rows))
print("UNREADABLE IMAGES:", len(errors))

print("\nPARTICIPANT OVERLAP")
splits = list(participants)

for i in range(len(splits)):
    for j in range(i + 1, len(splits)):
        overlap = participants[splits[i]] & participants[splits[j]]
        print(f"{splits[i]} vs {splits[j]}: {sorted(overlap)}")

total_overlap = any(
    participants[a] & participants[b]
    for i, a in enumerate(splits)
    for b in splits[i + 1:]
)

expected = {
    ("train", "Open"): 2000,
    ("train", "Closed"): 2000,
    ("validation", "Open"): 500,
    ("validation", "Closed"): 500,
    ("test", "Open"): 500,
    ("test", "Closed"): 500,
}

correct_counts = all(counts[key] == value for key, value in expected.items())

print("\nFINAL RESULT:")
if len(rows) == 6000 and correct_counts and not errors and not total_overlap:
    print("PASS - Dataset is ready for training.")
else:
    print("CHECK REQUIRED - Do not start training yet.")
