
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "mrl_dataset_original" / "mrlEyes_2018_01"

SEED = 42
TRIALS = 30000

# Target images per class in each split.
TARGETS = {
    "train": 2000,
    "validation": 500,
    "test": 500,
}

# Read participant and eye-state information from filenames.
counts = {}

for path in DATASET.rglob("*.png"):
    match = re.match(
        r"^(s\d+)_(\d+)_([01])_([01])_([01])_",
        path.stem,
        re.IGNORECASE,
    )
    if not match:
        continue

    participant = match.group(1).lower()
    eye_state = match.group(5)

    counts.setdefault(participant, {"closed": 0, "open": 0})

    if eye_state == "0":
        counts[participant]["closed"] += 1
    else:
        counts[participant]["open"] += 1

# Use only participants who have both eye states.
participants = [
    p for p, c in counts.items()
    if c["closed"] > 0 and c["open"] > 0
]

if len(participants) != 35:
    raise SystemExit(
        f"Expected 35 participants with both classes; found {len(participants)}."
    )

# Search for a good 25/5/5 participant allocation.
rng = random.Random(SEED)
best = None
best_score = float("inf")

for _ in range(TRIALS):
    shuffled = participants.copy()
    rng.shuffle(shuffled)

    groups = {
        "train": shuffled[:25],
        "validation": shuffled[25:30],
        "test": shuffled[30:35],
    }

    score = 0.0
    capacities = {}

    for split, members in groups.items():
        closed = sum(counts[p]["closed"] for p in members)
        opened = sum(counts[p]["open"] for p in members)
        target = TARGETS[split]

        capacities[split] = (closed, opened)

        # Penalize insufficient class capacity heavily.
        score += max(0, target - closed) * 1000
        score += max(0, target - opened) * 1000

        # Prefer capacity reasonably close to the target.
        score += abs(closed - target) / target
        score += abs(opened - target) / target

    if score < best_score:
        best_score = score
        best = (groups, capacities)

groups, capacities = best

print("\nPARTICIPANT-WISE SPLIT PLAN")
print("=" * 65)

for split in ("train", "validation", "test"):
    members = sorted(groups[split])
    closed, opened = capacities[split]
    target = TARGETS[split]

    print(f"\n{split.upper()}")
    print("Participants:", ", ".join(members))
    print(f"Available closed: {closed:,}")
    print(f"Available open:   {opened:,}")
    print(f"Required per class: {target:,}")
    print(
        "Capacity check:",
        "PASS" if closed >= target and opened >= target else "FAIL"
    )

print("\n" + "=" * 65)
print("No images have been copied, moved, renamed, or deleted.")
print("This is only a planning report.")
