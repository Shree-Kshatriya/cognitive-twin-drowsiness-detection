
import csv
import random
import math
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "dataset_review"

OUTPUT.mkdir(parents=True, exist_ok=True)

random.seed(42)

def read_csv(filename):
    with open(RESULTS / filename, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def make_contact_sheet(rows, title, output_path, per_sheet=40):
    if not rows:
        print(f"No images found for {title}")
        return

    thumb_w, thumb_h = 160, 130
    label_h = 48
    columns = 5
    cell_h = thumb_h + label_h

    total_sheets = math.ceil(len(rows) / per_sheet)

    for sheet_index in range(total_sheets):
        batch = rows[sheet_index * per_sheet:(sheet_index + 1) * per_sheet]
        row_count = math.ceil(len(batch) / columns)

        sheet = Image.new(
            "RGB",
            (columns * thumb_w, row_count * cell_h + 45),
            "white"
        )

        draw = ImageDraw.Draw(sheet)
        draw.text((10, 10), f"{title} - Sheet {sheet_index + 1}", fill="black")

        for i, item in enumerate(batch):
            image_path = ROOT / item["path"]

            try:
                image = Image.open(image_path).convert("RGB")
                image.thumbnail((thumb_w - 8, thumb_h - 8))

                x = (i % columns) * thumb_w
                y = 45 + (i // columns) * cell_h

                sheet.paste(image, (x + 4, y + 4))

                label = (
                    f'{item["filename"]}\n'
                    f'Folder: {item["original_folder"]}\n'
                    f'Pred: {item["predicted_label"]} '
                    f'({item["confidence"]}%)'
                )

                draw.text((x + 4, y + thumb_h), label, fill="black")

            except Exception as e:
                print(f"Could not display {image_path}: {e}")

        filename = output_path.with_name(
            f"{output_path.stem}_{sheet_index + 1}.png"
        )

        sheet.save(filename)
        print(f"Saved: {filename}")


suspicious = read_csv("dataset_audit_suspicious.csv")
all_images = read_csv("dataset_audit_all.csv")

agreements = [r for r in all_images if r["status"] == "AGREEMENT"]

# Randomly sample 100 images from each original folder.
open_images = [r for r in agreements if r["original_folder"] == "Open"]
closed_images = [r for r in agreements if r["original_folder"] == "Closed"]

sample = (
    random.sample(open_images, min(100, len(open_images))) +
    random.sample(closed_images, min(100, len(closed_images)))
)

make_contact_sheet(
    suspicious,
    "Suspicious Images",
    OUTPUT / "suspicious.png"
)

make_contact_sheet(
    sample,
    "Random Agreement Sample",
    OUTPUT / "agreement_sample.png"
)

print("\nReview sheets generated successfully.")
