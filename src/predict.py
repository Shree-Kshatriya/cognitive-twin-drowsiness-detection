import argparse
import sys
from pathlib import Path
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_utils import build_transform
from model import load_checkpoint

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cnn", "mobilenet"], default="cnn")
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    checkpoint_path = ROOT / "models" / f"best_{args.model}.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model not found: {checkpoint_path}. Train first.")

    model, checkpoint = load_checkpoint(checkpoint_path, device="cpu")
    image_size = checkpoint.get("image_size", 160)
    image = Image.open(image_path).convert("RGB")
    tensor = build_transform(image_size, train=False)(image).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    index = int(probabilities.argmax())
    label = ["CLOSED EYES — visual drowsiness indicator",
             "OPEN EYES — visual alertness indicator"][index]
    print(f"Prediction: {label}")
    print(f"Confidence: {probabilities[index].item() * 100:.2f}%")
    print("Note: This image prediction is not a diagnosis or a direct measurement of cognitive state.")

if __name__ == "__main__":
    main()
