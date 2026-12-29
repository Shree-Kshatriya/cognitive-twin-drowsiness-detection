from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES = ["closed", "open"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def build_transform(image_size=160, train=False):
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=8),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

class EyeImageDataset(Dataset):
    def __init__(self, root, split, image_size=160, train=False):
        self.root = Path(root) / split
        self.transform = build_transform(image_size, train=train)
        self.samples = []
        for label, class_name in enumerate(CLASS_NAMES):
            folder = self.root / class_name
            if folder.exists():
                for path in folder.rglob("*"):
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                        self.samples.append((path, label))
        if not self.samples:
            raise RuntimeError(
                f"No images found in {self.root}. Run src/prepare_dataset.py first."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        try:
            image = Image.open(path).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Could not read image: {path}") from exc
        return self.transform(image), label

def get_class_counts(root, split):
    base = Path(root) / split
    return {
        name: sum(1 for p in (base / name).rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if (base / name).exists() else 0
        for name in CLASS_NAMES
    }
