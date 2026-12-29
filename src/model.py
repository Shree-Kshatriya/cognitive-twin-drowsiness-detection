import torch
from torch import nn

class SmallCNN(nn.Module):
    """Compact CNN baseline suitable for CPU experiments."""
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(192, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

def build_model(model_name="cnn", pretrained=False, num_classes=2):
    if model_name == "cnn":
        return SmallCNN(num_classes=num_classes)

    if model_name == "mobilenet":
        from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = mobilenet_v2(weights=weights)
        # Freeze feature extractor for the first, CPU-friendly transfer-learning run.
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
        return model

    raise ValueError("model_name must be 'cnn' or 'mobilenet'")

def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model_name = checkpoint["model_name"]
    model = build_model(model_name, pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint
