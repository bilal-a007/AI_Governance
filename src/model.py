"""The custom CNN (identical to the notebook) and the ResNet18 benchmark builder.
Architecture must NOT change: the report's numbers depend on it."""
import torch.nn as nn

EXPECTED_CNN_PARAMS = 9_629_089      # trainable parameters at 128x128 (from the DL report)


class DeepfakeCNN(nn.Module):
    """4 conv blocks -> 2 fully connected layers -> sigmoid. Output = p_real in [0, 1]."""

    def __init__(self, img_size):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 3 -> 32 channels
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 2: 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), nn.Dropout2d(p=0.1),
            # Block 3: 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), nn.Dropout2d(p=0.2),
            # Block 4: 128 -> 256
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        flat_size = 256 * (img_size // 16) * (img_size // 16)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, 512), nn.ReLU(inplace=True), nn.Dropout(p=0.5),
            nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Dropout(p=0.3),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_resnet18(pretrained=True):
    """ResNet18 benchmark with a 1-output sigmoid head (as in the notebook).
    pretrained=True downloads ImageNet weights (needs internet)."""
    from torchvision import models
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    net = models.resnet18(weights=weights)
    net.fc = nn.Sequential(nn.Linear(net.fc.in_features, 1), nn.Sigmoid())
    return net


def count_params(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(name, img_size, pretrained=True):
    """name is 'cnn' or 'resnet18'."""
    return DeepfakeCNN(img_size) if name == "cnn" else build_resnet18(pretrained)
