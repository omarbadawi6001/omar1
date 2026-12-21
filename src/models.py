"""Model definitions for CIFAR-10 regularization experiments."""
from torch import nn
from torchvision.models import resnet18


class CIFARResNet18(nn.Module):
    """ResNet-18 adapted to 32x32 images (3x3 stem, stride 1, no max-pool)."""
    def __init__(self, dropout: float = 0.0, num_classes: int = 10):
        super().__init__()
        net = resnet18(weights=None)
        net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        in_features = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.classifier(self.dropout(self.backbone(x)))


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, pool: bool = True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class SimpleCNN(nn.Module):
    """Small comparison architecture for the unregularized baseline."""
    def __init__(self, dropout: float = 0.0, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name: str, dropout: float = 0.0):
    if name == "resnet18":
        return CIFARResNet18(dropout=dropout)
    if name == "simplecnn":
        return SimpleCNN(dropout=dropout)
    raise ValueError(f"Unknown model: {name}")
