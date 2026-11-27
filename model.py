from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )


class CNNEncoder(nn.Module):
    """Compact convolution/pooling feature extractor for 3D-print images."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.feature_dim = 256

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        return self.pool(features).flatten(1)


class SimCLRModel(nn.Module):
    """CNN encoder with a projection head for label-free contrastive learning."""

    def __init__(self, projection_dim: int = 128) -> None:
        super().__init__()
        self.encoder = CNNEncoder()
        self.projector = nn.Sequential(
            nn.Linear(self.encoder.feature_dim, self.encoder.feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.encoder.feature_dim, projection_dim),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.projector(self.encoder(images))


class BinaryClassifier(nn.Module):
    """Binary defect classifier using the shared CNN feature encoder."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = CNNEncoder()
        self.classifier = nn.Linear(self.encoder.feature_dim, 2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(images))
