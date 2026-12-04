"""Simple 3-stage VGG-style CNN backbone for CIFAR-10 (32x32)."""
from __future__ import annotations
from typing import Sequence
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two 3x3 Conv-BN-ReLU layers followed by 2x2 MaxPool."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SimpleCNN(nn.Module):
    """Simple CNN: 3 ConvBlocks (64 -> 128 -> 256) + GlobalAvgPool + Linear.

    Input:  (B, 3, 32, 32)
    Block1: (B, 64, 16, 16)
    Block2: (B, 128, 8, 8)
    Block3: (B, 256, 4, 4)
    GAP:    (B, 256, 1, 1) -> Flatten -> Linear(256, num_classes)
    """

    def __init__(self, channels: Sequence[int] = (64, 128, 256), num_classes: int = 10):
        super().__init__()
        assert len(channels) >= 1, "channels must be non-empty"
        layers = []
        in_c = 3
        for out_c in channels:
            layers.append(ConvBlock(in_c, int(out_c)))
            in_c = int(out_c)
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(in_c, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def build_model(cfg: dict) -> nn.Module:
    m = cfg.get("model", {})
    name = m.get("name", "simple_cnn")
    if name == "simple_cnn":
        channels = tuple(m.get("channels", [64, 128, 256]))
        return SimpleCNN(channels=channels, num_classes=m.get("num_classes", 10))
    if name == "wideresnet":
        from .wideresnet import WideResNet
        return WideResNet(
            depth=m.get("depth", 28),
            widen_factor=m.get("widen_factor", 2),
            dropout=m.get("dropout", 0.0),
            num_classes=m.get("num_classes", 10),
        )
    raise ValueError(f"Unknown model name: {name}")
