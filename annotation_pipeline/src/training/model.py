"""Compact 2D CNN architecture for 4-class log-Mel audio classification."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class CompactLogMelCNN2D(nn.Module):
    """Lightweight 4-block 2D CNN with BatchNorm, ReLU, MaxPool, Dropout, and Global Avg Pool."""

    def __init__(
        self,
        num_classes: int = 4,
        channels: Sequence[int] = (16, 32, 64, 96),
        dropout_conv: Sequence[float] = (0.0, 0.1, 0.15, 0.0),
        dropout_head: float = 0.25,
    ) -> None:
        super().__init__()
        if len(channels) != 4 or len(dropout_conv) != 4:
            raise ValueError("Expected exactly 4 convolutional block channel/dropout entries")

        blocks = []
        in_ch = 1
        for idx, (out_ch, p_drop) in enumerate(zip(channels, dropout_conv)):
            layers = [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            if idx < 3:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            if p_drop > 0.0:
                layers.append(nn.Dropout2d(p=p_drop))
            blocks.append(nn.Sequential(*layers))
            in_ch = out_ch

        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_head),
            nn.Linear(in_ch, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
