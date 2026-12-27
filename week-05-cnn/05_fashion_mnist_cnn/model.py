
"""Convolutional neural network for Fashion-MNIST classification."""

import torch
import torch.nn as nn


class FashionCNN(nn.Module):
    """CNN classifier for 28x28 grayscale Fashion-MNIST images."""

    def __init__(self, num_classes: int = 10):
        super().__init__()

        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")

        self.num_classes = num_classes

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class scores (logits)."""

        if x.ndim != 4:
            raise ValueError(
                "Expected input shape [batch, 1, 28, 28]."
            )

        if x.shape[1:] != (1, 28, 28):
            raise ValueError(
                "Expected grayscale images of shape [1, 28, 28]."
            )

        return self.classifier(self.features(x))
