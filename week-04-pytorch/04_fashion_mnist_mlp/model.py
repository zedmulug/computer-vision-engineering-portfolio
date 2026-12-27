
"""Multilayer perceptron for Fashion-MNIST classification."""

import torch
import torch.nn as nn


class FashionMLP(nn.Module):
    """Fully connected classifier for 28x28 grayscale images."""

    def __init__(self, num_classes: int = 10):
        super().__init__()

        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")

        self.num_classes = num_classes

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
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

        return self.network(x)
