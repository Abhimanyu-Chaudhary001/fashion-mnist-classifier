"""Model definition and loading helpers."""
from pathlib import Path

import torch
import torch.nn as nn

from .config import MODEL_PATH


def build_model() -> nn.Sequential:
    """MLP: 784 -> 512 -> 256 -> 128 -> 10 with BatchNorm, ReLU and Dropout."""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 10),
    )


def load_model(path: Path = MODEL_PATH, device="cpu") -> nn.Sequential:
    model = build_model()
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()
