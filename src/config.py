"""Central configuration: paths and hyperparameters."""
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "fashion_mnist_model.pth"

CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_EPOCHS = 1000
PATIENCE = 10
VAL_SPLIT = 0.2


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
