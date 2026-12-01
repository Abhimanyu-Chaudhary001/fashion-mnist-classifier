"""Dataset download, train/val split and DataLoaders."""
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, random_split

from .config import BATCH_SIZE, DATA_DIR, SEED, VAL_SPLIT

# Note: the original notebook trained with ToTensor() only (pixels in [0, 1]).
# Keep this unchanged, otherwise the saved weights will not match the inputs.
transform = T.ToTensor()


def get_datasets():
    train = torchvision.datasets.FashionMNIST(
        root=DATA_DIR, train=True, download=True, transform=transform
    )
    test = torchvision.datasets.FashionMNIST(
        root=DATA_DIR, train=False, download=True, transform=transform
    )
    return train, test


def get_loaders():
    train_ds, test_ds = get_datasets()
    val_size = int(VAL_SPLIT * len(train_ds))
    train_set, val_set = random_split(
        train_ds,
        [len(train_ds) - val_size, val_size],
        generator=torch.Generator().manual_seed(SEED),
    )
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, val_loader, test_loader, test_ds
