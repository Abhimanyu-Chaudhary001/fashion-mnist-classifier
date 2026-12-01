"""Evaluate the saved model on the test set:  python evaluate.py"""
from src import config
from src.data import get_loaders
from src.engine import accuracy
from src.model import load_model


def main():
    device = config.get_device()
    model = load_model(device=device)
    _, _, test_loader, _ = get_loaders()
    acc = accuracy(model, test_loader, device)
    print(f"Test accuracy: {acc:.4f} ({acc * 100:.2f}%)")


if __name__ == "__main__":
    main()
