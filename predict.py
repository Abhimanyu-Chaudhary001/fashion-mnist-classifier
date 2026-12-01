"""Predict with the saved model.

  python predict.py                 # first 5 test images
  python predict.py path/to/img.png # any image (converted to 28x28 grayscale)

For custom images, Fashion-MNIST style is light item on a dark background;
use --invert if yours is dark on light.
"""
import argparse

import torch
import torchvision.transforms as T
from PIL import Image, ImageOps

from src import config
from src.data import get_datasets
from src.model import load_model


def predict_tensor(model, img, device):
    with torch.no_grad():
        probs = torch.softmax(model(img.unsqueeze(0).to(device)), dim=1)[0]
    idx = probs.argmax().item()
    return idx, probs[idx].item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", help="optional path to an image")
    parser.add_argument("--invert", action="store_true")
    args = parser.parse_args()

    device = config.get_device()
    model = load_model(device=device)

    if args.image:
        img = Image.open(args.image).convert("L")
        if args.invert:
            img = ImageOps.invert(img)
        x = T.Compose([T.Resize((28, 28)), T.ToTensor()])(img)
        idx, conf = predict_tensor(model, x, device)
        print(f"Predicted: {config.CLASSES[idx]} ({idx}), confidence {conf:.1%}")
    else:
        _, test_ds = get_datasets()
        for i in range(5):
            x, label = test_ds[i]
            idx, conf = predict_tensor(model, x, device)
            print(f"Actual: {config.CLASSES[label]} ({label}) | "
                  f"Predicted: {config.CLASSES[idx]} ({idx}) [{conf:.1%}]")


if __name__ == "__main__":
    main()
