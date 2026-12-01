# Fashion-MNIST Classifier (PyTorch)

A fully connected neural network (MLP) that classifies 28×28 grayscale clothing images from [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) into 10 classes. It reaches **89.38% test accuracy**.

## Project structure

```
fashion-mnist-classifier/
├── README.md
├── requirements.txt
├── train.py                 # train + early stopping, saves best checkpoint
├── evaluate.py              # test-set accuracy of the saved model
├── predict.py               # predict on test samples or your own image
├── src/
│   ├── config.py            # paths, class names, hyperparameters, device
│   ├── data.py              # dataset download, 80/20 split, DataLoaders
│   ├── model.py             # model definition + load_model()
│   ├── engine.py            # train / validation / accuracy loops
│   └── utils.py             # EarlyStop
├── models/
│   └── fashion_mnist_model.pth   # trained weights (state_dict)
├── notebooks/
│   └── experiments.ipynb    # original exploration notebook
└── data/                    # dataset is downloaded here automatically
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run all commands from the project root.

```bash
python train.py       # train from scratch (downloads data on first run)
python evaluate.py    # evaluate models/fashion_mnist_model.pth on the test set
python predict.py     # predict the first 5 test images
python predict.py my_shirt.png            # predict your own image
python predict.py my_shirt.png --invert   # if the image is dark on a light background
```

Using the model from your own code:

```python
from src.model import load_model
model = load_model()          # eval mode, weights loaded
```

## Model

| Layer | Output | Notes |
|---|---|---|
| Flatten | 784 | |
| Linear + BatchNorm + ReLU + Dropout(0.3) | 512 | |
| Linear + BatchNorm + ReLU + Dropout(0.3) | 256 | |
| Linear + BatchNorm + ReLU + Dropout(0.2) | 128 | |
| Linear | 10 | class logits |

## Training setup

- Data: 60,000 training images split 80/20 into 48,000 train / 12,000 validation; 10,000 test images
- Optimizer: Adam, lr = 1e-3 · Loss: CrossEntropy · Batch size: 64
- Early stopping on validation loss (patience 10, up to 1000 epochs)
- Seed: 42

## Results

| Metric | Value |
|---|---|
| Test accuracy | 89.38% |
| Best validation loss | ~0.29 (epoch 12) |

Training loss keeps falling after about epoch 12 while validation loss plateaus, a sign of mild overfitting. A CNN, data augmentation or a learning-rate schedule would likely improve accuracy.

## Classes

`T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot`

## Notes

- Inputs are scaled to [0, 1] with `ToTensor()` only. The notebook defined a `Normalize([0.5],[0.5])` transform but never used it, so it is left out here to match the saved weights.
- `train.py` saves the best-validation checkpoint, whereas the notebook saved the final epoch. Retraining may therefore give slightly different numbers than the included weights.
- The notebook has been kept in `notebooks/` as-is for reference. Its hard-coded macOS paths are replaced by `src/config.py` in the scripts.
