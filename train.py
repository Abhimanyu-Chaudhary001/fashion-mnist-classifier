"""Train the model:  python train.py"""
import torch
import torch.nn as nn

from src import config
from src.data import get_loaders
from src.engine import accuracy, train_epoch, val_epoch
from src.model import build_model
from src.utils import EarlyStop


def main():
    torch.manual_seed(config.SEED)
    device = config.get_device()
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader, _ = get_loaders()
    print(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} "
          f"| Test: {len(test_loader.dataset)}")

    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    stopper = EarlyStop(patience=config.PATIENCE)

    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.MAX_EPOCHS + 1):
        tloss = train_epoch(model, train_loader, loss_fn, optimizer, device)
        vloss = val_epoch(model, val_loader, loss_fn, device)
        print(f"Epoch {epoch}: Training Loss = {tloss:.4f}, Validation Loss = {vloss:.4f}")

        # Keep the best checkpoint (the notebook saved the last epoch instead)
        if vloss < stopper.min_loss:
            torch.save(model.state_dict(), config.MODEL_PATH)

        if stopper.stop(vloss):
            print("Early stopping triggered!")
            break

    model.load_state_dict(torch.load(config.MODEL_PATH, map_location=device))
    print(f"Test accuracy: {accuracy(model, test_loader, device) * 100:.2f}%")
    print(f"Best model saved to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
