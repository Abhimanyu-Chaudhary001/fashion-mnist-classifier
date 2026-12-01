"""Training utilities."""


class EarlyStop:
    """Signals to stop when validation loss hasn't improved for `patience` epochs."""

    def __init__(self, patience: int = 10):
        self.patience = patience
        self.steps = 0
        self.min_loss = float("inf")

    def stop(self, val_loss: float) -> bool:
        if val_loss < self.min_loss:
            self.min_loss = val_loss
            self.steps = 0
        else:
            self.steps += 1
        return self.steps >= self.patience
