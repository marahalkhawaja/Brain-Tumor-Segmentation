"""Loss functions for binary brain tumor segmentation."""

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """Dice loss computed from sigmoid probabilities."""

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probabilities = torch.sigmoid(logits)

        probabilities = probabilities.reshape(-1)
        targets = targets.reshape(-1)

        intersection = (probabilities * targets).sum()
        dice_score = (
            (2.0 * intersection + self.smooth)
            / (probabilities.sum() + targets.sum() + self.smooth)
        )

        return 1.0 - dice_score


class CombinedLoss(nn.Module):
    """BCEWithLogitsLoss + DiceLoss."""

    def __init__(self, bce_weight=1.0, dice_weight=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)

        return (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
        )


if __name__ == "__main__":
    # Quick shape and gradient check.
    predictions = torch.randn(2, 1, 128, 128, requires_grad=True)
    masks = torch.randint(0, 2, (2, 1, 128, 128)).float()

    criterion = CombinedLoss()
    loss = criterion(predictions, masks)
    loss.backward()

    print("Loss functions loaded successfully.")
    print(f"Combined loss: {loss.item():.4f}")
    print(f"Gradient computed: {predictions.grad is not None}")
