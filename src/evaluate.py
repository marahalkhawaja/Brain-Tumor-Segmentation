"""Evaluate a trained U-Net on the test dataset."""

from pathlib import Path

import torch

from src.dataset import create_dataloaders
from src.model import UNet


def load_checkpoint(model, checkpoint_path, device):
    """Load either this project's checkpoint format or a plain state_dict."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    return checkpoint


def evaluate_model(
    checkpoint_path="models/best_model.pth",
    data_dir="data/processed",
    batch_size=16,
    threshold=0.5,
):
    """Calculate mean Dice and IoU on test slices containing tumor pixels."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}\n"
            "Place the trained model in models/ or update checkpoint_path."
        )

    _, _, test_loader = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
    )

    model = UNet().to(device)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()

    dice_scores = []
    iou_scores = []

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            masks = masks.to(device)

            probabilities = torch.sigmoid(model(images))
            predictions = (probabilities > threshold).float()

            # Evaluate each slice separately, matching the original
            # evaluation approach: skip slices with empty ground-truth masks.
            for prediction, target in zip(predictions, masks):
                if target.sum().item() == 0:
                    continue

                intersection = (prediction * target).sum().item()
                prediction_sum = prediction.sum().item()
                target_sum = target.sum().item()
                union = prediction_sum + target_sum - intersection

                dice = (2.0 * intersection) / (
                    prediction_sum + target_sum + 1e-8
                )
                iou = intersection / (union + 1e-8)

                dice_scores.append(dice)
                iou_scores.append(iou)

    if not dice_scores:
        raise RuntimeError(
            "No test slices with tumor pixels were found; "
            "cannot calculate the requested metrics."
        )

    mean_dice = sum(dice_scores) / len(dice_scores)
    mean_iou = sum(iou_scores) / len(iou_scores)

    print("Evaluation completed.")
    print(f"Test slices containing tumor: {len(dice_scores)}")
    print(f"Mean Dice Score: {mean_dice:.4f}")
    print(f"Mean IoU Score:  {mean_iou:.4f}")

    return {
        "dice": mean_dice,
        "iou": mean_iou,
        "evaluated_slices": len(dice_scores),
    }


if __name__ == "__main__":
    evaluate_model()
