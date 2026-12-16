"""Visualization utilities for brain tumor segmentation predictions."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import random

from src.dataset import create_dataloaders
from src.model import UNet
from src.evaluate import load_checkpoint, get_checkpoint_path

def visualize_test_sample(
    checkpoint_path=None,
    data_dir="data/processed",
    sample_index=None,
    threshold=0.5,
    save_path=None,
):
    """
    Display one test image in four panels:
    MRI, ground truth, predicted mask, and prediction overlay.

    If sample_index is None, a random test slice containing tumor is selected.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = get_checkpoint_path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    _, _, test_loader = create_dataloaders(
        data_dir=data_dir,
        batch_size=1,
    )

    model = UNet().to(device)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()

    test_dataset = test_loader.dataset

    if sample_index is None:
     tumor_indices = [
        index
        for index in range(len(test_dataset))
         if test_dataset[index][1].sum().item() > 0
        ]

     if not tumor_indices:
           raise RuntimeError("No test samples containing tumor were found.")

     sample_index = random.choice(tumor_indices)

    if sample_index is None:
        raise RuntimeError("No test samples containing tumor were found.")

    if not 0 <= sample_index < len(test_dataset):
        raise IndexError(
            f"sample_index must be between 0 and {len(test_dataset) - 1}."
        )

    image, ground_truth = test_dataset[sample_index]

    with torch.no_grad():
        logits = model(image.unsqueeze(0).to(device))
        probability = torch.sigmoid(logits)
        prediction = (probability > threshold).float().cpu().squeeze().numpy()

    image = image.squeeze().numpy()
    ground_truth = ground_truth.squeeze().numpy()

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original MRI (FLAIR)")

    axes[1].imshow(ground_truth, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground Truth")

    axes[2].imshow(prediction, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Predicted Mask")

    axes[3].imshow(image, cmap="gray")
    axes[3].imshow(prediction, cmap="Reds", alpha=0.4, vmin=0, vmax=1)
    axes[3].set_title("Prediction Overlay")

    for axis in axes:
        axis.axis("off")

    fig.suptitle(f"Test sample: {sample_index}")
    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Visualization saved to: {save_path}")

    plt.show()


if __name__ == "__main__":
    visualize_test_sample(
        checkpoint_path="models/unet_checkpoint.pth",
        save_path="results/prediction_visualization.png",
    )
