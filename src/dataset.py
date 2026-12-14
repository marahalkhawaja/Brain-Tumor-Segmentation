"""
Dataset utilities for Brain Tumor Segmentation.

Expected files:
    data/processed/train.npz
    data/processed/val.npz
    data/processed/test.npz

Each NPZ file must contain:
    images: NumPy array with shape (N, 128, 128)
    masks:  NumPy array with shape (N, 128, 128)
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class BrainTumorDataset(Dataset):
    """Load preprocessed MRI images and binary masks from an NPZ file."""

    def __init__(self, npz_path):
        self.npz_path = Path(npz_path)

        if not self.npz_path.is_file():
            raise FileNotFoundError(
                f"Dataset file not found: {self.npz_path}\n"
                "Make sure the NPZ file is inside data/processed/."
            )

        with np.load(self.npz_path) as data:
            required_keys = {"images", "masks"}
            missing_keys = required_keys.difference(data.files)

            if missing_keys:
                raise KeyError(
                    f"{self.npz_path.name} is missing keys: {sorted(missing_keys)}"
                )

            images = data["images"]
            masks = data["masks"]

        if images.ndim != 3 or masks.ndim != 3:
            raise ValueError(
                "Expected images and masks to have shape (N, height, width). "
                f"Received images={images.shape}, masks={masks.shape}."
            )

        if images.shape != masks.shape:
            raise ValueError(
                "Images and masks must have identical shapes. "
                f"Received images={images.shape}, masks={masks.shape}."
            )

        # Add the channel dimension: (N, H, W) -> (N, 1, H, W).
        self.images = torch.from_numpy(
            np.asarray(images, dtype=np.float32)
        ).unsqueeze(1)

        self.masks = torch.from_numpy(
            np.asarray(masks, dtype=np.float32)
        ).unsqueeze(1)

    def __len__(self):
        """Return the number of image-mask pairs."""
        return len(self.images)

    def __getitem__(self, index):
        """Return one image and its corresponding mask."""
        return self.images[index], self.masks[index]


def create_dataloaders(
    data_dir="data/processed",
    batch_size=16,
    num_workers=0,
):
    """
    Create DataLoaders for the training, validation, and test datasets.

    Returns:
        train_loader, val_loader, test_loader
    """
    data_dir = Path(data_dir)

    train_dataset = BrainTumorDataset(data_dir / "train.npz")
    val_dataset = BrainTumorDataset(data_dir / "val.npz")
    test_dataset = BrainTumorDataset(data_dir / "test.npz")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Run this file from the project's root directory:
    # python -m src.dataset
    train_loader, val_loader, test_loader = create_dataloaders()

    print("Datasets loaded successfully.")
    print(f"Training samples:   {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples:       {len(test_loader.dataset)}")

    images, masks = next(iter(train_loader))
    print(f"Image batch shape: {images.shape}")
    print(f"Mask batch shape:  {masks.shape}")
    print(f"Image dtype: {images.dtype}")
    print(f"Mask dtype:  {masks.dtype}")
