"""Train the U-Net brain tumor segmentation model."""

import csv
from pathlib import Path

import torch
from torch.optim import Adam

from src.dataset import create_dataloaders
from src.model import UNet
from src.losses import CombinedLoss


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one training or validation epoch."""
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    total_loss = 0.0

    with torch.set_grad_enabled(is_training):
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            if is_training:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, masks)

            if is_training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def train_model(
    epochs=10,
    learning_rate=0.001,
    batch_size=16,
    data_dir="data/processed",
    model_dir="models",
    results_dir="results",
):
    """Train U-Net and save the checkpoint with the lowest validation loss."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, _ = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
    )

    model = UNet().to(device)
    criterion = CombinedLoss()
    optimizer = Adam(model.parameters(), lr=learning_rate)

    model_dir = Path(model_dir)
    results_dir = Path(results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = model_dir / "best_model.pth"
    history_path = results_dir / "training_history.csv"

    best_val_loss = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss = run_epoch(
            model, val_loader, criterion, device
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                },
                checkpoint_path,
            )
            print(f"  Best model saved: {checkpoint_path}")

    with history_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["epoch", "train_loss", "val_loss"],
        )
        writer.writeheader()
        writer.writerows(history)

    print("\nTraining completed.")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Model checkpoint: {checkpoint_path}")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    train_model()
