#!/usr/bin/env python3

import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import torchvision.transforms as transforms

from models.chiptruth_model import build_model


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLEAN_DIR = Path("data/train/clean")
DEGRADED_DIR = Path("data/train/degraded")

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL = CHECKPOINT_DIR / "best_model.pth"

BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 1e-4

IMAGE_SIZE = 256
VAL_RATIO = 0.10


# ============================================================
# DATASET
# ============================================================

class ChipTruthDataset(Dataset):

    def __init__(self, degraded_dir, clean_dir):
        self.degraded_dir = Path(degraded_dir)
        self.clean_dir = Path(clean_dir)

        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

        degraded_files = sorted(
            [
                p for p in self.degraded_dir.iterdir()
                if p.suffix.lower() in extensions
            ]
        )

        clean_files = sorted(
            [
                p for p in self.clean_dir.iterdir()
                if p.suffix.lower() in extensions
            ]
        )

        if len(degraded_files) == 0:
            raise RuntimeError(
                f"No degraded images found in {self.degraded_dir}"
            )

        if len(clean_files) == 0:
            raise RuntimeError(
                f"No clean images found in {self.clean_dir}"
            )

        if len(degraded_files) != len(clean_files):
            raise RuntimeError(
                f"Image count mismatch!\n"
                f"Degraded: {len(degraded_files)}\n"
                f"Clean   : {len(clean_files)}"
            )

        self.degraded_files = degraded_files
        self.clean_files = clean_files

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor()
        ])

        print(f"Dataset loaded:")
        print(f"  Clean images    : {len(self.clean_files)}")
        print(f"  Degraded images : {len(self.degraded_files)}")

    def __len__(self):
        return len(self.degraded_files)

    def __getitem__(self, index):

        degraded_path = self.degraded_files[index]
        clean_path = self.clean_files[index]

        degraded = Image.open(degraded_path).convert("L")
        clean = Image.open(clean_path).convert("L")

        degraded = self.transform(degraded)
        clean = self.transform(clean)

        return degraded, clean


# ============================================================
# LOSS FUNCTION
# ============================================================

def reconstruction_loss(prediction, target):

    # L1 loss is stable for image restoration
    l1 = torch.mean(torch.abs(prediction - target))

    # MSE component
    mse = torch.mean((prediction - target) ** 2)

    # Combined loss
    loss = 0.8 * l1 + 0.2 * mse

    return loss


# ============================================================
# MODEL OUTPUT HANDLER
# ============================================================

def get_tensor_output(model_output):

    """
    ChipTruth model may return:

        Tensor

    or

        (restored_image, confidence_map, ...)

    This function safely extracts the restored image tensor.
    """

    if isinstance(model_output, torch.Tensor):
        return model_output

    if isinstance(model_output, tuple):
        for item in model_output:
            if isinstance(item, torch.Tensor):
                return item

    if isinstance(model_output, list):
        for item in model_output:
            if isinstance(item, torch.Tensor):
                return item

    raise TypeError(
        "Model output does not contain a valid Tensor."
    )


# ============================================================
# TRAINING
# ============================================================

def train():

    print()
    print("=" * 60)
    print("             CHIPTRUTH ACTUAL TRAINING")
    print("=" * 60)

    print(f"Device        : {DEVICE}")
    print(f"Batch size    : {BATCH_SIZE}")
    print(f"Epochs        : {EPOCHS}")
    print(f"Learning rate : {LEARNING_RATE}")
    print()

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = ChipTruthDataset(
        DEGRADED_DIR,
        CLEAN_DIR
    )

    total_size = len(dataset)

    val_size = max(1, int(total_size * VAL_RATIO))
    train_size = total_size - val_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    print(f"Total images : {total_size}")
    print(f"Train images : {train_size}")
    print(f"Val images   : {val_size}")
    print()

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = build_model()

    model = model.to(DEVICE)

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Model parameters : {parameter_count:,}")
    print()

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-5
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    # --------------------------------------------------------
    # Training variables
    # --------------------------------------------------------

    best_val_loss = float("inf")

    # ========================================================
    # EPOCH LOOP
    # ========================================================

    for epoch in range(EPOCHS):

        model.train()

        running_train_loss = 0.0

        for degraded, clean in train_loader:

            degraded = degraded.to(DEVICE)
            clean = clean.to(DEVICE)

            optimizer.zero_grad()

            # ------------------------------------------------
            # MODEL FORWARD
            # ------------------------------------------------

            model_output = model(degraded)

            # Safely extract restored image
            prediction = get_tensor_output(model_output)

            # ------------------------------------------------
            # IMPORTANT:
            # Keep image values between 0 and 1
            # ------------------------------------------------

            prediction = torch.clamp(
                prediction,
                0.0,
                1.0
            )

            # ------------------------------------------------
            # LOSS
            # ------------------------------------------------

            loss = reconstruction_loss(
                prediction,
                clean
            )

            # ------------------------------------------------
            # BACKPROPAGATION
            # ------------------------------------------------

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            running_train_loss += loss.item()

        # ----------------------------------------------------
        # Average train loss
        # ----------------------------------------------------

        train_loss = (
            running_train_loss /
            max(1, len(train_loader))
        )

        # ====================================================
        # VALIDATION
        # ====================================================

        model.eval()

        running_val_loss = 0.0

        with torch.no_grad():

            for degraded, clean in val_loader:

                degraded = degraded.to(DEVICE)
                clean = clean.to(DEVICE)

                model_output = model(degraded)

                prediction = get_tensor_output(
                    model_output
                )

                prediction = torch.clamp(
                    prediction,
                    0.0,
                    1.0
                )

                loss = reconstruction_loss(
                    prediction,
                    clean
                )

                running_val_loss += loss.item()

        val_loss = (
            running_val_loss /
            max(1, len(val_loader))
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        # ====================================================
        # PRINT
        # ====================================================

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.6f} "
            f"Val Loss: {val_loss:.6f} "
            f"LR: {current_lr:.2e}"
        )

        # ====================================================
        # SAVE BEST MODEL
        # ====================================================

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "train_loss": train_loss
                },
                BEST_MODEL
            )

            print(
                f"  ✓ Best checkpoint saved: {BEST_MODEL}"
            )

    # ========================================================
    # TRAINING COMPLETE
    # ========================================================

    print()
    print("=" * 60)
    print("              TRAINING COMPLETE")
    print("=" * 60)

    print(f"Best validation loss : {best_val_loss:.6f}")
    print(f"Checkpoint           : {BEST_MODEL}")
    print()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    train()

