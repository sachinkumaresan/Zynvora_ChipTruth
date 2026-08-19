from pathlib import Path
import random

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from models.chiptruth_model import build_model


# ============================================================
# CHIPTRUTH FINAL TRAINING
#
# 128x128 degraded -> 256x256 clean
# 256x256 degraded -> 512x512 clean
# ============================================================

CLEAN_DIR = Path("data/train_final/clean")
DEGRADED_DIR = Path("data/train_final/degraded")

CHECKPOINT = Path("models/chiptruth_final.pth")

SEED = 42

BATCH_SIZE = 2
EPOCHS = 5
LEARNING_RATE = 1e-4

PATCH_SIZE = 64

VAL_RATIO = 0.10

NUM_WORKERS = 0


# ============================================================
# Reproducibility
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# Dataset
# ============================================================

class ChipTruthDataset(Dataset):

    def __init__(
        self,
        pairs,
        patch_size=64,
        training=True
    ):

        self.pairs = pairs
        self.patch_size = patch_size
        self.training = training

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):

        degraded_path, clean_path = self.pairs[index]

        degraded = np.asarray(
            Image.open(
                degraded_path
            ).convert("L"),
            dtype=np.float32
        ) / 255.0

        clean = np.asarray(
            Image.open(
                clean_path
            ).convert("L"),
            dtype=np.float32
        ) / 255.0

        degraded = np.ascontiguousarray(
            degraded
        )

        clean = np.ascontiguousarray(
            clean
        )

        dh, dw = degraded.shape
        ch, cw = clean.shape

        if ch != dh * 2 or cw != dw * 2:
            raise ValueError(
                f"Invalid pair: "
                f"{degraded_path.name} "
                f"degraded={degraded.shape}, "
                f"clean={clean.shape}"
            )

        input_patch = min(
            self.patch_size,
            dh
        )

        target_patch = input_patch * 2

        if self.training:

            top = random.randint(
                0,
                dh - input_patch
            )

            left = random.randint(
                0,
                dw - input_patch
            )

        else:

            top = (
                dh - input_patch
            ) // 2

            left = (
                dw - input_patch
            ) // 2

        degraded_patch = degraded[
            top:top + input_patch,
            left:left + input_patch
        ]

        target_top = top * 2
        target_left = left * 2

        clean_patch = clean[
            target_top:target_top + target_patch,
            target_left:target_left + target_patch
        ]

        # Random augmentation
        if self.training:

            if random.random() < 0.5:

                degraded_patch = np.fliplr(
                    degraded_patch
                )

                clean_patch = np.fliplr(
                    clean_patch
                )

            if random.random() < 0.5:

                degraded_patch = np.flipud(
                    degraded_patch
                )

                clean_patch = np.flipud(
                    clean_patch
                )

            rotation = random.randint(
                0,
                3
            )

            degraded_patch = np.rot90(
                degraded_patch,
                rotation
            )

            clean_patch = np.rot90(
                clean_patch,
                rotation
            )

        degraded_patch = np.ascontiguousarray(
            degraded_patch,
            dtype=np.float32
        )

        clean_patch = np.ascontiguousarray(
            clean_patch,
            dtype=np.float32
        )

        degraded_tensor = torch.from_numpy(
            degraded_patch
        ).unsqueeze(0)

        clean_tensor = torch.from_numpy(
            clean_patch
        ).unsqueeze(0)

        return (
            degraded_tensor,
            clean_tensor
        )


# ============================================================
# Collect paired files
# ============================================================

def collect_pairs():

    clean_files = {
        p.name: p
        for p in CLEAN_DIR.glob("*.png")
    }

    degraded_files = {
        p.name: p
        for p in DEGRADED_DIR.glob("*.png")
    }

    names = sorted(
        set(clean_files) &
        set(degraded_files)
    )

    if not names:

        raise RuntimeError(
            "No paired training files found."
        )

    pairs = []

    for name in names:

        clean_path = clean_files[name]
        degraded_path = degraded_files[name]

        pairs.append(
            (
                degraded_path,
                clean_path
            )
        )

    return pairs


# ============================================================
# Evidence target
# ============================================================

def make_evidence_target(
    degraded,
    clean
):

    baseline = F.interpolate(
        degraded,
        size=clean.shape[-2:],
        mode="bicubic",
        align_corners=False
    )

    error = torch.abs(
        baseline - clean
    )

    # Higher confidence where the simple
    # upsampled input is already close to target.
    evidence = torch.exp(
        -10.0 * error
    )

    return torch.clamp(
        evidence,
        0.0,
        1.0
    )


# ============================================================
# Loss
# ============================================================

def restoration_loss(
    restored,
    target
):

    l1 = F.l1_loss(
        restored,
        target
    )

    mse = F.mse_loss(
        restored,
        target
    )

    return (
        0.8 * l1 +
        0.2 * mse
    )


# ============================================================
# Main
# ============================================================

def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print("=" * 70)
    print("CHIPTRUTH FINAL TRAINING")
    print("=" * 70)

    print(
        f"Device          : {device}"
    )

    print(
        f"Clean directory : {CLEAN_DIR}"
    )

    print(
        f"Degraded dir    : {DEGRADED_DIR}"
    )

    print(
        f"Batch size      : {BATCH_SIZE}"
    )

    print(
        f"Epochs          : {EPOCHS}"
    )

    print(
        f"Patch size      : {PATCH_SIZE}"
    )

    print(
        f"Learning rate   : {LEARNING_RATE}"
    )

    pairs = collect_pairs()

    print(
        f"Total pairs     : {len(pairs)}"
    )

    # Shuffle once
    generator = torch.Generator().manual_seed(
        SEED
    )

    indices = torch.randperm(
        len(pairs),
        generator=generator
    ).tolist()

    val_count = max(
        1,
        int(len(pairs) * VAL_RATIO)
    )

    val_indices = indices[
        :val_count
    ]

    train_indices = indices[
        val_count:
    ]

    train_pairs = [
        pairs[i]
        for i in train_indices
    ]

    val_pairs = [
        pairs[i]
        for i in val_indices
    ]

    train_dataset = ChipTruthDataset(
        train_pairs,
        patch_size=PATCH_SIZE,
        training=True
    )

    val_dataset = ChipTruthDataset(
        val_pairs,
        patch_size=PATCH_SIZE,
        training=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    model = build_model().to(
        device
    )

    print(
        f"Model parameters : "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=1
    )

    best_val_loss = float(
        "inf"
    )

    CHECKPOINT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        model.train()

        train_loss_total = 0.0

        for degraded, target in train_loader:

            degraded = degraded.to(
                device
            )

            target = target.to(
                device
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            restored, evidence = model(
                degraded
            )

            main_loss = restoration_loss(
                restored,
                target
            )

            evidence_target = make_evidence_target(
                degraded,
                target
            )

            evidence_loss = F.l1_loss(
                evidence,
                evidence_target
            )

            loss = (
                main_loss +
                0.10 * evidence_loss
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            train_loss_total += (
                loss.item()
            )

        train_loss = (
            train_loss_total /
            len(train_loader)
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        model.eval()

        val_loss_total = 0.0

        with torch.no_grad():

            for degraded, target in val_loader:

                degraded = degraded.to(
                    device
                )

                target = target.to(
                    device
                )

                restored, evidence = model(
                    degraded
                )

                main_loss = restoration_loss(
                    restored,
                    target
                )

                evidence_target = make_evidence_target(
                    degraded,
                    target
                )

                evidence_loss = F.l1_loss(
                    evidence,
                    evidence_target
                )

                loss = (
                    main_loss +
                    0.10 * evidence_loss
                )

                val_loss_total += (
                    loss.item()
                )

        val_loss = (
            val_loss_total /
            len(val_loader)
        )

        scheduler.step(
            val_loss
        )

        current_lr = optimizer.param_groups[0][
            "lr"
        ]

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"LR: {current_lr:.2e}"
        )

        # ----------------------------------------------------
        # Save best checkpoint
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "epoch":
                        epoch,

                    "val_loss":
                        val_loss,

                    "architecture":
                        "ChipTruth 2x Super Resolution",

                    "mapping":
                        "128->256 and 256->512"
                },
                CHECKPOINT
            )

            print(
                f"  Best model saved: "
                f"{CHECKPOINT}"
            )

    print()
    print("=" * 70)
    print(
        f"Best validation loss : "
        f"{best_val_loss:.6f}"
    )
    print(
        f"Final checkpoint     : "
        f"{CHECKPOINT}"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
