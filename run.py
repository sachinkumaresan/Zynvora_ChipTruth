#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import torch

from models.chiptruth_model import build_model


DEFAULT_CHECKPOINT = Path("models/chiptruth_final.pth")


def load_npy(path):
    array = np.load(path)

    if array.ndim == 3:
        if array.shape[-1] == 1:
            array = array[..., 0]
        elif array.shape[0] == 1:
            array = array[0]

    if array.ndim != 2:
        raise ValueError(
            f"{path.name}: expected 2D grayscale array, "
            f"got shape {array.shape}"
        )

    array = array.astype(np.float32)

    if array.size == 0:
        raise ValueError(
            f"{path.name}: empty array"
        )

    if array.max() > 1.0:
        array = array / 255.0

    array = np.nan_to_num(
        array,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )

    array = np.clip(
        array,
        0.0,
        1.0
    )

    tensor = torch.from_numpy(
        array
    ).unsqueeze(0).unsqueeze(0)

    return tensor


def save_npy(tensor, path):
    output = (
        tensor
        .detach()
        .float()
        .cpu()
        .squeeze()
    )

    array = output.numpy().astype(
        np.float32
    )

    if array.ndim != 2:
        raise ValueError(
            f"Output must be 2D, got {array.shape}"
        )

    array = np.nan_to_num(
        array,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )

    array = np.clip(
        array,
        0.0,
        1.0
    )

    np.save(
        path,
        array
    )


def load_model(checkpoint_path, device):

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = build_model().to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint[
                "model_state_dict"
            ]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint[
                "state_dict"
            ]

        else:
            state_dict = checkpoint

    else:
        state_dict = checkpoint

    model.load_state_dict(
        state_dict
    )

    model.eval()

    return model


@torch.inference_mode()
def restore_image(
    model,
    input_path,
    output_path,
    device
):

    x = load_npy(
        input_path
    ).to(device)

    input_height = x.shape[-2]
    input_width = x.shape[-1]

    if input_height == 128 and input_width == 128:

        expected_height = 256
        expected_width = 256

    elif input_height == 256 and input_width == 256:

        expected_height = 512
        expected_width = 512

    else:

        raise ValueError(
            f"{input_path.name}: unsupported input "
            f"resolution {input_width}x{input_height}. "
            f"Supported resolutions are 128x128 and 256x256."
        )

    output = model(x)

    if isinstance(output, (tuple, list)):
        restored = output[0]
    else:
        restored = output

    restored = torch.nan_to_num(
        restored,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )

    restored = torch.clamp(
        restored,
        0.0,
        1.0
    )

    output_height = restored.shape[-2]
    output_width = restored.shape[-1]

    if (
        output_height != expected_height
        or output_width != expected_width
    ):
        raise RuntimeError(
            f"{input_path.name}: model produced "
            f"{output_width}x{output_height}, expected "
            f"{expected_width}x{expected_height}"
        )

    save_npy(
        restored,
        output_path
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "ChipTruth semiconductor image "
            "restoration inference"
        )
    )

    parser.add_argument(
        "input_dir",
        help="Directory containing input .npy files"
    )

    parser.add_argument(
        "output_dir",
        help="Directory for restored .npy files"
    )

    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help=(
            "Model checkpoint path "
            f"(default: {DEFAULT_CHECKPOINT})"
        )
    )

    args = parser.parse_args()

    input_dir = Path(
        args.input_dir
    )

    output_dir = Path(
        args.output_dir
    )

    checkpoint_path = Path(
        args.checkpoint
    )

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory not found: {input_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    input_files = sorted(
        input_dir.glob("*.npy")
    )

    if not input_files:
        raise RuntimeError(
            f"No .npy files found in {input_dir}"
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"ChipTruth inference device: {device}"
    )

    print(
        f"Checkpoint: {checkpoint_path}"
    )

    model = load_model(
        checkpoint_path,
        device
    )

    processed = 0

    for input_path in input_files:

        output_path = (
            output_dir /
            input_path.name
        )

        restore_image(
            model,
            input_path,
            output_path,
            device
        )

        output = np.load(
            output_path
        )

        if output.ndim != 2:
            raise RuntimeError(
                f"{output_path.name}: "
                f"output is not 2D"
            )

        if not np.isfinite(
            output
        ).all():
            raise RuntimeError(
                f"{output_path.name}: "
                f"output contains NaN or Inf"
            )

        if (
            output.min() < 0.0
            or output.max() > 1.0
        ):
            raise RuntimeError(
                f"{output_path.name}: "
                f"output outside [0,1]"
            )

        print(
            f"[OK] {input_path.name} "
            f"{output.shape} -> "
            f"{output.shape}"
        )

        processed += 1

    print()
    print(
        f"Processed {processed} file(s)."
    )


if __name__ == "__main__":
    main()
