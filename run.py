#!/usr/bin/env python3

import argparse
from pathlib import Path

import torch
from PIL import Image
from models.chiptruth_model import build_model


def load_image(path):
    image = Image.open(path).convert("L")
    tensor = torch.from_numpy(
        __import__("numpy").array(image, dtype="float32") / 255.0
    )
    tensor = tensor.unsqueeze(0).unsqueeze(0)
    return tensor


def save_image(tensor, path):
    tensor = tensor.detach().cpu().clamp(0, 1)
    array = (tensor.squeeze().numpy() * 255).astype("uint8")
    Image.fromarray(array, mode="L").save(path)


def restore_image(model, input_path, output_path, device):
    x = load_image(input_path).to(device)

    with torch.no_grad():
        output = model(x)

    if isinstance(output, (tuple, list)):
        output = output[0]

    save_image(output, output_path)


def main():
    parser = argparse.ArgumentParser(
        description="ChipTruth semiconductor image restoration"
    )

    parser.add_argument(
        "--input",
        default="data/input/sample_semiconductor.png"
    )

    parser.add_argument(
        "--output",
        default="data/output/restored_sample.png"
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/chiptruth.pth"
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    checkpoint_path = Path(args.checkpoint)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input image not found: {input_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("======================================")
    print("        CHIPTRUTH INFERENCE")
    print("======================================")
    print(f"Input     : {input_path}")
    print(f"Device    : {device}")

    model = build_model().to(device)

    if checkpoint_path.exists():
        print(f"Checkpoint: {checkpoint_path}")
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False
        )

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]

        model.load_state_dict(checkpoint)
        print("Trained model loaded.")
    else:
        print("WARNING: No trained checkpoint found.")
        print("Running with initialized model for pipeline testing.")

    model.eval()

    restore_image(
        model,
        input_path,
        output_path,
        device
    )

    print("--------------------------------------")
    print("RESTORATION COMPLETE")
    print(f"Output    : {output_path}")
    print("======================================")


if __name__ == "__main__":
    main()
