from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from models.chiptruth_model import build_model


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLEAN_DIR = Path("data/train_final/clean")
DEGRADED_DIR = Path("data/train_final/degraded")
CHECKPOINT = Path("models/chiptruth_final.pth")


model = build_model().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


def load_image(path):

    image = np.asarray(
        Image.open(path).convert("L"),
        dtype=np.float32
    ) / 255.0

    return image


def evaluate_pair(degraded, clean):

    x = torch.from_numpy(
        degraded
    ).unsqueeze(0).unsqueeze(0).to(DEVICE)

    target = torch.from_numpy(
        clean
    ).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        restored, evidence = model(x)

        baseline = F.interpolate(
            x,
            size=target.shape[-2:],
            mode="bicubic",
            align_corners=False
        )

    restored = restored.squeeze().cpu().numpy()
    baseline = baseline.squeeze().cpu().numpy()

    restored = np.clip(restored, 0.0, 1.0)
    baseline = np.clip(baseline, 0.0, 1.0)

    target = clean

    chip_psnr = peak_signal_noise_ratio(
        target,
        restored,
        data_range=1.0
    )

    chip_ssim = structural_similarity(
        target,
        restored,
        data_range=1.0
    )

    base_psnr = peak_signal_noise_ratio(
        target,
        baseline,
        data_range=1.0
    )

    base_ssim = structural_similarity(
        target,
        baseline,
        data_range=1.0
    )

    return (
        chip_psnr,
        chip_ssim,
        base_psnr,
        base_ssim
    )


def main():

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

    sr_128_psnr = []
    sr_128_ssim = []
    base_128_psnr = []
    base_128_ssim = []

    sr_256_psnr = []
    sr_256_ssim = []
    base_256_psnr = []
    base_256_ssim = []

    print()
    print("=" * 75)
    print("              CHIPTRUTH FINAL MODEL EVALUATION")
    print("=" * 75)
    print()
    print("Total paired samples:", len(names))
    print("Device:", DEVICE)
    print()

    for index, name in enumerate(names, 1):

        degraded = load_image(
            degraded_files[name]
        )

        clean = load_image(
            clean_files[name]
        )

        result = evaluate_pair(
            degraded,
            clean
        )

        chip_psnr, chip_ssim, base_psnr, base_ssim = result

        if degraded.shape == (128, 128):

            sr_128_psnr.append(chip_psnr)
            sr_128_ssim.append(chip_ssim)

            base_128_psnr.append(base_psnr)
            base_128_ssim.append(base_ssim)

        elif degraded.shape == (256, 256):

            sr_256_psnr.append(chip_psnr)
            sr_256_ssim.append(chip_ssim)

            base_256_psnr.append(base_psnr)
            base_256_ssim.append(base_ssim)

        if index % 250 == 0:

            print(
                f"Evaluated {index}/{len(names)} samples..."
            )

    def avg(values):

        return (
            float(np.mean(values))
            if values
            else 0.0
        )

    print()
    print("=" * 75)
    print("128x128 -> 256x256")
    print("=" * 75)

    print(
        f"Samples          : {len(sr_128_psnr)}"
    )

    print(
        f"Bicubic PSNR     : {avg(base_128_psnr):.4f} dB"
    )

    print(
        f"ChipTruth PSNR   : {avg(sr_128_psnr):.4f} dB"
    )

    print(
        f"PSNR improvement : "
        f"{avg(sr_128_psnr) - avg(base_128_psnr):+.4f} dB"
    )

    print()

    print(
        f"Bicubic SSIM     : {avg(base_128_ssim):.4f}"
    )

    print(
        f"ChipTruth SSIM   : {avg(sr_128_ssim):.4f}"
    )

    print(
        f"SSIM improvement : "
        f"{avg(sr_128_ssim) - avg(base_128_ssim):+.4f}"
    )

    print()
    print("=" * 75)
    print("256x256 -> 512x512")
    print("=" * 75)

    print(
        f"Samples          : {len(sr_256_psnr)}"
    )

    print(
        f"Bicubic PSNR     : {avg(base_256_psnr):.4f} dB"
    )

    print(
        f"ChipTruth PSNR   : {avg(sr_256_psnr):.4f} dB"
    )

    print(
        f"PSNR improvement : "
        f"{avg(sr_256_psnr) - avg(base_256_psnr):+.4f} dB"
    )

    print()

    print(
        f"Bicubic SSIM     : {avg(base_256_ssim):.4f}"
    )

    print(
        f"ChipTruth SSIM   : {avg(sr_256_ssim):.4f}"
    )

    print(
        f"SSIM improvement : "
        f"{avg(sr_256_ssim) - avg(base_256_ssim):+.4f}"
    )

    print()
    print("=" * 75)
    print("Evaluation complete")
    print("=" * 75)


if __name__ == "__main__":
    main()
