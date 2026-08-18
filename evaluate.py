import time
import torch
import lpips
from PIL import Image
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


CLEAN = "data/train/clean/clean_00000.png"
DEGRADED = "data/train/degraded/degraded_00000.png"
RESTORED = "data/output/final_restored.png"


def load_image(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def lpips_image(path):
    img = load_image(path)

    # LPIPS expects 3-channel RGB
    img = np.stack([img, img, img], axis=0)
    img = torch.from_numpy(img).unsqueeze(0).float()
    img = img * 2.0 - 1.0

    return img


def main():

    print("=" * 50)
    print("        CHIPTRUTH EVALUATION")
    print("=" * 50)

    clean = load_image(CLEAN)
    degraded = load_image(DEGRADED)
    restored = load_image(RESTORED)

    # -----------------------------
    # PSNR
    # -----------------------------
    degraded_psnr = peak_signal_noise_ratio(
        clean, degraded, data_range=1.0
    )

    restored_psnr = peak_signal_noise_ratio(
        clean, restored, data_range=1.0
    )

    # -----------------------------
    # SSIM
    # -----------------------------
    degraded_ssim = structural_similarity(
        clean, degraded, data_range=1.0
    )

    restored_ssim = structural_similarity(
        clean, restored, data_range=1.0
    )

    # -----------------------------
    # LPIPS
    # -----------------------------
    loss_fn = lpips.LPIPS(net="alex")
    loss_fn.eval()

    with torch.no_grad():
        degraded_lpips = loss_fn(
            lpips_image(CLEAN),
            lpips_image(DEGRADED)
        ).item()

        restored_lpips = loss_fn(
            lpips_image(CLEAN),
            lpips_image(RESTORED)
        ).item()

    # -----------------------------
    # Improvement
    # -----------------------------
    psnr_gain = restored_psnr - degraded_psnr
    ssim_gain = restored_ssim - degraded_ssim
    lpips_gain = degraded_lpips - restored_lpips

    print()
    print("BASELINE — DEGRADED IMAGE")
    print(f"PSNR  : {degraded_psnr:.4f} dB")
    print(f"SSIM  : {degraded_ssim:.4f}")
    print(f"LPIPS : {degraded_lpips:.4f}")

    print()
    print("CHIPTRUTH — RESTORED IMAGE")
    print(f"PSNR  : {restored_psnr:.4f} dB")
    print(f"SSIM  : {restored_ssim:.4f}")
    print(f"LPIPS : {restored_lpips:.4f}")

    print()
    print("IMPROVEMENT")
    print(f"PSNR Gain  : {psnr_gain:+.4f} dB")
    print(f"SSIM Gain  : {ssim_gain:+.4f}")
    print(f"LPIPS Gain : {lpips_gain:+.4f}")

    print()
    print("=" * 50)
    print("Evaluation completed successfully.")
    print("=" * 50)


if __name__ == "__main__":
    main()
