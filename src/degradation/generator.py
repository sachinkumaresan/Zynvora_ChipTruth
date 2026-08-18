from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance


INPUT_IMAGE = Path("data/input/sample_semiconductor.png")
CLEAN_DIR = Path("data/train/clean")
DEGRADED_DIR = Path("data/train/degraded")

NUM_SAMPLES = 1000
SIZE = (256, 256)


def add_gaussian_noise(img, sigma):
    arr = np.asarray(img).astype(np.float32)
    noise = np.random.normal(0, sigma, arr.shape)
    arr = np.clip(arr + noise, 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def add_speckle_noise(img, strength):
    arr = np.asarray(img).astype(np.float32) / 255.0
    noise = np.random.randn(*arr.shape) * strength
    arr = arr + arr * noise
    arr = np.clip(arr * 255.0, 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def add_low_resolution(img):
    low_sizes = [(128, 128), (192, 192), (256, 256)]
    low_size = random.choice(low_sizes)

    if low_size == (256, 256):
        return img

    small = img.resize(low_size, Image.Resampling.BICUBIC)
    return small.resize(SIZE, Image.Resampling.BICUBIC)


def degrade(img):
    result = img.copy()

    # Random blur
    if random.random() < 0.8:
        radius = random.uniform(0.3, 1.5)
        result = result.filter(ImageFilter.GaussianBlur(radius))

    # Gaussian noise
    if random.random() < 0.9:
        sigma = random.uniform(3, 25)
        result = add_gaussian_noise(result, sigma)

    # Speckle noise
    if random.random() < 0.7:
        strength = random.uniform(0.03, 0.15)
        result = add_speckle_noise(result, strength)

    # Resolution degradation
    if random.random() < 0.9:
        result = add_low_resolution(result)

    # Slight contrast variation
    if random.random() < 0.4:
        factor = random.uniform(0.85, 1.15)
        result = ImageEnhance.Contrast(result).enhance(factor)

    return result


def make_augmented_clean(img):
    result = img.copy()

    # Geometric augmentation
    if random.random() < 0.5:
        result = result.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    if random.random() < 0.5:
        result = result.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    # Small rotation
    angle = random.uniform(-5, 5)
    result = result.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        fillcolor=0
    )

    return result.resize(SIZE, Image.Resampling.BICUBIC)


def main():
    if not INPUT_IMAGE.exists():
        raise FileNotFoundError(
            f"Input image not found: {INPUT_IMAGE}"
        )

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    DEGRADED_DIR.mkdir(parents=True, exist_ok=True)

    base = Image.open(INPUT_IMAGE).convert("L")

    print("=" * 50)
    print("CHIPTRUTH SYNTHETIC DATASET GENERATOR")
    print("=" * 50)
    print(f"Source image : {INPUT_IMAGE}")
    print(f"Samples      : {NUM_SAMPLES}")
    print(f"Image size   : {SIZE}")
    print()

    for i in range(NUM_SAMPLES):
        clean = make_augmented_clean(base)
        degraded = degrade(clean)

        clean_path = CLEAN_DIR / f"clean_{i:05d}.png"
        degraded_path = DEGRADED_DIR / f"degraded_{i:05d}.png"

        clean.save(clean_path)
        degraded.save(degraded_path)

        if (i + 1) % 100 == 0:
            print(f"Generated {i + 1}/{NUM_SAMPLES}")

    print()
    print("=" * 50)
    print("DATASET GENERATION COMPLETE")
    print("=" * 50)
    print(f"Clean images    : {CLEAN_DIR}")
    print(f"Degraded images : {DEGRADED_DIR}")


if __name__ == "__main__":
    main()
