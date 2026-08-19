from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image


# ============================================================
# CHIPTRUTH KLA DATASET GENERATOR
#
# Ground Truth:
#   512x512 or 256x256
#
# Degraded Input:
#   256x256 or 128x128
#
# Mapping:
#   512 -> 256
#   256 -> 128
# ============================================================


SOURCE = Path("data/input/sample_semiconductor.png")

OUTPUT_ROOT = Path("data/train_final")

CLEAN_DIR = OUTPUT_ROOT / "clean"
DEGRADED_DIR = OUTPUT_ROOT / "degraded"

NUM_SAMPLES = 2000

RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def add_gaussian_noise(image, sigma):

    noise = np.random.normal(
        0.0,
        sigma,
        image.shape
    ).astype(np.float32)

    return image + noise


def add_speckle_noise(image, strength):

    noise = np.random.normal(
        0.0,
        strength,
        image.shape
    ).astype(np.float32)

    return image + image * noise


def apply_blur(image):

    kernel = random.choice([
        3,
        5
    ])

    sigma = random.uniform(
        0.4,
        1.2
    )

    return cv2.GaussianBlur(
        image,
        (kernel, kernel),
        sigma
    )


def random_contrast(image):

    alpha = random.uniform(
        0.90,
        1.10
    )

    beta = random.uniform(
        -0.03,
        0.03
    )

    return image * alpha + beta


def random_augmentation(image):

    # Horizontal flip
    if random.random() < 0.5:
        image = np.fliplr(image)

    # Vertical flip
    if random.random() < 0.5:
        image = np.flipud(image)

    # 90 degree rotations
    rotations = random.randint(
        0,
        3
    )

    image = np.rot90(
        image,
        rotations
    )

    image = np.ascontiguousarray(
        image
    )

    return image


def make_clean_256(source):

    image = cv2.resize(
        source,
        (256, 256),
        interpolation=cv2.INTER_CUBIC
    )

    image = random_augmentation(
        image
    )

    image = random_contrast(
        image
    )

    return np.clip(
        image,
        0.0,
        1.0
    )


def make_clean_512(source):

    image = cv2.resize(
        source,
        (512, 512),
        interpolation=cv2.INTER_CUBIC
    )

    image = random_augmentation(
        image
    )

    image = random_contrast(
        image
    )

    return np.clip(
        image,
        0.0,
        1.0
    )


def degrade_256_to_128(clean):

    # Blur before resolution reduction
    degraded = apply_blur(
        clean
    )

    # 512 -> 256 equivalent
    degraded = cv2.resize(
        degraded,
        (128, 128),
        interpolation=cv2.INTER_AREA
    )

    # Gaussian noise
    if random.random() < 0.85:

        sigma = random.uniform(
            0.015,
            0.06
        )

        degraded = add_gaussian_noise(
            degraded,
            sigma
        )

    # Speckle noise
    if random.random() < 0.85:

        strength = random.uniform(
            0.03,
            0.15
        )

        degraded = add_speckle_noise(
            degraded,
            strength
        )

    return degraded


def degrade_512_to_256(clean):

    # Blur before downsampling
    degraded = apply_blur(
        clean
    )

    # 512 -> 256
    degraded = cv2.resize(
        degraded,
        (256, 256),
        interpolation=cv2.INTER_AREA
    )

    # Gaussian noise
    if random.random() < 0.85:

        sigma = random.uniform(
            0.015,
            0.06
        )

        degraded = add_gaussian_noise(
            degraded,
            sigma
        )

    # Speckle noise
    if random.random() < 0.85:

        strength = random.uniform(
            0.03,
            0.15
        )

        degraded = add_speckle_noise(
            degraded,
            strength
        )

    return degraded


def save_image(array, path):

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

    image = (
        array * 255.0
    ).round().astype(
        np.uint8
    )

    Image.fromarray(
        image,
        mode="L"
    ).save(
        path
    )


def main():

    if not SOURCE.exists():

        raise FileNotFoundError(
            f"Source image not found: {SOURCE}"
        )

    CLEAN_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    DEGRADED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    source = np.asarray(
        Image.open(
            SOURCE
        ).convert("L"),
        dtype=np.float32
    ) / 255.0

    count_256 = 0
    count_128 = 0

    for index in range(
        NUM_SAMPLES
    ):

        # Approximately half:
        # 256 -> 128
        # half:
        # 512 -> 256

        if index % 2 == 0:

            clean = make_clean_256(
                source
            )

            degraded = degrade_256_to_128(
                clean
            )

            count_128 += 1

        else:

            clean = make_clean_512(
                source
            )

            degraded = degrade_512_to_256(
                clean
            )

            count_256 += 1

        filename = (
            f"sample_{index:05d}.png"
        )

        save_image(
            clean,
            CLEAN_DIR / filename
        )

        save_image(
            degraded,
            DEGRADED_DIR / filename
        )

    print()
    print("=" * 60)
    print("CHIPTRUTH FINAL DATASET GENERATED")
    print("=" * 60)

    print(
        f"Clean directory    : {CLEAN_DIR}"
    )

    print(
        f"Degraded directory : {DEGRADED_DIR}"
    )

    print(
        f"Total samples      : {NUM_SAMPLES}"
    )

    print(
        f"128 -> 256 samples : {count_128}"
    )

    print(
        f"256 -> 512 samples : {count_256}"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()
