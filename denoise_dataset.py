
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from scipy.ndimage import median_filter, gaussian_filter
from skimage.restoration import (
    denoise_nl_means,
    denoise_wavelet,
    estimate_sigma,
    denoise_bilateral,
)
from skimage.metrics import structural_similarity

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

ALGORITHMS = [
    "nlm",
    "wavelet",
    "bilateral",
    "median",
    "gaussian",
]


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


# --------------------------------------------------
# IMAGE LOADING
# --------------------------------------------------

def load_image(path: Path):
    """
    Load image as normalized grayscale or RGB float32.
    Preserve the image's channel configuration.
    """

    with Image.open(path) as img:

        if img.mode in ("RGB", "RGBA", "P"):
            img = img.convert("RGB")
            channel_axis = -1
        else:
            img = img.convert("L")
            channel_axis = None

        image = np.asarray(img, dtype=np.float32) / 255.0

    return image, channel_axis


def save_image(image: np.ndarray, path: Path):
    """Save normalized image as PNG."""

    path.parent.mkdir(parents=True, exist_ok=True)

    image = np.clip(image, 0, 1)
    image = (image * 255).round().astype(np.uint8)

    Image.fromarray(image).save(path)


# --------------------------------------------------
# NOISE ESTIMATION
# --------------------------------------------------

def estimate_noise(image, channel_axis):
    """
    Estimate noise scale for algorithm parameterization.
    This is not a validated measurement of MRI scanner noise.
    """

    sigma = estimate_sigma(
        image,
        channel_axis=channel_axis,
        average_sigmas=True,
    )

    return float(sigma)


# --------------------------------------------------
# ALGORITHM 1: NON-LOCAL MEANS
# --------------------------------------------------

def apply_nlm(image, sigma, channel_axis):

    h = max(0.8 * sigma, 0.005)

    result = denoise_nl_means(
        image,
        h=h,
        patch_size=5,
        patch_distance=6,
        fast_mode=True,
        channel_axis=channel_axis,
    )

    return np.clip(result, 0, 1)


# --------------------------------------------------
# ALGORITHM 2: WAVELET DENOISING
# --------------------------------------------------

def apply_wavelet(image, sigma, channel_axis):

    result = denoise_wavelet(
        image,
        sigma=sigma,
        wavelet="db1",
        wavelet_levels=3,
        mode="soft",
        method="BayesShrink",
        rescale_sigma=True,
        channel_axis=channel_axis,
    )

    return np.clip(result, 0, 1)


# --------------------------------------------------
# ALGORITHM 3: BILATERAL FILTERING
# --------------------------------------------------

def apply_bilateral(image, sigma, channel_axis):

    result = denoise_bilateral(
        image,
        sigma_color=max(1.5 * sigma, 0.02),
        sigma_spatial=3,
        channel_axis=channel_axis,
    )

    return np.clip(result, 0, 1)


# --------------------------------------------------
# ALGORITHM 4: MEDIAN FILTERING
# --------------------------------------------------

def apply_median(image, sigma, channel_axis):

    if channel_axis is None:
        result = median_filter(image, size=3)
    else:
        # Do not mix information across RGB channels.
        result = median_filter(image, size=(3, 3, 1))

    return np.clip(result, 0, 1)


# --------------------------------------------------
# ALGORITHM 5: GAUSSIAN FILTERING
# --------------------------------------------------

def apply_gaussian(image, sigma, channel_axis):

    if channel_axis is None:
        result = gaussian_filter(image, sigma=0.7)
    else:
        result = gaussian_filter(
            image,
            sigma=(0.7, 0.7, 0),
        )

    return np.clip(result, 0, 1)


# --------------------------------------------------
# ALGORITHM DISPATCHER
# --------------------------------------------------

def denoise(image, algorithm, sigma, channel_axis):

    methods = {
        "nlm": apply_nlm,
        "wavelet": apply_wavelet,
        "bilateral": apply_bilateral,
        "median": apply_median,
        "gaussian": apply_gaussian,
    }

    if algorithm not in methods:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    return methods[algorithm](
        image,
        sigma,
        channel_axis,
    )


# --------------------------------------------------
# VISUAL COMPARISON
# --------------------------------------------------

def save_comparison(original, outputs, destination):

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    count = len(outputs) + 1

    fig, axes = plt.subplots(
        1,
        count,
        figsize=(5 * count, 5),
    )

    if count == 1:
        axes = [axes]

    axes[0].imshow(
        original,
        cmap="gray" if original.ndim == 2 else None,
        vmin=0,
        vmax=1,
    )

    axes[0].set_title("Original")
    axes[0].axis("off")

    for index, (name, output) in enumerate(
        outputs.items(),
        start=1,
    ):

        axes[index].imshow(
            output,
            cmap="gray" if output.ndim == 2 else None,
            vmin=0,
            vmax=1,
        )

        axes[index].set_title(name.upper())
        axes[index].axis("off")

    plt.tight_layout()
    plt.savefig(destination, dpi=130)
    plt.close(fig)


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(original, processed, channel_axis):

    difference = original - processed

    # SSIM compares the input with its processed version.
    # It is not a measure of ground-truth denoising accuracy.

    ssim = structural_similarity(
        original,
        processed,
        channel_axis=channel_axis,
        data_range=1.0,
    )

    return {
        "original_std": float(original.std()),
        "processed_std": float(processed.std()),
        "difference_std": float(difference.std()),
        "ssim_input_output": float(ssim),
    }


# --------------------------------------------------
# DATASET PROCESSING
# --------------------------------------------------

def process_dataset(
    input_dir,
    output_dir,
    algorithms,
    max_images=None,
):

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {input_dir}"
        )

    paths = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not paths:
        raise RuntimeError(
            f"No supported images found in {input_dir}"
        )

    if max_images is not None:
        paths = paths[:max_images]

    logging.info("Images found: %d", len(paths))
    logging.info("Algorithms: %s", algorithms)

    report_records = []
    failed_records = []

    for path in tqdm(paths, desc="Processing dataset"):

        try:

            original, channel_axis = load_image(path)

            sigma = estimate_noise(
                original,
                channel_axis,
            )

            algorithm_outputs = {}

            for algorithm in algorithms:

                processed = denoise(
                    original,
                    algorithm,
                    sigma,
                    channel_axis,
                )

                algorithm_outputs[algorithm] = processed

                relative_path = path.relative_to(input_dir)

                output_path = (
                    output_dir
                    / algorithm
                    / relative_path.with_suffix(".png")
                )

                save_image(
                    processed,
                    output_path,
                )

                metrics = calculate_metrics(
                    original,
                    processed,
                    channel_axis,
                )

                report_records.append({
                    "filename": str(relative_path),
                    "algorithm": algorithm,
                    "estimated_sigma": sigma,
                    **metrics,
                    "output_path": str(output_path),
                })

            # Save comparison for every source image.
            relative_path = path.relative_to(input_dir)

            comparison_path = (
                output_dir
                / "comparisons"
                / relative_path.with_suffix(".jpg")
            )

            save_comparison(
                original,
                algorithm_outputs,
                comparison_path,
            )

        except Exception as exc:

            logging.exception(
                "Error processing %s",
                path,
            )

            failed_records.append({
                "filename": str(path),
                "error": str(exc),
            })

    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(report_records).to_csv(
        reports_dir / "denoising_metrics.csv",
        index=False,
    )

    pd.DataFrame(failed_records).to_csv(
        reports_dir / "failed_images.csv",
        index=False,
    )

    logging.info("Denoising completed.")
    logging.info("Results saved to: %s", output_dir)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="MRI dataset denoising benchmark"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input dataset directory",
    )

    parser.add_argument(
        "--output",
        default="denoising_results",
        help="Output directory",
    )

    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=ALGORITHMS,
        choices=ALGORITHMS,
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=20,
        help="Use 0 for all images",
    )

    args = parser.parse_args()

    if args.max_images < 0:
        parser.error("--max-images cannot be negative")

    process_dataset(
        input_dir=args.input,
        output_dir=args.output,
        algorithms=args.algorithms,
        max_images=args.max_images or None,
    )


if __name__ == "__main__":
    main()
