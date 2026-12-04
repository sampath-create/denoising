#!/usr/bin/env python3
"""
MRI denoising pipeline for 2D grayscale MRI image datasets.

Noise-specific methods:
  * Gaussian noise       -> BM3D
  * Multiplicative speckle -> adaptive Lee filter
  * Salt-and-pepper      -> switching median filter

The script preserves the input files and writes denoised PNGs to a new folder.
Use --noise-type auto only when filenames or folder names contain a noise label
such as "gaussian", "speckle", "salt_pepper", or "impulse".
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter, median_filter
from skimage.restoration import estimate_sigma

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def load_grayscale(path: Path) -> np.ndarray:
    """Load an image as float32 in [0, 1]."""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Unsupported or empty image: {path}")
    return np.clip(arr / 255.0, 0.0, 1.0)


def save_grayscale(image: np.ndarray, path: Path) -> None:
    """Save a [0, 1] grayscale image as an 8-bit PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    Image.fromarray(out, mode="L").save(path)


def infer_noise_type(path: Path) -> Optional[str]:
    """
    Infer noise type from filename/folder labels.
    Does not pretend to reliably classify unlabeled noise from pixels.
    """
    text = " ".join([path.name, *[p.name for p in path.parents]]).lower()
    if any(token in text for token in ("salt_pepper", "salt-and-pepper", "salt pepper",
                                       "impulse", "sp_noise", "s&p")):
        return "impulse"
    if "speckle" in text:
        return "speckle"
    if "gaussian" in text or "gauss" in text:
        return "gaussian"
    if "motion" in text or "blur" in text:
        return "unsupported"
    return None


def estimate_gaussian_sigma(image: np.ndarray, manual_sigma: float, scale: float) -> float:
    """
    Estimate additive Gaussian noise standard deviation in normalized [0,1] units.
    A manual sigma supplied by the user takes precedence.
    """
    if manual_sigma > 0:
        sigma = manual_sigma
    else:
        sigma = float(estimate_sigma(image, channel_axis=None, average_sigmas=True))
        if not math.isfinite(sigma):
            raise RuntimeError("Gaussian noise estimation failed; supply --sigma manually.")
    sigma *= scale
    # Guard against nonsensical estimates. This is a practical range for 8-bit images.
    return float(np.clip(sigma, 0.003, 0.25))


def denoise_gaussian_bm3d(
    image: np.ndarray, manual_sigma: float, sigma_scale: float
) -> tuple[np.ndarray, dict]:
    """BM3D is the preferred classical method for additive white Gaussian noise."""
    try:
        from bm3d import bm3d
    except ImportError as exc:
        raise RuntimeError(
            "BM3D is not installed. Run: python -m pip install bm3d"
        ) from exc

    sigma = estimate_gaussian_sigma(image, manual_sigma, sigma_scale)
    result = bm3d(image.astype(np.float64), sigma_psd=sigma)
    result = np.asarray(result, dtype=np.float32)
    return np.clip(result, 0.0, 1.0), {"estimated_sigma": sigma}


def denoise_speckle_lee(image: np.ndarray, window_size: int = 7) -> tuple[np.ndarray, dict]:
    """
    Adaptive Lee filter for multiplicative speckle.
    Local statistics control the amount of smoothing, helping retain edges.
    """
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("--lee-window must be an odd integer >= 3")

    img = image.astype(np.float32)
    local_mean = uniform_filter(img, size=window_size, mode="reflect")
    local_mean_sq = uniform_filter(img * img, size=window_size, mode="reflect")
    local_var = np.maximum(local_mean_sq - local_mean * local_mean, 0.0)

    eps = 1e-8
    local_cv2 = local_var / (local_mean * local_mean + eps)

    # Estimate the multiplicative noise variance from relatively homogeneous
    # non-background regions (lower tail of local coefficient-of-variation²).
    valid = local_mean > max(0.02, float(np.percentile(img[img > 0], 5)) if np.any(img > 0) else 0.02)
    values = local_cv2[valid]
    if values.size == 0:
        raise RuntimeError("Could not estimate speckle level from this image.")

    noise_cv2 = float(np.percentile(values, 20))
    noise_cv2 = float(np.clip(noise_cv2, 0.005, 1.0))

    weight = local_var / (local_var + noise_cv2 * local_mean * local_mean + eps)
    result = local_mean + weight * (img - local_mean)
    return np.clip(result, 0.0, 1.0), {
        "estimated_speckle_cv2": noise_cv2,
        "lee_window": window_size,
    }


def denoise_impulse_switching_median(
    image: np.ndarray, threshold_8bit: float = 35.0, window_size: int = 3
) -> tuple[np.ndarray, dict]:
    """
    Switching median: change only likely isolated impulse pixels.
    Extreme values are checked against a local median to avoid replacing
    genuine dark/bright anatomical structures unnecessarily.
    """
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("--impulse-window must be an odd integer >= 3")

    local_med = median_filter(image, size=window_size, mode="reflect")
    residual_8bit = np.abs(image - local_med) * 255.0
    near_black = image <= (2.0 / 255.0)
    near_white = image >= (253.0 / 255.0)
    mask = (near_black | near_white) & (residual_8bit >= threshold_8bit)

    result = image.copy()
    result[mask] = local_med[mask]
    return np.clip(result, 0.0, 1.0), {
        "replaced_pixel_fraction": float(mask.mean()),
        "replaced_pixels": int(mask.sum()),
    }


def run_one(
    src: Path,
    input_root: Path,
    output_root: Path,
    noise_type_arg: str,
    manual_sigma: float,
    sigma_scale: float,
    lee_window: int,
    impulse_threshold: float,
    impulse_window: int,
) -> dict:
    noise_type = infer_noise_type(src) if noise_type_arg == "auto" else noise_type_arg
    if noise_type is None:
        raise RuntimeError(
            "Noise type is not encoded in this filename/folder. "
            "Run with --noise-type gaussian, speckle, or impulse."
        )
    if noise_type == "unsupported":
        raise RuntimeError(
            "Blur/motion-artifact images need deblurring or motion-artifact correction; "
            "the denoisers in this script are not appropriate."
        )

    image = load_grayscale(src)

    if noise_type == "gaussian":
        denoised, details = denoise_gaussian_bm3d(image, manual_sigma, sigma_scale)
        method = "BM3D"
        subfolder = "gaussian_BM3D"
    elif noise_type == "speckle":
        denoised, details = denoise_speckle_lee(image, lee_window)
        method = "Adaptive_Lee"
        subfolder = "speckle_Lee"
    elif noise_type == "impulse":
        denoised, details = denoise_impulse_switching_median(
            image, impulse_threshold, impulse_window
        )
        method = "Switching_Median"
        subfolder = "impulse_SwitchingMedian"
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

    relative = src.relative_to(input_root)
    out_path = (output_root / subfolder / relative).with_suffix(".png")
    compare_path = output_root / "comparisons" / relative.with_suffix(".png")
    save_grayscale(denoised, out_path)

    # Side-by-side original and denoised image for visual quality inspection.
    comparison = np.concatenate([image, denoised], axis=1)
    save_grayscale(comparison, compare_path)

    row = {
        "source": str(relative),
        "noise_type": noise_type,
        "method": method,
        "output": str(out_path),
        **details,
        "status": "ok",
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Noise-specific denoising for 2D brain MRI image datasets."
    )
    parser.add_argument("--input", required=True, help="Input dataset folder")
    parser.add_argument("--output", required=True, help="New output folder")
    parser.add_argument(
        "--noise-type",
        choices=["auto", "gaussian", "speckle", "impulse"],
        default="auto",
        help="Use auto only when filenames/folders identify the noise type.",
    )
    parser.add_argument(
        "--sigma", type=float, default=0.0,
        help="Manual BM3D Gaussian sigma in [0,1]; 0 means estimate automatically.",
    )
    parser.add_argument(
        "--sigma-scale", type=float, default=0.9,
        help="Scale the automatic/manual BM3D sigma. Lower values preserve more detail.",
    )
    parser.add_argument("--lee-window", type=int, default=7, help="Odd Lee-filter window size")
    parser.add_argument("--impulse-threshold", type=float, default=35.0,
                        help="Replace extreme impulse pixels only when local difference exceeds this 8-bit value.")
    parser.add_argument("--impulse-window", type=int, default=3,
                        help="Odd local-median window size.")
    parser.add_argument("--max-images", type=int, default=0,
                        help="Maximum number of images; 0 processes all.")
    args = parser.parse_args()

    input_root = Path(args.input).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()
    if not input_root.exists() or not input_root.is_dir():
        raise SystemExit(f"Input directory does not exist: {input_root}")
    if input_root == output_root or input_root in output_root.parents:
        raise SystemExit("Output must be a separate folder, not inside the input folder.")

    files = sorted(
        p for p in input_root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if args.max_images > 0:
        files = files[:args.max_images]
    if not files:
        raise SystemExit(f"No supported images found under: {input_root}")

    output_root.mkdir(parents=True, exist_ok=True)
    report_path = output_root / "denoising_report.csv"
    rows = []

    print(f"Found {len(files)} images.")
    for index, src in enumerate(files, start=1):
        try:
            row = run_one(
                src, input_root, output_root, args.noise_type, args.sigma,
                args.sigma_scale, args.lee_window, args.impulse_threshold,
                args.impulse_window,
            )
            rows.append(row)
            print(f"[{index}/{len(files)}] OK: {src.name} -> {row['method']}")
        except Exception as exc:
            logging.exception("Failed on %s", src)
            rows.append({
                "source": str(src.relative_to(input_root)),
                "status": "failed",
                "error": str(exc),
            })
            print(f"[{index}/{len(files)}] FAILED: {src.name}: {exc}")

    fieldnames = sorted({key for row in rows for key in row.keys()})
    with report_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    good = sum(row.get("status") == "ok" for row in rows)
    print(f"\nFinished: {good}/{len(files)} images processed.")
    print(f"Report: {report_path}")
    print(f"Results: {output_root}")


if __name__ == "__main__":
    main()
