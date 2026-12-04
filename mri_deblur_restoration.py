#!/usr/bin/env python3
"""
Artifact-specific MRI deblurring and motion restoration pipeline for 2D grayscale MRI datasets.

Artifact-specific methods:
  * Gaussian blur          -> Richardson-Lucy deconvolution
  * Bilateral/Median blur  -> Unsharp masking edge enhancement
  * Patient motion (PMA)   -> Wiener deconvolution

Preserves input files, writes restored PNGs and side-by-side comparisons,
and logs Laplacian-variance sharpness metrics to restoration_report.csv.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, laplace
from skimage.restoration import richardson_lucy, wiener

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


def gaussian_psf(size: int = 5, sigma: float = 1.2) -> np.ndarray:
    """Create a normalized 2D Gaussian point spread function (PSF)."""
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    psf = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return (psf / psf.sum()).astype(np.float32)


def infer_artifact_type(path: Path) -> Optional[str]:
    """Infer blur or motion artifact type from filename/folder labels."""
    name = path.name.lower()
    parents = " ".join(p.name.lower() for p in path.parents)
    if "pma" in name or "motion" in name or "motion" in parents:
        return "motion"
    if "gaussian" in name or "gauss" in name:
        return "gaussian_blur"
    if "bilateral" in name:
        return "bilateral_blur"
    if "median" in name:
        return "median_blur"
    if "blur" in parents:
        return "gaussian_blur"
    return None


def restore_richardson_lucy(
    image: np.ndarray, psf_size: int = 5, psf_sigma: float = 1.2, num_iter: int = 12
) -> tuple[np.ndarray, dict]:
    """Iterative Richardson-Lucy deconvolution for Gaussian-blurred MRIs."""
    psf = gaussian_psf(size=psf_size, sigma=psf_sigma)
    restored = richardson_lucy(image.astype(np.float64), psf.astype(np.float64), num_iter=num_iter, clip=True)
    restored = np.clip(restored.astype(np.float32), 0.0, 1.0)
    return restored, {"psf_size": psf_size, "psf_sigma": psf_sigma, "num_iter": num_iter}


def restore_unsharp_mask(
    image: np.ndarray, sigma: float = 1.2, amount: float = 0.8
) -> tuple[np.ndarray, dict]:
    """Unsharp masking to restore edge contrast after bilateral or median smoothing."""
    blurred = gaussian_filter(image.astype(np.float32), sigma=sigma, mode="reflect")
    restored = np.clip(image + amount * (image - blurred), 0.0, 1.0)
    return restored.astype(np.float32), {"usm_sigma": sigma, "usm_amount": amount}


def restore_wiener_motion(
    image: np.ndarray, psf_size: int = 5, psf_sigma: float = 1.2, balance: float = 0.08
) -> tuple[np.ndarray, dict]:
    """Regularized Wiener deconvolution for patient motion artifact suppression."""
    psf = gaussian_psf(size=psf_size, sigma=psf_sigma)
    restored = wiener(image.astype(np.float64), psf.astype(np.float64), balance=balance, clip=True)
    restored = np.clip(restored.astype(np.float32), 0.0, 1.0)
    return restored, {"psf_size": psf_size, "psf_sigma": psf_sigma, "wiener_balance": balance}


def run_one(
    src: Path,
    input_root: Path,
    output_root: Path,
    artifact_arg: str,
    psf_size: int,
    psf_sigma: float,
    rl_iter: int,
    usm_amount: float,
    wiener_balance: float,
) -> dict:
    artifact_type = infer_artifact_type(src) if artifact_arg == "auto" else artifact_arg
    if artifact_type is None:
        raise RuntimeError("Could not infer blur/motion type from path; pass --artifact-type.")

    image = load_grayscale(src)
    orig_lap_var = float(laplace(image).var())

    if artifact_type == "gaussian_blur":
        restored, details = restore_richardson_lucy(image, psf_size, psf_sigma, rl_iter)
        method = "Richardson_Lucy"
        subfolder = "gaussian_RichardsonLucy"
    elif artifact_type == "bilateral_blur":
        restored, details = restore_unsharp_mask(image, psf_sigma, usm_amount)
        method = "Unsharp_Mask"
        subfolder = "bilateral_UnsharpMask"
    elif artifact_type == "median_blur":
        restored, details = restore_unsharp_mask(image, psf_sigma, usm_amount)
        method = "Unsharp_Mask"
        subfolder = "median_UnsharpMask"
    elif artifact_type == "motion":
        restored, details = restore_wiener_motion(image, psf_size, psf_sigma, wiener_balance)
        method = "Wiener_Deconvolution"
        subfolder = "motion_Wiener"
    else:
        raise ValueError(f"Unknown artifact type: {artifact_type}")

    restored_lap_var = float(laplace(restored).var())

    relative = src.relative_to(input_root)
    out_path = (output_root / subfolder / relative).with_suffix(".png")
    compare_path = output_root / "comparisons" / relative.with_suffix(".png")
    save_grayscale(restored, out_path)

    comparison = np.concatenate([image, restored], axis=1)
    save_grayscale(comparison, compare_path)

    return {
        "source": str(relative),
        "artifact_type": artifact_type,
        "method": method,
        "output": str(out_path),
        "original_laplacian_var": orig_lap_var,
        "restored_laplacian_var": restored_lap_var,
        **details,
        "status": "ok",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Artifact-specific deblurring and motion restoration for 2D brain MRI datasets."
    )
    parser.add_argument("--input", required=True, help="Input dataset folder")
    parser.add_argument("--output", required=True, help="Output folder")
    parser.add_argument(
        "--artifact-type",
        choices=["auto", "gaussian_blur", "bilateral_blur", "median_blur", "motion"],
        default="auto",
    )
    parser.add_argument("--psf-size", type=int, default=5)
    parser.add_argument("--psf-sigma", type=float, default=1.2)
    parser.add_argument("--rl-iter", type=int, default=12)
    parser.add_argument("--usm-amount", type=float, default=0.8)
    parser.add_argument("--wiener-balance", type=float, default=0.08)
    parser.add_argument("--max-images", type=int, default=0, help="0 processes all images")
    args = parser.parse_args()

    input_root = Path(args.input).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()
    if not input_root.is_dir():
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
    report_path = output_root / "restoration_report.csv"
    rows = []

    print(f"Found {len(files)} images.")
    for index, src in enumerate(files, start=1):
        try:
            row = run_one(
                src, input_root, output_root, args.artifact_type,
                args.psf_size, args.psf_sigma, args.rl_iter,
                args.usm_amount, args.wiener_balance,
            )
            rows.append(row)
            if index % 100 == 0 or index == len(files):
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
