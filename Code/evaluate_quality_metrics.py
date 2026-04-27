
#!/usr/bin/env python3
"""Quality metrics for single-shot HDR-like image enhancement.

Supports:
1) evaluation of individual images against optional reference images;
2) evaluation of folder structures with method subfolders;
3) CSV export with objective quality metrics.

The metrics are chosen for HDR-like enhancement of endoscopic images:
- exposure / dynamic-range proxies
- noise metrics
- color stability metrics
- texture/detail metrics
- artifact metrics (halo / false highlight detail / shadow overboost)
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

EPS = 1e-8


@dataclass
class EvalConfig:
    clip_high: float = 0.98
    dark_low: float = 0.02
    near_clip_start: float = 0.84
    near_clip_end: float = 0.97
    deep_shadow_start: float = 0.01
    deep_shadow_end: float = 0.10
    strong_edge_percentile: float = 92.0
    low_texture_percentile: float = 35.0
    color_sat_threshold: float = 0.08


def imread_linear(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to read image: {path}")

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    elif image.dtype == np.uint16:
        image = image.astype(np.float32) / 65535.0
    else:
        image = image.astype(np.float32)
        if image.max() > 1.5:
            image = image / 255.0
    return np.clip(image, 0.0, 1.0)


def luminance(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image.astype(np.float32), cv2.COLOR_BGR2GRAY)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, EPS), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gradient_mag(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def lap_energy(gray: np.ndarray) -> np.ndarray:
    return np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))


def local_contrast_map(gray: np.ndarray) -> np.ndarray:
    mean = cv2.GaussianBlur(gray, (0, 0), 1.2)
    mean_sq = cv2.GaussianBlur(gray * gray, (0, 0), 1.2)
    var = np.clip(mean_sq - mean * mean, 0.0, None)
    return np.sqrt(var)


def entropy_proxy(gray: np.ndarray) -> float:
    g = np.clip((gray * 255.0).round(), 0, 255).astype(np.uint8)
    hist = cv2.calcHist([g], [0], None, [256], [0, 256]).reshape(-1)
    hist /= hist.sum() + EPS
    hist = hist[hist > 0]
    return float(-(hist * np.log2(hist)).sum())


def low_texture_mask(gray: np.ndarray, cfg: EvalConfig) -> np.ndarray:
    grad = gradient_mag(gray)
    thr = np.percentile(grad, cfg.low_texture_percentile)
    return grad <= thr


def estimate_noise_std(gray: np.ndarray, cfg: EvalConfig) -> float:
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    residual = gray - blur
    mask = low_texture_mask(gray, cfg)
    if np.count_nonzero(mask) < 32:
        return float(np.std(residual))
    return float(np.std(residual[mask]))


def estimate_shadow_snr_db(gray: np.ndarray, cfg: EvalConfig) -> float:
    shadow_mask = gray <= cfg.deep_shadow_end
    if np.count_nonzero(shadow_mask) < 32:
        shadow_mask = gray <= np.percentile(gray, 20)
    signal = float(np.mean(gray[shadow_mask])) if np.count_nonzero(shadow_mask) else float(np.mean(gray))
    noise = estimate_noise_std(gray, cfg)
    snr = signal / max(noise, EPS)
    return float(20.0 * math.log10(max(snr, EPS)))


def percentiles(gray: np.ndarray) -> dict[str, float]:
    qs = [1, 10, 50, 90, 99]
    return {f"p{q:02d}": float(np.percentile(gray, q)) for q in qs}


def color_metrics(image: np.ndarray, reference: np.ndarray | None, cfg: EvalConfig) -> dict[str, float]:
    hsv = cv2.cvtColor((image * 255.0).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0

    result = {
        "mean_saturation": float(np.mean(sat)),
        "mean_value": float(np.mean(val)),
    }

    if reference is None:
        result.update({
            "hue_shift": float("nan"),
            "saturation_shift": float("nan"),
            "luma_shift": float("nan"),
            "color_consistency_score": float("nan"),
        })
        return result

    ref_hsv = cv2.cvtColor((reference * 255.0).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    mask = (ref_hsv[:, :, 1] / 255.0 > cfg.color_sat_threshold) & (ref_hsv[:, :, 2] / 255.0 > 0.05)
    if np.count_nonzero(mask) < 32:
        mask = np.ones(reference.shape[:2], dtype=bool)

    hue_a = hsv[:, :, 0]
    hue_b = ref_hsv[:, :, 0]
    diff = np.abs(hue_a - hue_b)
    diff = np.minimum(diff, 180.0 - diff)

    sat_shift = np.abs(hsv[:, :, 1] - ref_hsv[:, :, 1]) / 255.0
    luma_shift = np.abs(luminance(image) - luminance(reference))

    hue_shift = float(np.mean(diff[mask]))
    sat_shift_val = float(np.mean(sat_shift[mask]))
    luma_shift_val = float(np.mean(luma_shift[mask]))
    consistency = float(math.exp(-(0.02 * hue_shift + 3.0 * sat_shift_val + 3.0 * luma_shift_val)))

    result.update({
        "hue_shift": hue_shift,
        "saturation_shift": sat_shift_val,
        "luma_shift": luma_shift_val,
        "color_consistency_score": consistency,
    })
    return result


def artifact_metrics(image: np.ndarray, reference: np.ndarray | None, cfg: EvalConfig) -> dict[str, float]:
    gray = luminance(image)
    grad = gradient_mag(gray)
    lap = lap_energy(gray)
    near_clip = smoothstep(cfg.near_clip_start, cfg.near_clip_end, gray)
    deep_shadow = 1.0 - smoothstep(cfg.deep_shadow_start, cfg.deep_shadow_end, gray)

    strong_edge_thr = np.percentile(grad, cfg.strong_edge_percentile)
    strong_edges = grad >= strong_edge_thr

    false_highlight_detail = float(np.mean(lap[near_clip > 0.5])) if np.count_nonzero(near_clip > 0.5) else 0.0
    shadow_overboost = float(np.mean(lap[deep_shadow > 0.5])) if np.count_nonzero(deep_shadow > 0.5) else 0.0

    if reference is None:
        return {
            "halo_index": float("nan"),
            "bright_edge_score": float("nan"),
            "false_highlight_detail": false_highlight_detail,
            "shadow_overboost": shadow_overboost,
        }

    ref_gray = luminance(reference)
    ref_grad = gradient_mag(ref_gray)
    ref_lap = lap_energy(ref_gray)
    ref_near_clip = smoothstep(cfg.near_clip_start, cfg.near_clip_end, ref_gray)
    ref_shadow = 1.0 - smoothstep(cfg.deep_shadow_start, cfg.deep_shadow_end, ref_gray)

    edge_mask = strong_edges | (ref_grad >= np.percentile(ref_grad, cfg.strong_edge_percentile))
    bright_edge_mask = edge_mask & ((gray > 0.65) | (ref_gray > 0.65))
    halo = np.maximum(grad - ref_grad, 0.0)
    halo_index = float(np.mean(halo[bright_edge_mask])) if np.count_nonzero(bright_edge_mask) else float(np.mean(halo))

    bright_edge_diff = np.maximum(lap - ref_lap, 0.0)
    bright_edge_score = float(np.mean(bright_edge_diff[bright_edge_mask])) if np.count_nonzero(bright_edge_mask) else float(np.mean(bright_edge_diff))

    nh_mask = (near_clip > 0.5) | (ref_near_clip > 0.5)
    ds_mask = (deep_shadow > 0.5) | (ref_shadow > 0.5)

    false_highlight_detail = float(np.mean(np.maximum(lap - ref_lap, 0.0)[nh_mask])) if np.count_nonzero(nh_mask) else 0.0
    shadow_overboost = float(np.mean(np.maximum(lap - ref_lap, 0.0)[ds_mask])) if np.count_nonzero(ds_mask) else 0.0

    return {
        "halo_index": halo_index,
        "bright_edge_score": bright_edge_score,
        "false_highlight_detail": false_highlight_detail,
        "shadow_overboost": shadow_overboost,
    }


def texture_metrics(image: np.ndarray, reference: np.ndarray | None, cfg: EvalConfig) -> dict[str, float]:
    gray = luminance(image)
    grad = gradient_mag(gray)
    lap = lap_energy(gray)
    local_contrast = local_contrast_map(gray)

    result = {
        "edge_energy": float(np.mean(lap)),
        "gradient_energy": float(np.mean(grad)),
        "local_contrast": float(np.mean(local_contrast)),
        "entropy_proxy": entropy_proxy(gray),
    }

    if reference is None:
        result.update({
            "shadow_detail_gain": float("nan"),
            "highlight_detail_preservation": float("nan"),
        })
        return result

    ref_gray = luminance(reference)
    ref_grad = gradient_mag(ref_gray)
    ref_local_contrast = local_contrast_map(ref_gray)

    shadow_mask = ref_gray <= cfg.deep_shadow_end
    if np.count_nonzero(shadow_mask) < 32:
        shadow_mask = ref_gray <= np.percentile(ref_gray, 20)

    highlight_mask = (ref_gray >= cfg.near_clip_start) & (ref_gray <= cfg.near_clip_end)
    if np.count_nonzero(highlight_mask) < 32:
        highlight_mask = ref_gray >= np.percentile(ref_gray, 80)

    shadow_gain = float(np.mean(grad[shadow_mask]) / max(np.mean(ref_grad[shadow_mask]), EPS))
    highlight_pres = float(np.mean(local_contrast[highlight_mask]) / max(np.mean(ref_local_contrast[highlight_mask]), EPS))

    result.update({
        "shadow_detail_gain": shadow_gain,
        "highlight_detail_preservation": highlight_pres,
    })
    return result


def exposure_metrics(image: np.ndarray, reference: np.ndarray | None, cfg: EvalConfig) -> dict[str, float]:
    gray = luminance(image)
    p = percentiles(gray)
    result = {
        "clipped_highlights_ratio": float(np.mean(gray >= cfg.clip_high)),
        "dark_pixels_ratio": float(np.mean(gray <= cfg.dark_low)),
        **p,
        "effective_display_range": float(p["p99"] - p["p01"]),
        "mean_luma": float(np.mean(gray)),
    }

    if reference is not None:
        ref_gray = luminance(reference)
        result["highlight_recovery_gain"] = float(np.mean(ref_gray >= cfg.clip_high) - np.mean(gray >= cfg.clip_high))
        result["shadow_recovery_gain"] = float(np.mean(ref_gray <= cfg.dark_low) - np.mean(gray <= cfg.dark_low))
    else:
        result["highlight_recovery_gain"] = float("nan")
        result["shadow_recovery_gain"] = float("nan")
    return result


def evaluate_image(image: np.ndarray, reference: np.ndarray | None, cfg: EvalConfig) -> dict[str, float]:
    metrics = {}
    metrics.update(exposure_metrics(image, reference, cfg))
    metrics.update(texture_metrics(image, reference, cfg))
    metrics.update({
        "noise_std": estimate_noise_std(luminance(image), cfg),
        "shadow_snr_db": estimate_shadow_snr_db(luminance(image), cfg),
    })
    if reference is None:
        metrics["noise_amplification_ratio"] = float("nan")
    else:
        ref_noise = estimate_noise_std(luminance(reference), cfg)
        metrics["noise_amplification_ratio"] = float(metrics["noise_std"] / max(ref_noise, EPS))
    blur = cv2.GaussianBlur(luminance(image), (0, 0), 1.0)
    residual = luminance(image) - blur
    metrics["visual_noise_proxy"] = float(np.mean(np.abs(residual)))
    metrics.update(color_metrics(image, reference, cfg))
    metrics.update(artifact_metrics(image, reference, cfg))
    return metrics


def find_image_files(folder: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    return sorted([p for p in folder.rglob("*") if p.suffix.lower() in exts])


def default_method_label(path: Path, root: Path) -> str:
    try:
        rel = path.relative_to(root)
        return rel.parts[0] if len(rel.parts) > 1 else path.stem
    except Exception:
        return path.parent.name or path.stem


def evaluate_pairs(pairs: Iterable[tuple[str, Path, Path | None]], output_csv: Path, cfg: EvalConfig) -> None:
    rows: list[dict[str, object]] = []
    for label, image_path, ref_path in pairs:
        image = imread_linear(image_path)
        reference = imread_linear(ref_path) if ref_path is not None and ref_path.exists() else None
        metrics = evaluate_image(image, reference, cfg)
        row: dict[str, object] = {
            "label": label,
            "image_path": str(image_path),
            "reference_path": str(ref_path) if ref_path else "",
        }
        row.update(metrics)
        rows.append(row)

    if not rows:
        raise ValueError("No images evaluated.")

    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_pairs_from_root(root: Path, reference_dir_name: str, methods: list[str] | None) -> list[tuple[str, Path, Path | None]]:
    pairs: list[tuple[str, Path, Path | None]] = []
    root = root.resolve()

    if methods is None:
        method_dirs = [p for p in root.iterdir() if p.is_dir() and p.name != reference_dir_name]
    else:
        method_dirs = [root / m for m in methods]

    reference_dir = root / reference_dir_name
    reference_map = {}
    if reference_dir.exists():
        for ref in find_image_files(reference_dir):
            reference_map[ref.name] = ref

    for method_dir in method_dirs:
        if not method_dir.exists() or not method_dir.is_dir():
            continue
        for image_path in find_image_files(method_dir):
            ref_path = reference_map.get(image_path.name)
            label = f"{method_dir.name}/{image_path.name}"
            pairs.append((label, image_path, ref_path))
    return pairs


def build_pairs_from_explicit(image_dir: Path, reference_dir: Path | None) -> list[tuple[str, Path, Path | None]]:
    images = find_image_files(image_dir)
    ref_map = {}
    if reference_dir and reference_dir.exists():
        ref_map = {p.name: p for p in find_image_files(reference_dir)}

    pairs = []
    for image_path in images:
        ref_path = ref_map.get(image_path.name)
        pairs.append((image_path.name, image_path, ref_path))
    return pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate HDR-like image quality metrics.")
    parser.add_argument("--root", type=Path, help="Root folder with method subfolders and optional reference subfolder.")
    parser.add_argument("--images", type=Path, help="Folder with images to evaluate.")
    parser.add_argument("--reference", type=Path, help="Folder with reference images matched by filename.")
    parser.add_argument("--reference-dir-name", default="reference", help="Reference subfolder name when using --root.")
    parser.add_argument("--methods", nargs="*", help="Specific method subfolders inside --root.")
    parser.add_argument("--output-csv", type=Path, default=Path("quality_metrics.csv"), help="Path to CSV output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = EvalConfig()

    if args.root is None and args.images is None:
        raise SystemExit("Use either --root or --images.")

    if args.root is not None:
        pairs = build_pairs_from_root(args.root, args.reference_dir_name, args.methods)
    else:
        pairs = build_pairs_from_explicit(args.images, args.reference)

    evaluate_pairs(pairs, args.output_csv, cfg)
    print(f"Saved metrics to {args.output_csv}")


if __name__ == "__main__":
    main()
