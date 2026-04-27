from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

EPS = 1e-6
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}
METHOD_NAMES = ('single_shot', 'multi_exposure')


def list_images(path: Path) -> list[Path]:
    return sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f'Failed to read image: {path}')
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    elif img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
    else:
        img = img.astype(np.float32)
        maxv = float(np.nanmax(img)) if img.size else 1.0
        if maxv > 1.0:
            img /= max(maxv, EPS)
    return np.clip(img, 0.0, 1.0)


def luminance(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img.astype(np.float32), cv2.COLOR_BGR2GRAY)


def sobel_mag(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def local_std(gray: np.ndarray, ksize: int = 9) -> np.ndarray:
    mean = cv2.blur(gray, (ksize, ksize))
    mean2 = cv2.blur(gray * gray, (ksize, ksize))
    return np.sqrt(np.clip(mean2 - mean * mean, 0.0, None))


def circular_diff_deg(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    diff = np.abs(h1 - h2)
    return np.minimum(diff, 180.0 - diff)


def entropy_proxy(gray: np.ndarray) -> float:
    hist = cv2.calcHist([(gray * 255).astype(np.uint8)], [0], None, [256], [0, 256]).ravel()
    prob = hist / max(float(hist.sum()), EPS)
    prob = prob[prob > 0]
    return float(-(prob * np.log2(prob)).sum())


def compute_metrics(reference: np.ndarray, image: np.ndarray) -> dict[str, float]:
    ref_gray = luminance(reference)
    gray = luminance(image)

    # Exposure / DR
    p01, p10, p50, p90, p99 = [float(np.percentile(gray, q)) for q in (1, 10, 50, 90, 99)]
    clipped = float(np.mean(gray >= 0.995))
    dark = float(np.mean(gray <= 0.01))
    eff_range = float(np.log2((p99 + EPS) / (p01 + EPS)))
    mean_luma = float(np.mean(gray))

    # Noise / shadows
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    residual = gray - blur
    flat_mask = local_std(gray, 9) < np.percentile(local_std(gray, 9), 35)
    shadow_mask = gray < np.percentile(gray, 20)
    noise_mask = flat_mask & shadow_mask
    if np.count_nonzero(noise_mask) < 32:
        noise_mask = shadow_mask
    noise_std = float(np.std(residual[noise_mask]))
    signal_mean = float(np.mean(gray[noise_mask])) if np.count_nonzero(noise_mask) else float(np.mean(gray))
    shadow_snr_db = float(20.0 * math.log10((signal_mean + EPS) / (noise_std + EPS)))

    ref_residual = luminance(reference) - cv2.GaussianBlur(luminance(reference), (0, 0), 1.0)
    ref_noise_std = float(np.std(ref_residual[noise_mask])) if np.count_nonzero(noise_mask) else float(np.std(ref_residual))
    noise_amp = float((noise_std + EPS) / (ref_noise_std + EPS))
    visual_noise = float(np.mean(np.abs(residual)))

    # Color stability
    hsv = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    ref_hsv = cv2.cvtColor((reference * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    valid_color = (ref_hsv[:, :, 1] > 20) & (ref_hsv[:, :, 2] > 20)
    if np.count_nonzero(valid_color) < 32:
        valid_color = np.ones_like(ref_gray, dtype=bool)
    hue_shift = float(np.mean(circular_diff_deg(hsv[:, :, 0], ref_hsv[:, :, 0])[valid_color]))
    sat_shift = float(np.mean(np.abs(hsv[:, :, 1] - ref_hsv[:, :, 1])[valid_color])) / 255.0
    luma_shift = float(np.mean(np.abs(gray - ref_gray)))
    color_consistency = float(1.0 / (1.0 + hue_shift / 10.0 + sat_shift * 3.0))

    # Detail / texture
    edge = sobel_mag(gray)
    ref_edge = sobel_mag(ref_gray)
    edge_energy = float(np.mean(edge))
    gradient_energy = float(np.mean(edge * edge))
    lcontrast = float(np.mean(local_std(gray, 9)))
    ent = entropy_proxy(gray)

    shadow_ref_mask = ref_gray < np.percentile(ref_gray, 20)
    highlight_ref_mask = ref_gray > np.percentile(ref_gray, 90)
    shadow_detail_gain = float((np.mean(edge[shadow_ref_mask]) + EPS) / (np.mean(ref_edge[shadow_ref_mask]) + EPS))
    highlight_detail_pres = float((np.mean(edge[highlight_ref_mask]) + EPS) / (np.mean(ref_edge[highlight_ref_mask]) + EPS))

    # Artifacts
    bright_edges = (ref_gray > np.percentile(ref_gray, 85)) & (ref_edge > np.percentile(ref_edge, 80))
    if np.count_nonzero(bright_edges) < 32:
        bright_edges = ref_edge > np.percentile(ref_edge, 90)
    halo_index = float(np.mean(np.abs(cv2.GaussianBlur(gray - ref_gray, (0, 0), 1.2)[bright_edges]))) if np.count_nonzero(bright_edges) else 0.0
    bright_rim = float(np.mean(np.maximum(edge - ref_edge, 0.0)[bright_edges])) if np.count_nonzero(bright_edges) else 0.0
    false_high_detail = float(np.mean(np.maximum(edge - ref_edge, 0.0)[highlight_ref_mask])) if np.count_nonzero(highlight_ref_mask) else 0.0
    shadow_overboost = float(np.mean(np.maximum(gray - ref_gray, 0.0)[shadow_ref_mask])) if np.count_nonzero(shadow_ref_mask) else 0.0

    return {
        'clipped_highlights_ratio': clipped,
        'dark_pixels_ratio': dark,
        'p01': p01,
        'p10': p10,
        'p50': p50,
        'p90': p90,
        'p99': p99,
        'effective_display_range': eff_range,
        'mean_luma': mean_luma,
        'noise_std': noise_std,
        'shadow_snr_db': shadow_snr_db,
        'noise_amplification_ratio': noise_amp,
        'visual_noise_proxy': visual_noise,
        'hue_shift_deg': hue_shift,
        'saturation_shift': sat_shift,
        'luma_shift': luma_shift,
        'color_consistency_score': color_consistency,
        'edge_energy': edge_energy,
        'gradient_energy': gradient_energy,
        'local_contrast': lcontrast,
        'entropy_proxy': ent,
        'shadow_detail_gain': shadow_detail_gain,
        'highlight_detail_preservation': highlight_detail_pres,
        'halo_index': halo_index,
        'bright_edge_score': bright_rim,
        'false_highlight_detail': false_high_detail,
        'shadow_overboost': shadow_overboost,
    }


@dataclass
class SceneBundle:
    scene: str
    reference: Path
    methods: dict[str, Path]


def detect_scene_bundles(root: Path, methods: Iterable[str]) -> list[SceneBundle]:
    bundles: list[SceneBundle] = []
    children = [p for p in root.iterdir() if p.is_dir()]

    # Structure A: root/scene/reference + root/scene/method
    for scene_dir in children:
        ref_candidates = []
        for name in ('reference', 'ref', 'input', 'original'):
            p = scene_dir / name
            if p.is_dir():
                imgs = list_images(p)
                if imgs:
                    ref_candidates.append(imgs[0])
            elif p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                ref_candidates.append(p)
        if ref_candidates:
            method_paths: dict[str, Path] = {}
            for method in methods:
                md = scene_dir / method
                if md.is_dir():
                    imgs = list_images(md)
                    if imgs:
                        method_paths[method] = imgs[0]
                elif md.is_file() and md.suffix.lower() in IMAGE_EXTS:
                    method_paths[method] = md
            if method_paths:
                bundles.append(SceneBundle(scene_dir.name, ref_candidates[0], method_paths))
    if bundles:
        return bundles

    # Structure B: root/reference, root/single_shot, root/multi_exposure with matching filenames
    ref_dir = None
    for name in ('reference', 'ref', 'input', 'original'):
        p = root / name
        if p.is_dir():
            ref_dir = p
            break
    if ref_dir is None:
        return []

    refs = {p.stem: p for p in list_images(ref_dir)}
    for stem, ref_path in refs.items():
        method_paths = {}
        for method in methods:
            md = root / method
            if not md.is_dir():
                continue
            for cand in list_images(md):
                if cand.stem == stem:
                    method_paths[method] = cand
                    break
        if method_paths:
            bundles.append(SceneBundle(stem, ref_path, method_paths))
    return bundles


def mean_dict(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def compare_methods(avg_by_method: dict[str, dict[str, float]]) -> dict[str, str]:
    higher_better = {
        'effective_display_range', 'shadow_snr_db', 'color_consistency_score',
        'edge_energy', 'gradient_energy', 'local_contrast', 'entropy_proxy',
        'highlight_detail_preservation'
    }
    lower_better = {
        'clipped_highlights_ratio', 'dark_pixels_ratio', 'noise_std', 'noise_amplification_ratio',
        'visual_noise_proxy', 'hue_shift_deg', 'saturation_shift', 'luma_shift',
        'halo_index', 'bright_edge_score', 'false_highlight_detail', 'shadow_overboost'
    }
    near_one_better = {'shadow_detail_gain'}

    methods = sorted(avg_by_method)
    if len(methods) < 2:
        return {}
    a, b = methods[:2]
    winners = {}
    for metric in avg_by_method[a].keys():
        va = avg_by_method[a][metric]
        vb = avg_by_method[b][metric]
        if metric in higher_better:
            winners[metric] = a if va > vb else b
        elif metric in lower_better:
            winners[metric] = a if va < vb else b
        elif metric in near_one_better:
            winners[metric] = a if abs(va - 1.0) < abs(vb - 1.0) else b
        else:
            winners[metric] = a if va > vb else b
    return winners


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_summary(avg_by_method: dict[str, dict[str, float]], winners: dict[str, str]) -> str:
    lines = ['# Сводка сравнения методов', '']
    groups = {
        'Экспозиция и динамический диапазон': [
            'clipped_highlights_ratio', 'dark_pixels_ratio', 'effective_display_range', 'mean_luma', 'p01', 'p50', 'p99'
        ],
        'Шум': ['noise_std', 'shadow_snr_db', 'noise_amplification_ratio', 'visual_noise_proxy'],
        'Цвет': ['hue_shift_deg', 'saturation_shift', 'luma_shift', 'color_consistency_score'],
        'Детализация': ['edge_energy', 'gradient_energy', 'local_contrast', 'entropy_proxy', 'shadow_detail_gain', 'highlight_detail_preservation'],
        'Артефакты': ['halo_index', 'bright_edge_score', 'false_highlight_detail', 'shadow_overboost'],
    }
    methods = sorted(avg_by_method)
    for group_name, metrics in groups.items():
        lines.append(f'## {group_name}')
        lines.append('')
        for metric in metrics:
            vals = ' | '.join(f'{m}: {avg_by_method[m][metric]:.6f}' for m in methods if metric in avg_by_method[m])
            winner = winners.get(metric, '-')
            lines.append(f'- **{metric}** — {vals}; лучший метод: **{winner}**')
        lines.append('')
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description='Compare reference, single_shot and multi_exposure quality metrics scene-by-scene.')
    parser.add_argument('--root', required=True, help='Root folder with scenes or method subfolders.')
    parser.add_argument('--methods', nargs='*', default=list(METHOD_NAMES), help='Methods to compare.')
    parser.add_argument('--output-dir', default='quality_compare_output', help='Where to store csv/json/md reports.')
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundles = detect_scene_bundles(root, args.methods)
    if not bundles:
        raise SystemExit('No scenes found. Expected either root/scene/reference + method folders, or root/reference + root/method folders with matching filenames.')

    per_scene_rows: list[dict[str, object]] = []
    by_method_rows: dict[str, list[dict[str, float]]] = {m: [] for m in args.methods}

    for bundle in bundles:
        ref = read_image(bundle.reference)
        for method, img_path in bundle.methods.items():
            img = read_image(img_path)
            metrics = compute_metrics(ref, img)
            by_method_rows[method].append(metrics)
            row = {'scene': bundle.scene, 'method': method, 'reference': str(bundle.reference), 'image': str(img_path)}
            row.update(metrics)
            per_scene_rows.append(row)

    avg_by_method = {m: mean_dict(rows) for m, rows in by_method_rows.items() if rows}
    winners = compare_methods(avg_by_method)

    write_csv(out_dir / 'per_scene_metrics.csv', per_scene_rows)
    write_csv(
        out_dir / 'average_metrics.csv',
        [{'method': m, **vals} for m, vals in avg_by_method.items()]
    )

    with open(out_dir / 'winners.json', 'w', encoding='utf-8') as f:
        json.dump(winners, f, ensure_ascii=False, indent=2)
    with open(out_dir / 'summary.md', 'w', encoding='utf-8') as f:
        f.write(build_summary(avg_by_method, winners))

    print(f'Processed scenes: {len(bundles)}')
    print(f'Reports saved to: {out_dir}')


if __name__ == '__main__':
    main()
