import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np


EPS = 1e-6


@dataclass
class FusionConfig:
    """Набор параметров алгоритма: single-shot, multi-exposure, fusion и визуализация."""
    bit_depth: int = 16
    pyramid_levels: int = 5
    bilateral_sigma_color: float = 0.08
    bilateral_sigma_space: float = 9.0
    structure_power: float = 0.65
    region_power: float = 0.75
    exposedness_power: float = 1.0
    hue_power: float = 0.55
    reliability_power: float = 1.2
    hue_sigma: float = 12.0
    hue_boost: float = 0.28
    manual_hue_centers: tuple[float, ...] = (5.0, 172.0)
    use_adaptive_hue: bool = True
    shadow_detail_damping: float = 0.95
    highlight_detail_boost: float = 1.02
    weight_bilateral_d: int = 7
    weight_bilateral_sigma_color: float = 0.08
    weight_bilateral_sigma_space: float = 10.0
    report_percentiles: tuple[int, ...] = (1, 10, 50, 90, 99)
    percentiles_for_curve: np.ndarray = field(
        default_factory=lambda: np.linspace(1, 99, 48, dtype=np.float32)
    )
    virtual_targets: tuple[float, ...] = (0.18, 0.46, 0.82)
    virtual_sigmoid_gain: float = 9.0
    clip_floor: float = 0.008
    clip_ceiling: float = 0.992
    shadow_noise_floor: float = 0.03
    guided_radius: int = 21
    guided_eps: float = 1e-3
    shadow_detail_boost: float = 0.34
    mid_detail_boost: float = 0.14
    multi_preferred_exposures: tuple[int, ...] = (2000, 4000)
    multi_exposure_caps: dict[int, float] = field(
        default_factory=lambda: {
            500: 0.18,
            1000: 0.28,
            2000: 1.0,
            4000: 1.0,
            8000: 0.40,
            16000: 0.25,
            32000: 0.12,
        }
    )
    multi_target_luma: float = 0.44
    multi_target_sigma: float = 0.16
    multi_consistency_sigma: float = 0.10
    multi_reference_luma_blend: float = 0.15
    multi_gain_floor: float = 0.78
    multi_gain_ceiling: float = 1.24
    multi_chroma_strength: float = 0.28
    use_ecc_alignment: bool = True
    ecc_motion: int = cv2.MOTION_AFFINE
    ecc_iterations: int = 70
    ecc_eps: float = 1e-5
    motion_blur_sigma: float = 1.4
    motion_intensity_sigma: float = 0.08
    motion_gradient_sigma: float = 0.10
    motion_threshold: float = 0.34
    motion_hardness: float = 8.0
    motion_reference_bias: float = 0.12
    single_local_gamma_strength: float = 0.28
    single_shadow_target_boost: float = 0.18
    single_highlight_target_compress: float = 0.20
    single_shadow_denoise_strength: float = 0.55
    single_detail_preservation: float = 0.22
    single_curve_smooth_sigma: float = 1.1
    single_near_clip_start: float = 0.84
    single_near_clip_end: float = 0.965
    single_highlight_detail_suppression: float = 0.85
    single_deep_shadow_start: float = 0.015
    single_deep_shadow_end: float = 0.10
    single_shadow_detail_damping: float = 0.60


def ensure_dir(path: str) -> None:
    """Создаёт директорию, если она ещё не существует."""
    os.makedirs(path, exist_ok=True)


def list_tiff_files(folder: str) -> list[str]:
    """Возвращает отсортированный список TIFF-файлов в указанной папке."""
    return sorted(
        [
            os.path.join(folder, name)
            for name in os.listdir(folder)
            if name.lower().endswith(".tiff")
        ]
    )


def exposure_key(path: str) -> tuple[int, str]:
    """Строит ключ сортировки для файлов экспозиций по имени файла."""
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    if stem == "ref":
        return (10**9, stem)
    try:
        return (int(stem), stem)
    except ValueError:
        return (10**9 - 1, stem)


def load_tiff_linear(path: str, bit_depth: int) -> np.ndarray:
    """Загружает TIFF и переводит его в нормализованное линейное представление [0, 1]."""
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to load image: {path}")
    image = image.astype(np.float32) / float((1 << bit_depth) - 1)
    return np.clip(image, 0.0, 1.0)


def luminance(image: np.ndarray) -> np.ndarray:
    """Вычисляет карту яркости изображения в градациях серого."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def auto_levels_count(shape: tuple[int, ...], requested: int) -> int:
    """Подбирает допустимое число уровней пирамиды по размеру изображения."""
    min_side = min(shape[:2])
    max_levels = max(1, int(math.floor(math.log2(min_side))) - 3)
    return max(1, min(requested, max_levels))


def build_gaussian_pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    """Строит гауссову пирамиду изображения для многоуровневой обработки."""
    pyramid = [image]
    current = image
    for _ in range(levels - 1):
        current = cv2.pyrDown(current)
        pyramid.append(current)
    return pyramid


def build_laplacian_pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    """Строит лапласову пирамиду изображения для fusion по уровням деталей."""
    gaussian = build_gaussian_pyramid(image, levels)
    laplacian = []
    for idx in range(levels - 1):
        size = (gaussian[idx].shape[1], gaussian[idx].shape[0])
        up = cv2.pyrUp(gaussian[idx + 1], dstsize=size)
        laplacian.append(gaussian[idx] - up)
    laplacian.append(gaussian[-1])
    return laplacian


def reconstruct_pyramid(pyramid: list[np.ndarray]) -> np.ndarray:
    """Восстанавливает изображение из лапласовой пирамиды."""
    current = pyramid[-1]
    for idx in range(len(pyramid) - 2, -1, -1):
        size = (pyramid[idx].shape[1], pyramid[idx].shape[0])
        current = cv2.pyrUp(current, dstsize=size) + pyramid[idx]
    return current


def bilateral_base(layer: np.ndarray, config: FusionConfig) -> np.ndarray:
    """Получает сглаженную базовую компоненту слоя билиатеральной фильтрацией."""
    return cv2.bilateralFilter(
        layer.astype(np.float32),
        0,
        config.bilateral_sigma_color,
        config.bilateral_sigma_space,
    )


def detail_layer(layer: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Выделяет детальную компоненту как отношение слоя к его базе."""
    return layer / np.maximum(base, EPS)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Плавно интерполирует значения между двумя порогами."""
    t = np.clip((x - edge0) / max(edge1 - edge0, EPS), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Выполняет guided filtering для сглаживания с сохранением границ."""
    kernel = (radius, radius)
    mean_g = cv2.boxFilter(guide, cv2.CV_32F, kernel, normalize=True)
    mean_s = cv2.boxFilter(src, cv2.CV_32F, kernel, normalize=True)
    corr_gg = cv2.boxFilter(guide * guide, cv2.CV_32F, kernel, normalize=True)
    if src.ndim == 2:
        corr_gs = cv2.boxFilter(guide * src, cv2.CV_32F, kernel, normalize=True)
    else:
        corr_gs = cv2.boxFilter(guide[:, :, None] * src, cv2.CV_32F, kernel, normalize=True)

    var_g = corr_gg - mean_g * mean_g
    if src.ndim == 2:
        cov_gs = corr_gs - mean_g * mean_s
        a = cov_gs / (var_g + eps)
        b = mean_s - a * mean_g
    else:
        cov_gs = corr_gs - mean_g[:, :, None] * mean_s
        a = cov_gs / (var_g[:, :, None] + eps)
        b = mean_s - a * mean_g[:, :, None]

    mean_a = cv2.boxFilter(a, cv2.CV_32F, kernel, normalize=True)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, kernel, normalize=True)
    if src.ndim == 2:
        return mean_a * guide + mean_b
    return mean_a * guide[:, :, None] + mean_b


def robust_blur(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Безопасно размывает изображение по Гауссу с учётом нулевого sigma."""
    sigma = max(float(sigma), 0.0)
    if sigma <= EPS:
        return gray.astype(np.float32)
    return cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)


def estimate_illumination_map(reference: np.ndarray, config: FusionConfig) -> np.ndarray:
    """Оценивает карту освещённости для decomposition на illumination и reflectance."""
    guide = luminance(reference).astype(np.float32)
    illum_seed = np.max(reference, axis=2).astype(np.float32)
    illum_seed = cv2.GaussianBlur(illum_seed, (0, 0), 1.0)
    illum = guided_filter(guide, illum_seed, config.guided_radius, config.guided_eps)
    illum = cv2.GaussianBlur(illum, (0, 0), 0.6)
    return np.clip(illum, EPS, 1.0)

def reflectance_from_illumination(reference: np.ndarray, illumination: np.ndarray) -> np.ndarray:
    """Восстанавливает reflectance как отношение изображения к illumination."""
    reflectance = reference / np.maximum(illumination[:, :, None], EPS)
    return np.clip(reflectance, 0.0, 3.0)


def gamma_for_target(illumination: np.ndarray, target_median: float) -> float:
    """Подбирает гамму, переводящую медиану illumination к целевому уровню."""
    med = float(np.percentile(illumination, 50))
    med = float(np.clip(med, 0.05, 0.95))
    target = float(np.clip(target_median, 0.08, 0.92))
    gamma = math.log(target) / math.log(med)
    return float(np.clip(gamma, 0.55, 1.85))


def gamma_for_virtual_role(illumination: np.ndarray, kind: str) -> float:
    """Выбирает базовую гамму для виртуальной highlight-, mid- или shadow-экспозиции."""
    med = float(np.clip(np.percentile(illumination, 50), 0.05, 0.95))
    if kind == "highlight":
        gamma = 1.18 + 0.55 * np.clip(med - 0.35, -0.2, 0.35)
        return float(np.clip(gamma, 1.15, 1.55))
    if kind == "shadow":
        gamma = 0.78 - 0.35 * np.clip(0.42 - med, -0.2, 0.25)
        return float(np.clip(gamma, 0.58, 0.88))
    return 1.0


def exposure_curve(illumination: np.ndarray, gamma: float, gain: float) -> np.ndarray:
    """Строит S-образную кривую экспозиционного преобразования illumination."""
    adapted = np.power(np.clip(illumination, 0.0, 1.0), gamma)
    sigmoid = 1.0 / (1.0 + np.exp(-gain * (adapted - 0.5)))
    sigmoid_min = 1.0 / (1.0 + math.exp(gain * 0.5))
    sigmoid_max = 1.0 / (1.0 + math.exp(-gain * 0.5))
    normalized = (sigmoid - sigmoid_min) / max(sigmoid_max - sigmoid_min, EPS)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def shadow_artifact_mask(gray: np.ndarray, config: FusionConfig) -> np.ndarray:
    """Оценивает надёжность тёмных областей с точки зрения шумового усиления."""
    confidence = smoothstep(config.shadow_noise_floor, 0.20, gray)
    return np.clip(confidence, 0.0, 1.0)


def highlight_artifact_mask(gray: np.ndarray, config: FusionConfig) -> np.ndarray:
    """Оценивает надёжность светлых областей около клиппинга."""
    confidence = 1.0 - smoothstep(0.84, config.clip_ceiling, gray)
    return np.clip(confidence, 0.0, 1.0)


def highlight_recoverability_mask(gray: np.ndarray, config: FusionConfig) -> np.ndarray:
    """Оценивает, насколько в bright-зонах ещё можно сохранить полезную структуру."""
    not_clipped = 1.0 - smoothstep(0.93, config.clip_ceiling, gray)
    edge = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    edge /= np.percentile(edge, 99) + EPS
    recoverability = np.clip(0.15 + 0.85 * (1.0 - not_clipped) * np.clip(edge, 0.0, 1.0), 0.0, 1.0)
    return recoverability.astype(np.float32)


def shadow_recoverability_mask(gray: np.ndarray, config: FusionConfig) -> np.ndarray:
    """Оценивает, насколько тени пригодны для безопасного усиления деталей."""
    usable = smoothstep(config.shadow_noise_floor, 0.18, gray)
    edge = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    edge /= np.percentile(edge, 99) + EPS
    recoverability = np.clip(0.25 + 0.75 * usable * (0.45 + 0.55 * np.clip(edge, 0.0, 1.0)), 0.0, 1.0)
    return recoverability.astype(np.float32)


def percentiles(values: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Вычисляет набор процентилей для массива значений."""
    return np.percentile(values.astype(np.float32), q.astype(np.float32)).astype(np.float32)


def fit_percentile_curve(source: np.ndarray, target: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Строит кусочно-заданную кривую отображения по процентилям source и target."""
    source_pts = percentiles(source, q)
    target_pts = percentiles(target, q)
    source_pts = np.concatenate(([0.0], source_pts, [1.0])).astype(np.float32)
    target_pts = np.concatenate(([0.0], target_pts, [1.0])).astype(np.float32)
    source_pts, unique_idx = np.unique(source_pts, return_index=True)
    target_pts = target_pts[unique_idx]
    target_pts = np.maximum.accumulate(target_pts)
    return source_pts, np.clip(target_pts, 0.0, 1.0)


def apply_piecewise_curve(layer: np.ndarray, source_pts: np.ndarray, target_pts: np.ndarray) -> np.ndarray:
    """Применяет кусочно-линейную кривую к слою или карте яркости."""
    mapped = np.interp(layer.flatten(), source_pts, target_pts)
    return mapped.reshape(layer.shape).astype(np.float32)


def heatmap(gray: np.ndarray) -> np.ndarray:
    """Преобразует одноканальную карту в цветную heatmap для визуализации."""
    data = gray.astype(np.float32)
    data -= data.min()
    data /= data.max() + EPS
    gray_u8 = np.clip(data * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(gray_u8, cv2.COLORMAP_TURBO)


def add_label(image: np.ndarray, text: str) -> np.ndarray:
    """Добавляет текстовую подпись поверх изображения для отладочных панелей."""
    canvas = image.copy()
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def resize_for_panel(image: np.ndarray, width: int) -> np.ndarray:
    """Масштабирует изображение до заданной ширины для компоновки в сетку."""
    scale = width / image.shape[1]
    height = max(1, int(round(image.shape[0] * scale)))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def save_grid(rows: list[list[np.ndarray]], output_path: str, width: int = 540) -> None:
    """Сохраняет набор изображений как общую таблицу визуальных результатов."""
    rendered = []
    for row in rows:
        prepared = [resize_for_panel(img, width) for img in row]
        row_height = max(img.shape[0] for img in prepared)
        padded = []
        for img in prepared:
            pad_h = row_height - img.shape[0]
            padded.append(
                cv2.copyMakeBorder(
                    img, 0, pad_h, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20)
                )
            )
        rendered.append(np.hstack(padded))
    max_w = max(row.shape[1] for row in rendered)
    normalized = []
    for row in rendered:
        pad_w = max_w - row.shape[1]
        normalized.append(
            cv2.copyMakeBorder(
                row, 0, 0, 0, pad_w, cv2.BORDER_CONSTANT, value=(20, 20, 20)
            )
        )
    cv2.imwrite(output_path, np.vstack(normalized))


def tone_map_for_display(image: np.ndarray, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """Тонально отображает линейное изображение в 8-битный формат для просмотра."""
    gray = luminance(image)
    if lo is None:
        lo = float(np.percentile(gray, 1))
    if hi is None:
        hi = float(np.percentile(gray, 99.5))
    if hi - lo < EPS:
        scaled = np.clip(image, 0.0, 1.0)
    else:
        scaled = np.clip((image - lo) / (hi - lo), 0.0, 1.0)
    mapped = np.power(scaled, 1.0 / 2.2)
    return np.clip(mapped * 255.0, 0, 255).astype(np.uint8)


def common_display_range(images: list[np.ndarray]) -> tuple[float, float]:
    """Подбирает общий диапазон отображения для совместного сравнения изображений."""
    grays = [luminance(image) for image in images]
    lo = float(min(np.percentile(gray, 1) for gray in grays))
    hi = float(max(np.percentile(gray, 99.5) for gray in grays))
    if hi - lo < EPS:
        hi = min(1.0, lo + 1.0)
    return lo, hi


def color_scale_by_luminance(image: np.ndarray, new_luma: np.ndarray) -> np.ndarray:
    """Меняет яркость изображения через масштабирование каналов по новой luminance."""
    current = luminance(image)
    scale = new_luma / np.maximum(current, EPS)
    scaled = image * scale[:, :, None]
    scaled = np.clip(scaled, 0.0, 1.0)
    return scaled


def merge_luminance_with_reference_chroma(
    reference: np.ndarray,
    fused_luma: np.ndarray,
    chroma_strength: float = 0.40,
    gain_floor: float = 0.82,
    gain_ceiling: float = 1.18,
) -> np.ndarray:
    """Объединяет новую яркость с более стабильной хромой опорного кадра."""
    ref_lab = cv2.cvtColor(np.clip(reference, 0.0, 1.0).astype(np.float32), cv2.COLOR_BGR2LAB)
    ref_l = ref_lab[:, :, 0] / 100.0
    ref_a = ref_lab[:, :, 1]
    ref_b = ref_lab[:, :, 2]

    fused_l = np.clip(fused_luma, 0.0, 1.0) * 100.0
    lab = np.empty_like(ref_lab)
    lab[:, :, 0] = fused_l
    gain = np.clip(np.clip(fused_luma, 0.0, 1.0) / np.clip(ref_l, 0.05, 1.0), gain_floor, gain_ceiling)
    chroma_scale = 1.0 / (1.0 + 1.35 * np.abs(np.log(np.maximum(gain, EPS))))
    lab[:, :, 1] = ref_a * chroma_scale
    lab[:, :, 2] = ref_b * chroma_scale

    merged = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    merged = np.clip(merged, 0.0, 1.0)

    stabilized = np.clip(reference * gain[:, :, None], 0.0, 1.0)
    return np.clip((1.0 - chroma_strength) * merged + chroma_strength * stabilized, 0.0, 1.0)


def robust_mean_luma(image: np.ndarray) -> float:
    """Оценивает устойчивый средний уровень яркости по медиане."""
    gray = luminance(image)
    return float(np.percentile(gray, 50))


def parse_exposure_label(label: str) -> int:
    """Пытается извлечь числовое значение экспозиции из текстовой метки."""
    try:
        return int(label)
    except ValueError:
        return 0


def adaptive_fallback_curve(base: np.ndarray, kind: str, config: FusionConfig) -> np.ndarray:
    """Строит запасную тональную кривую, если более точная адаптация недоступна."""
    if kind == "highlight":
        target = np.power(base, 1.35)
        return np.clip(target, 0.0, 1.0)
    if kind == "shadow":
        target = 1.0 - np.power(1.0 - np.clip(base, 0.0, 1.0), 1.7)
        return np.clip(target, 0.0, 1.0)
    mid = np.power(np.clip(base, 0.0, 1.0), 0.92)
    return np.clip(mid, 0.0, 1.0)


def build_virtual_target_curve(illumination: np.ndarray, gray_ref: np.ndarray, kind: str, config: FusionConfig) -> tuple[np.ndarray, np.ndarray]:
    """Формирует целевую кривую яркости для виртуальной экспозиции выбранной роли."""
    source_pts = np.concatenate(([0.0], config.percentiles_for_curve, [100.0])).astype(np.float32)
    source_vals = np.concatenate((
        [0.0],
        np.percentile(illumination, config.percentiles_for_curve).astype(np.float32),
        [1.0],
    )).astype(np.float32)
    source_vals, unique_idx = np.unique(source_vals, return_index=True)

    if kind == "highlight":
        base = np.clip(np.power(source_vals, 1.28), 0.0, 1.0)
        rolloff = 1.0 - config.single_highlight_target_compress * smoothstep(0.72, 1.0, base)
        target_vals = np.clip(base * rolloff, 0.0, 1.0)
    elif kind == "shadow":
        base = 1.0 - np.power(1.0 - np.clip(source_vals, 0.0, 1.0), 1.55)
        boost = config.single_shadow_target_boost * (1.0 - source_vals)
        target_vals = np.clip(base + boost, 0.0, 1.0)
    else:
        base = np.clip(source_vals, 0.0, 1.0)
        target_vals = np.clip(0.08 * np.power(base, 0.78) + 0.92 * base, 0.0, 1.0)

    gray_mid = float(np.percentile(gray_ref, 50))
    illum_mid = float(np.percentile(illumination, 50))
    if kind == "shadow" and gray_mid < 0.35:
        target_vals = np.clip(target_vals + 0.05 * (0.35 - gray_mid), 0.0, 1.0)
    if kind == "highlight" and illum_mid > 0.60:
        target_vals = np.clip(target_vals - 0.06 * (illum_mid - 0.60), 0.0, 1.0)

    target_vals = cv2.GaussianBlur(target_vals[None, :], (0, 0), config.single_curve_smooth_sigma).reshape(-1)
    target_vals = np.maximum.accumulate(target_vals).astype(np.float32)
    target_vals = np.clip(target_vals, 0.0, 1.0)
    target_vals = target_vals[unique_idx]
    target_vals = np.maximum.accumulate(target_vals)
    return source_vals.astype(np.float32), target_vals.astype(np.float32)


def local_gamma_map(illumination: np.ndarray, kind: str, config: FusionConfig) -> np.ndarray:
    """Строит пространственно-зависимую карту гаммы для локальной коррекции освещённости."""
    base_gamma = gamma_for_virtual_role(illumination, kind)
    smooth = robust_blur(illumination, 3.0)
    if kind == "shadow":
        offset = -config.single_local_gamma_strength * (0.5 - smooth)
        gamma_map = base_gamma + offset
        return np.clip(gamma_map, 0.55, 0.95).astype(np.float32)
    if kind == "highlight":
        offset = config.single_local_gamma_strength * (smooth - 0.5)
        gamma_map = base_gamma + offset
        return np.clip(gamma_map, 1.05, 1.65).astype(np.float32)
    offset = 0.5 * config.single_local_gamma_strength * (smooth - 0.5)
    gamma_map = base_gamma + offset
    return np.clip(gamma_map, 0.85, 1.15).astype(np.float32)


def apply_local_exposure_model(illumination: np.ndarray, kind: str, config: FusionConfig) -> tuple[np.ndarray, float]:
    """Применяет локальную гамма-модель к illumination и возвращает среднюю гамму."""
    gamma_map = local_gamma_map(illumination, kind, config)
    locally_mapped = np.power(np.clip(illumination, 0.0, 1.0), gamma_map)
    return np.clip(locally_mapped, 0.0, 1.0), float(np.mean(gamma_map))


def build_virtual_exposure(
    reference: np.ndarray,
    illumination: np.ndarray,
    reflectance: np.ndarray,
    target_level: float,
    kind: str,
    config: FusionConfig,
) -> tuple[np.ndarray, float, tuple[np.ndarray, np.ndarray]]:
    """Синтезирует одну виртуальную экспозицию из single-shot кадра с контролем артефактов."""
    del target_level
    gamma = gamma_for_virtual_role(illumination, kind)
    mapped_illum = exposure_curve(illumination, gamma, config.virtual_sigmoid_gain)

    gray_ref = luminance(reference).astype(np.float32)
    detail_ratio = np.clip(gray_ref / np.maximum(illumination, EPS), 0.75, 1.35)
    shadow_rec = shadow_recoverability_mask(gray_ref, config)
    highlight_rec = highlight_recoverability_mask(gray_ref, config)
    shadow_boost_mask = 1.0 - smoothstep(0.10, 0.45, gray_ref)
    near_clip_mask = smoothstep(config.single_near_clip_start, config.single_near_clip_end, gray_ref)
    deep_shadow_mask = 1.0 - smoothstep(config.single_deep_shadow_start, config.single_deep_shadow_end, gray_ref)

    if kind == "highlight":
        confidence = highlight_artifact_mask(gray_ref, config)
        recoverability = 0.35 + 0.65 * highlight_rec
        mapped_illum = illumination * (1.0 - confidence) + mapped_illum * confidence
        mapped_illum = mapped_illum * recoverability + illumination * (1.0 - recoverability)
        detail_gain = np.power(detail_ratio, 0.02)
        detail_pullback = config.single_highlight_detail_suppression * near_clip_mask * (1.0 - highlight_rec)
        detail_gain = 1.0 + (detail_gain - 1.0) * (1.0 - detail_pullback)
    elif kind == "shadow":
        confidence = shadow_artifact_mask(gray_ref, config)
        recoverability = 0.55 + 0.45 * shadow_rec
        mapped_illum = illumination * (1.0 - confidence) + mapped_illum * confidence
        mapped_illum = mapped_illum * recoverability + illumination * (1.0 - recoverability)
        detail_gain = np.power(detail_ratio, config.shadow_detail_boost * shadow_boost_mask * shadow_rec)
        shadow_pullback = config.single_shadow_detail_damping * deep_shadow_mask * (1.0 - shadow_rec)
        detail_gain = 1.0 + (detail_gain - 1.0) * (1.0 - shadow_pullback)
    else:
        detail_gain = np.power(
            detail_ratio,
            config.mid_detail_boost * (0.5 + 0.5 * shadow_boost_mask),
        )

    mapped_illum = np.clip(mapped_illum * detail_gain, 0.0, 1.0)
    result = reflectance * mapped_illum[:, :, None]
    result = np.clip(result, 0.0, 1.0)

    if kind == "shadow":
        gray = luminance(result)
        noisy_mask = (1.0 - shadow_rec) * (1.0 - shadow_artifact_mask(gray, config))
        noisy_mask = np.clip(noisy_mask * (0.35 + 0.65 * deep_shadow_mask), 0.0, 1.0)
        denoise_strength = 0.45 * config.single_shadow_denoise_strength
        denoised = guided_filter(gray, result.astype(np.float32), 7, 8e-4)
        result = result * (1.0 - denoise_strength * noisy_mask[:, :, None]) + denoised * (denoise_strength * noisy_mask[:, :, None])
    elif kind == "highlight":
        gray = luminance(result)
        safe_high = highlight_artifact_mask(gray, config) * highlight_rec
        compressed = color_scale_by_luminance(result, np.minimum(gray, 0.97))
        result = compressed * (1.0 - safe_high[:, :, None]) + result * safe_high[:, :, None]
    else:
        base_gray = luminance(result)
        result = color_scale_by_luminance(
            result,
            np.clip(base_gray * np.power(detail_ratio, 0.04), 0.0, 1.0),
        )

    source_pts = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    curve = exposure_curve(source_pts, gamma, config.virtual_sigmoid_gain)
    return np.clip(result, 0.0, 1.0), gamma, (source_pts, curve)

def synthesize_single_shot_exposures(
    reference: np.ndarray,
    config: FusionConfig,
    bracketed_images: list[np.ndarray] | None = None,
    bracketed_labels: list[str] | None = None,
) -> tuple[list[np.ndarray], list[str], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Генерирует набор виртуальных экспозиций для single-shot ветки."""
    del bracketed_images, bracketed_labels
    illumination = estimate_illumination_map(reference, config)
    reflectance = reflectance_from_illumination(reference, illumination)

    highlight, gamma_h, curve_h = build_virtual_exposure(
        reference, illumination, reflectance, config.virtual_targets[0], "highlight", config
    )
    mid, gamma_m, curve_m = build_virtual_exposure(
        reference, illumination, reflectance, config.virtual_targets[1], "mid", config
    )
    shadow, gamma_s, curve_s = build_virtual_exposure(
        reference, illumination, reflectance, config.virtual_targets[2], "shadow", config
    )

    curves = {
        "highlight": curve_h,
        "mid": curve_m,
        "shadow": curve_s,
    }
    labels = [
        f"virtual highlight gamma~{gamma_h:.2f}",
        f"virtual mid gamma~{gamma_m:.2f}",
        f"virtual shadow gamma~{gamma_s:.2f}",
    ]
    return [highlight, mid, shadow], labels, curves


def adaptive_hue_centers(reference: np.ndarray, config: FusionConfig) -> list[float]:
    """Выбирает оттенки, которым стоит дать дополнительный вес при fusion."""
    hsv = cv2.cvtColor((np.clip(reference, 0.0, 1.0) * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    mask = (sat > 0.18) & (val > 0.12) & (val < 0.92)
    centers = list(config.manual_hue_centers)
    if config.use_adaptive_hue and np.count_nonzero(mask) > 5000:
        hist, _ = np.histogram(hue[mask], bins=180, range=(0, 180), weights=sat[mask] * val[mask])
        center = float(np.argmax(hist))
        centers.append(center)
    return centers


def circular_hue_distance(hue: np.ndarray, center: float) -> np.ndarray:
    """Считает циклическое расстояние между оттенками на круговой шкале hue."""
    diff = np.abs(hue - center)
    return np.minimum(diff, 180.0 - diff)


def hue_interest_map(image: np.ndarray, hue_centers: list[float], config: FusionConfig) -> np.ndarray:
    """Строит карту цветовой значимости вокруг выбранных центров оттенка."""
    hsv = cv2.cvtColor((np.clip(image, 0.0, 1.0) * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    if not hue_centers:
        return np.ones_like(sat, dtype=np.float32)
    similarity = np.zeros_like(sat, dtype=np.float32)
    for center in hue_centers:
        dist = circular_hue_distance(hue, center)
        similarity = np.maximum(similarity, np.exp(-0.5 * (dist / config.hue_sigma) ** 2))
    return 1.0 + config.hue_boost * similarity * sat * np.sqrt(val)


def region_center_from_rank(rank: float) -> float:
    """Возвращает целевой центр яркости для region-веса по рангу экспозиции."""
    return float(0.84 - 0.64 * rank)


def exposedness_center_from_rank(rank: float) -> float:
    """Возвращает целевой центр exposedness-веса по рангу экспозиции."""
    return float(0.72 - 0.34 * rank)


def gaussian_membership(layer: np.ndarray, center: float, sigma: float) -> np.ndarray:
    """Вычисляет гауссову принадлежность значений к заданному центру."""
    return np.exp(-0.5 * ((layer - center) / sigma) ** 2).astype(np.float32)


def structure_map(image: np.ndarray) -> np.ndarray:
    """Оценивает локальную структуру по лапласиану и локальному контрасту."""
    gray = luminance(image)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    mean = cv2.GaussianBlur(gray, (0, 0), 1.2)
    mean_sq = cv2.GaussianBlur(gray * gray, (0, 0), 1.2)
    local_std = np.sqrt(np.clip(mean_sq - mean * mean, 0.0, None))
    struct = 0.6 * lap + 0.4 * local_std
    struct /= np.percentile(struct, 99) + EPS
    return np.clip(struct, 0.0, 1.0)


def saturation_map(image: np.ndarray) -> np.ndarray:
    """Оценивает насыщенность цвета как разброс по каналам RGB/BGR."""
    sat = np.std(image.astype(np.float32), axis=2)
    sat /= np.percentile(sat, 99) + EPS
    return np.clip(sat, 0.0, 1.0)


def noise_penalty(gray: np.ndarray) -> np.ndarray:
    """Формирует штраф для шумных областей по высокочастотному остатку."""
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.1)
    residual = np.abs(gray - blurred)
    residual /= np.percentile(residual, 99) + EPS
    return np.clip(1.0 - residual, 0.0, 1.0).astype(np.float32)


def reliability_map(
    image: np.ndarray,
    reference: np.ndarray,
    rank: float,
    is_multi: bool,
    config: FusionConfig,
) -> np.ndarray:
    """Строит карту надёжности пикселей для fusion с учётом роли кадра."""
    gray = luminance(image)
    ref_gray = luminance(reference)
    shadow_conf = shadow_artifact_mask(gray, config)
    highlight_conf = highlight_artifact_mask(gray, config)

    if is_multi:
        reliability = shadow_conf * highlight_conf
    else:
        shadow_pref = np.clip(rank, 0.0, 1.0)
        highlight_pref = np.clip(1.0 - rank, 0.0, 1.0)
        reliability = ((1.0 - shadow_pref) + shadow_pref * shadow_conf) * ((1.0 - highlight_pref) + highlight_pref * highlight_conf)

    ref_safe = shadow_artifact_mask(ref_gray, config) * highlight_artifact_mask(ref_gray, config)
    reliability *= 0.7 + 0.3 * ref_safe

    if is_multi:
        mask = (gray > 0.03) & (gray < 0.97) & (ref_gray > 0.03) & (ref_gray < 0.97)
        if np.count_nonzero(mask) > 5000:
            scale = np.median(ref_gray[mask] / np.maximum(gray[mask], EPS))
        else:
            scale = 1.0
        compensated = np.clip(gray * scale, 0.0, 1.0)
        grad_x = cv2.Sobel(compensated, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(compensated, cv2.CV_32F, 0, 1, ksize=3)
        ref_grad_x = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
        ref_grad_y = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(grad_x * grad_x + grad_y * grad_y)
        ref_grad = np.sqrt(ref_grad_x * ref_grad_x + ref_grad_y * ref_grad_y)
        photometric = np.exp(-np.abs(compensated - ref_gray) / 0.12)
        structural = np.exp(-np.abs(grad - ref_grad) / 0.10)
        reliability *= 0.35 + 0.65 * photometric * structural
        reliability *= 0.55 + 0.45 * noise_penalty(gray)

    reliability = cv2.GaussianBlur(reliability.astype(np.float32), (0, 0), 1.0)
    return np.clip(reliability, 0.0, 1.0)


def compute_motion_mask(reference: np.ndarray, image: np.ndarray, config: FusionConfig) -> np.ndarray:
    """Оценивает возможное несовпадение кадров и локальное движение для multi-exposure."""
    ref_gray = robust_blur(luminance(reference), config.motion_blur_sigma)
    img_gray = robust_blur(luminance(image), config.motion_blur_sigma)

    valid_ref = shadow_artifact_mask(ref_gray, config) * highlight_artifact_mask(ref_gray, config)
    valid_img = shadow_artifact_mask(img_gray, config) * highlight_artifact_mask(img_gray, config)
    valid = valid_ref * valid_img

    intensity_residual = np.abs(ref_gray - img_gray)
    gx_ref = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_ref = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
    gx_img = cv2.Sobel(img_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_img = cv2.Sobel(img_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_residual = np.sqrt((gx_ref - gx_img) ** 2 + (gy_ref - gy_img) ** 2)
    grad_residual /= np.percentile(grad_residual, 99) + EPS

    motion_score = (
        0.55 * (1.0 - np.exp(-intensity_residual / config.motion_intensity_sigma))
        + 0.45 * (1.0 - np.exp(-grad_residual / config.motion_gradient_sigma))
    )
    motion_score *= valid
    local_median = cv2.medianBlur(np.clip(motion_score * 255.0, 0, 255).astype(np.uint8), 5).astype(np.float32) / 255.0
    return np.clip(local_median, 0.0, 1.0)


def adaptive_exposure_prior(image: np.ndarray, label: str, reference: np.ndarray, config: FusionConfig) -> np.ndarray:
    """Задаёт априорный вес реальной экспозиции в multi-exposure ветке."""
    gray = luminance(image)
    ref_gray = luminance(reference)
    exposure_value = parse_exposure_label(label)
    base_cap = float(config.multi_exposure_caps.get(exposure_value, 0.25))
    preferred = 1.0 if exposure_value in config.multi_preferred_exposures else 0.72

    usable = shadow_artifact_mask(gray, config) * highlight_artifact_mask(gray, config)
    overlap = np.exp(-np.abs(gray - ref_gray) / 0.18).astype(np.float32)
    clipping = (1.0 - highlight_artifact_mask(gray, config)) + (1.0 - shadow_artifact_mask(gray, config))
    clipping = np.clip(clipping, 0.0, 1.0)
    prior = preferred * base_cap * (0.25 + 0.75 * usable) * (0.35 + 0.65 * overlap) * (1.0 - 0.55 * clipping)
    return np.clip(prior, 0.05, 1.0).astype(np.float32)


def compute_weight_map(
    image: np.ndarray,
    reference: np.ndarray,
    rank: float,
    hue_centers: list[float],
    config: FusionConfig,
    is_multi: bool,
) -> dict[str, np.ndarray]:
    """Собирает итоговую карту весов для single-shot fusion из нескольких критериев."""
    gray = luminance(image)
    ref_gray = luminance(reference)

    struct = structure_map(image)
    region = gaussian_membership(ref_gray, region_center_from_rank(rank), 0.28)
    exposedness = gaussian_membership(gray, exposedness_center_from_rank(rank), 0.25)
    hue = hue_interest_map(image, hue_centers, config)
    reliability = reliability_map(image, reference, rank, is_multi, config)

    combined = (
        0.28 * np.power(struct + EPS, config.structure_power)
        + 0.22 * np.power(region + EPS, config.region_power)
        + 0.24 * np.power(exposedness + EPS, config.exposedness_power)
        + 0.10 * np.power(hue + EPS, config.hue_power)
        + 0.16 * np.power(reliability + EPS, config.reliability_power)
    )
    combined *= reliability

    return {
        "structure": struct,
        "region": region,
        "exposedness": exposedness,
        "hue": hue,
        "reliability": reliability,
        "combined": combined.astype(np.float32),
    }

def compute_multi_weight_map(
    image: np.ndarray,
    reference: np.ndarray,
    label: str,
    hue_centers: list[float],
    config: FusionConfig,
) -> dict[str, np.ndarray]:
    """Собирает итоговую карту весов для multi-exposure fusion."""
    gray = luminance(image)
    struct = structure_map(image)
    exposedness = gaussian_membership(gray, 0.48, 0.24)
    saturation = saturation_map(image)
    region = np.clip(0.55 * saturation + 0.45 * struct, 0.0, 1.0)
    hue = hue_interest_map(image, hue_centers, config)
    reliability = reliability_map(image, reference, 0.5, True, config)
    role_prior = adaptive_exposure_prior(image, label, reference, config)

    combined = (
        0.30 * np.power(struct + EPS, 0.78)
        + 0.28 * np.power(exposedness + EPS, 0.98)
        + 0.14 * np.power(region + EPS, 0.58)
        + 0.08 * np.power(hue + EPS, 0.38)
        + 0.20 * np.power(reliability + EPS, 1.08)
    )
    combined *= np.power(role_prior + EPS, 0.70) * (0.75 + 0.25 * reliability)

    return {
        "structure": struct,
        "region": region,
        "saturation": saturation,
        "exposedness": exposedness,
        "hue": hue,
        "reliability": reliability,
        "role_prior": role_prior,
        "combined": np.clip(combined, 0.0, None).astype(np.float32),
    }


def compute_multi_selector_maps(
    images: list[np.ndarray],
    labels: list[str],
    reference: np.ndarray,
    config: FusionConfig,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Строит диагностические карты выбора вкладов для multi-exposure изображений."""
    gray_stack = np.stack([luminance(image) for image in images], axis=0).astype(np.float32)
    stack_median = np.median(gray_stack, axis=0)
    ref_gray = luminance(reference)
    selectors: list[np.ndarray] = []
    motions: list[np.ndarray] = []

    for image, gray, label in zip(images, gray_stack, labels):
        exposure_value = parse_exposure_label(label)
        well_toned = np.exp(-0.5 * ((gray - config.multi_target_luma) / config.multi_target_sigma) ** 2).astype(np.float32)
        not_dark = smoothstep(0.025, 0.12, gray)
        not_blowout = 1.0 - smoothstep(0.76, 0.95, gray)
        consistency = np.exp(-np.abs(gray - stack_median) / config.multi_consistency_sigma).astype(np.float32)

        if exposure_value in config.multi_preferred_exposures:
            prior = 0.95
        else:
            prior = 0.88 * float(config.multi_exposure_caps.get(exposure_value, 0.25)) + 0.12

        bright_deviation = np.maximum(gray - ref_gray, 0.0)
        anti_ghost = np.exp(-bright_deviation / 0.10).astype(np.float32)
        motion_mask = compute_motion_mask(reference, image, config)
        motions.append(motion_mask)

        motion_keep = 1.0 - smoothstep(config.motion_threshold, 1.0, motion_mask)
        selector = well_toned * not_dark * not_blowout * consistency * anti_ghost * motion_keep
        selector = 0.15 + 0.85 * selector
        selector *= prior
        selectors.append(np.clip(selector, 0.0, 1.0))

    return selectors, motions


def compute_single_selector_maps(
    images: list[np.ndarray],
    reference: np.ndarray,
    config: FusionConfig,
) -> list[np.ndarray]:
    """Строит диагностические карты выбора вкладов для single-shot виртуальных экспозиций."""
    gray_stack = np.stack([luminance(image) for image in images], axis=0).astype(np.float32)
    stack_median = np.median(gray_stack, axis=0)
    local_median = cv2.GaussianBlur(stack_median, (0, 0), 1.4)
    ref_gray = luminance(reference).astype(np.float32)
    shadow_rec = shadow_recoverability_mask(ref_gray, config)
    highlight_rec = highlight_recoverability_mask(ref_gray, config)
    selectors: list[np.ndarray] = []

    target_centers = (0.24, 0.46, 0.72)
    target_sigmas = (0.18, 0.16, 0.18)
    for idx, gray in enumerate(gray_stack):
        target_fit = np.exp(-0.5 * ((gray - target_centers[idx]) / target_sigmas[idx]) ** 2).astype(np.float32)
        local_consistency = np.exp(-np.abs(gray - local_median) / 0.12).astype(np.float32)
        stack_consistency = np.exp(-np.abs(gray - stack_median) / 0.18).astype(np.float32)
        neighbor_consistency = np.exp(
            -np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.0)) / 0.10
        ).astype(np.float32)
        detail_keep = np.clip(structure_map(images[idx]), 0.15, 1.0)
        selector = target_fit * local_consistency * stack_consistency * neighbor_consistency
        selector *= 0.65 + 0.35 * detail_keep

        if idx == 0:
            selector *= 0.88 + 0.12 * highlight_rec
        elif idx == 2:
            selector *= 0.82 + 0.18 * shadow_rec
        else:
            selector *= 0.92 + 0.08 * (0.5 * (highlight_rec + shadow_rec))

        selectors.append(np.clip(selector, 0.0, 1.0))
    return selectors

def smooth_weight(weight: np.ndarray, config: FusionConfig) -> np.ndarray:
    """Сглаживает карту весов перед нормализацией и пирамидальным fusion."""
    filtered = cv2.bilateralFilter(
        weight.astype(np.float32),
        config.weight_bilateral_d,
        config.weight_bilateral_sigma_color,
        config.weight_bilateral_sigma_space,
    )
    filtered = cv2.GaussianBlur(filtered, (0, 0), 1.6)
    median = cv2.medianBlur(np.clip(filtered * 255.0, 0, 255).astype(np.uint8), 7)
    cleaned = cv2.morphologyEx(median, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cleaned.astype(np.float32) / 255.0


def normalize_weight_stack(weights: list[np.ndarray]) -> np.ndarray:
    """Нормализует стек весовых карт так, чтобы их сумма была равна единице."""
    stack = np.stack(weights, axis=0).astype(np.float32)
    stack /= np.sum(stack, axis=0, keepdims=True) + EPS
    return stack


def align_to_reference(reference: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Грубо выравнивает изображение относительно опорного кадра."""
    ref_gray = np.power(np.clip(luminance(reference), 0.0, 1.0), 0.4).astype(np.float32)
    img_gray = np.power(np.clip(luminance(image), 0.0, 1.0), 0.4).astype(np.float32)
    shift, _ = cv2.phaseCorrelate(ref_gray, img_gray)
    matrix = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    aligned = cv2.warpAffine(
        image,
        matrix,
        (image.shape[1], image.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    return np.clip(aligned, 0.0, 1.0)


def refine_alignment_ecc(reference: np.ndarray, image: np.ndarray, config: FusionConfig) -> np.ndarray:
    """Уточняет выравнивание через ECC-оптимизацию преобразования."""
    if not config.use_ecc_alignment:
        return align_to_reference(reference, image)

    ref_gray = np.clip(luminance(reference), 0.0, 1.0).astype(np.float32)
    img_gray = np.clip(luminance(image), 0.0, 1.0).astype(np.float32)
    ref_pre = np.power(ref_gray, 0.5)
    img_pre = np.power(img_gray, 0.5)

    valid_ref = (ref_gray > 0.02) & (ref_gray < 0.98)
    valid_img = (img_gray > 0.02) & (img_gray < 0.98)
    mask = (valid_ref & valid_img).astype(np.uint8) * 255

    if config.ecc_motion == cv2.MOTION_HOMOGRAPHY:
        warp = np.eye(3, dtype=np.float32)
    else:
        warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, config.ecc_iterations, config.ecc_eps)

    try:
        _, warp = cv2.findTransformECC(ref_pre, img_pre, warp, config.ecc_motion, criteria, mask, 1)
        if config.ecc_motion == cv2.MOTION_HOMOGRAPHY:
            aligned = cv2.warpPerspective(
                image,
                warp,
                (image.shape[1], image.shape[0]),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REFLECT,
            )
        else:
            aligned = cv2.warpAffine(
                image,
                warp,
                (image.shape[1], image.shape[0]),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REFLECT,
            )
        return np.clip(aligned, 0.0, 1.0).astype(np.float32)
    except cv2.error:
        return align_to_reference(reference, image)


def align_stack_to_reference(reference: np.ndarray, images: list[np.ndarray], config: FusionConfig) -> list[np.ndarray]:
    """Выравнивает весь стек real exposure кадров относительно reference."""
    align_mtb = cv2.createAlignMTB(max_bits=6, exclude_range=4, cut=True)
    ref_u8 = (np.clip(luminance(reference), 0.0, 1.0) * 255.0).astype(np.uint8)
    aligned = []
    for original in images:
        image_u8 = (np.clip(luminance(original), 0.0, 1.0) * 255.0).astype(np.uint8)
        shift = align_mtb.calculateShift(ref_u8, image_u8)
        tx, ty = float(shift[0]), float(shift[1])
        matrix = np.float32([[1, 0, tx], [0, 1, ty]])
        shifted = cv2.warpAffine(
            original,
            matrix,
            (original.shape[1], original.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        refined = refine_alignment_ecc(reference, shifted.astype(np.float32), config)
        aligned.append(np.clip(refined, 0.0, 1.0).astype(np.float32))
    return aligned


def fuse_exposures(
    images: list[np.ndarray],
    labels: list[str],
    reference: np.ndarray,
    config: FusionConfig,
    is_multi: bool,
) -> tuple[np.ndarray, list[dict[str, np.ndarray]], np.ndarray]:
    """Объединяет набор изображений в итоговый результат через многоуровневый fusion."""
    aligned_images = images
    if is_multi:
        aligned_images = align_stack_to_reference(reference, images, config)

    hue_centers = adaptive_hue_centers(reference, config)
    ranks = np.linspace(0.0, 1.0, len(aligned_images), dtype=np.float32)
    if is_multi:
        maps = [compute_multi_weight_map(image, reference, label, hue_centers, config) for image, label in zip(aligned_images, labels)]
        selectors, motions = compute_multi_selector_maps(aligned_images, labels, reference, config)
        for item, selector, motion in zip(maps, selectors, motions):
            item["selector"] = selector
            item["motion"] = motion
            item["combined"] = np.clip(item["combined"] * selector, 0.0, None)
    else:
        maps = [compute_weight_map(image, reference, float(rank), hue_centers, config, is_multi) for image, rank in zip(aligned_images, ranks)]
        selectors = compute_single_selector_maps(aligned_images, reference, config)
        for item, selector in zip(maps, selectors):
            item["selector"] = selector
            item["combined"] = np.clip(item["combined"] * selector, 0.0, None)

    smoothed_weights = [smooth_weight(m["combined"], config) for m in maps]

    if is_multi:
        reference_boost = np.ones_like(smoothed_weights[0], dtype=np.float32)
        for item in maps:
            motion = item.get("motion")
            if motion is not None:
                reference_boost += smoothstep(config.motion_threshold, 1.0, motion) * config.motion_reference_bias
        if smoothed_weights:
            smoothed_weights[-1] = smoothed_weights[-1] * reference_boost

    weights = normalize_weight_stack(smoothed_weights)

    levels = auto_levels_count(reference.shape, config.pyramid_levels)
    weight_pyramids = [build_gaussian_pyramid(weights[idx], levels) for idx in range(len(images))]

    if is_multi:
        luma_images = [luminance(image) for image in aligned_images]
        laplacian_pyramids = [build_laplacian_pyramid(image, levels) for image in luma_images]
    else:
        laplacian_pyramids = [build_laplacian_pyramid(image, levels) for image in aligned_images]

    fused_pyramid = []
    for level in range(levels):
        layer = np.zeros_like(laplacian_pyramids[0][level])
        for idx in range(len(aligned_images)):
            if is_multi:
                layer += weight_pyramids[idx][level] * laplacian_pyramids[idx][level]
            else:
                layer += weight_pyramids[idx][level][:, :, None] * laplacian_pyramids[idx][level]
        fused_pyramid.append(layer)
    fused = reconstruct_pyramid(fused_pyramid)
    if is_multi:
        fused_luma = np.clip(fused, 0.0, 1.0)
        fused_luma = cv2.medianBlur(np.clip(fused_luma * 255.0, 0, 255).astype(np.uint8), 3).astype(np.float32) / 255.0
        fused_luma = guided_filter(luminance(reference), fused_luma, 9, 5e-4)
        ref_luma = luminance(reference).astype(np.float32)
        fused_luma = np.clip(
            (1.0 - config.multi_reference_luma_blend) * fused_luma
            + config.multi_reference_luma_blend * ref_luma,
            0.0,
            1.0,
        )
        fused = merge_luminance_with_reference_chroma(
            reference,
            np.clip(fused_luma, 0.0, 1.0),
            chroma_strength=config.multi_chroma_strength,
            gain_floor=config.multi_gain_floor,
            gain_ceiling=config.multi_gain_ceiling,
        )
    return np.clip(fused, 0.0, 1.0), maps, weights


def image_stats(image: np.ndarray) -> dict[str, float]:
    """Считает сводные статистики яркости и клиппинга для изображения."""
    gray = luminance(image)
    stats = {
        "mean": float(np.mean(gray)),
        "sat_pct": float(np.mean(gray >= 0.999)),
        "dark_pct": float(np.mean(gray <= 0.001)),
        "edge_energy": float(np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)))),
        "entropy_proxy": float(np.mean(np.log1p(gray * 255.0))),
    }
    for q in (1, 10, 50, 90, 99):
        stats[f"p{q:02d}"] = float(np.percentile(gray, q))
    return stats


def write_stats_report(path: str, title: str, stats: dict[str, dict[str, float]], notes: list[str]) -> None:
    """Записывает текстовый отчёт со статистиками и параметрами обработки."""
    lines = [title, ""]
    lines.extend(notes)
    lines.append("")
    for name, values in stats.items():
        lines.append(name)
        for key, value in values.items():
            lines.append(f"  {key}: {value:.6f}")
        lines.append("")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines).rstrip() + "\n")


def curve_plot(curves: dict[str, tuple[np.ndarray, np.ndarray]], output_path: str) -> None:
    """Рисует график тональной кривой для визуального контроля преобразований."""
    canvas = np.full((720, 720, 3), 245, dtype=np.uint8)
    colors = {
        "highlight": (70, 180, 255),
        "mid": (120, 220, 120),
        "shadow": (255, 120, 90),
    }
    cv2.rectangle(canvas, (60, 40), (660, 640), (20, 20, 20), 2)
    cv2.line(canvas, (60, 640), (660, 40), (170, 170, 170), 1, cv2.LINE_AA)
    for key, (src, dst) in curves.items():
        pts = []
        for x, y in zip(src, dst):
            px = int(round(60 + x * 600))
            py = int(round(640 - y * 600))
            pts.append([px, py])
        pts_arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts_arr], False, colors[key], 3, cv2.LINE_AA)
        cv2.putText(
            canvas,
            key,
            (80, 80 + 30 * list(colors.keys()).index(key)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            colors[key],
            2,
            cv2.LINE_AA,
        )
    cv2.putText(canvas, "reference base", (470, 680), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2)
    cv2.putText(canvas, "mapped base", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2)
    cv2.imwrite(output_path, canvas)


def save_stage_visuals(
    output_dir: str,
    reference: np.ndarray,
    images: list[np.ndarray],
    labels: list[str],
    fused: np.ndarray,
    maps: list[dict[str, np.ndarray]],
    weights: np.ndarray,
) -> None:
    """Сохраняет компактные sanity-check визуализации без дублирования reference."""
    ensure_dir(output_dir)
    display_lo, display_hi = common_display_range([reference, fused] + images)

    # 1) Входные изображения: reference + реальные/виртуальные экспозиции
    exposure_row = [add_label(tone_map_for_display(reference, display_lo, display_hi), "reference")]
    for label, image in zip(labels, images):
        exposure_row.append(add_label(tone_map_for_display(image, display_lo, display_hi), label))

    # 2) Итоговые веса fusion
    weight_row = [add_label(heatmap(np.max(weights, axis=0)), "winner confidence")]
    for idx, label in enumerate(labels):
        weight_row.append(add_label(heatmap(weights[idx]), f"weight {idx + 1}: {label}"))

    # 3) Одна ключевая диагностическая строка:
    # для multi-exposure показываем motion,
    # для single-shot показываем selector
    if any("motion" in m for m in maps):
        diagnostic_row = [
            add_label(
                heatmap(np.mean([m.get("motion", np.zeros_like(m["selector"])) for m in maps], axis=0)),
                "mean motion",
            )
        ]
        for label, item in zip(labels, maps):
            diagnostic_row.append(
                add_label(
                    heatmap(item.get("motion", np.zeros_like(item["selector"]))),
                    f"motion {label}",
                )
            )
    else:
        diagnostic_row = [
            add_label(
                heatmap(np.mean([m["selector"] for m in maps], axis=0)),
                "mean selector",
            )
        ]
        for label, item in zip(labels, maps):
            diagnostic_row.append(
                add_label(
                    heatmap(item["selector"]),
                    f"selector {label}",
                )
            )

    # 4) Итоговая строка результата
    result_row = [
        add_label(tone_map_for_display(reference, display_lo, display_hi), "reference"),
        add_label(tone_map_for_display(fused, display_lo, display_hi), "fused"),
        add_label(heatmap(np.abs(luminance(fused) - luminance(reference))), "abs diff"),
    ]

    save_grid(
        [exposure_row, weight_row, diagnostic_row, result_row],
        os.path.join(output_dir, "sanity_checks.png"),
    )

    # Внутри stage-папки сохраняем только итог.
    cv2.imwrite(
        os.path.join(output_dir, "fused.png"),
        tone_map_for_display(fused, display_lo, display_hi),
    )


def load_bracketed_set(folder: str, config: FusionConfig) -> tuple[list[np.ndarray], list[str], np.ndarray]:
    """Загружает набор bracketed TIFF-кадров из папки сцены."""
    ordered = sorted(list_tiff_files(folder), key=exposure_key)
    images = []
    labels = []
    reference = None
    for path in ordered:
        image = load_tiff_linear(path, config.bit_depth)
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem.lower() == "ref":
            reference = image
        else:
            images.append(image)
            labels.append(stem)
    if reference is None:
        raise ValueError(f"No ref.tiff in folder: {folder}")
    return images, labels, reference


def select_useful_bracketed_images(images: list[np.ndarray], labels: list[str]) -> tuple[list[np.ndarray], list[str]]:
    """Отбирает наиболее полезные реальные экспозиции для multi-exposure fusion."""
    selected = []
    for label, image in zip(labels, images):
        gray = luminance(image)
        mean_val = float(np.mean(gray))
        p99 = float(np.percentile(gray, 99))
        if mean_val < 0.035 and p99 < 0.28:
            continue
        selected.append((label, image, mean_val))

    if len(selected) > 5:
        indices = np.linspace(0, len(selected) - 1, 5).round().astype(int)
        selected = [selected[idx] for idx in indices]

    filtered_labels = [item[0] for item in selected]
    filtered_images = [item[1] for item in selected]
    return filtered_images, filtered_labels


def save_comparison(reference: np.ndarray, single: np.ndarray, multi: np.ndarray, output_path: str) -> None:
    """Сохраняет итоговую сравнительную панель reference, single-shot и multi-exposure."""
    display_lo, display_hi = common_display_range([reference, single, multi])
    save_grid(
        [[
            add_label(tone_map_for_display(reference, display_lo, display_hi), "reference"),
            add_label(tone_map_for_display(single, display_lo, display_hi), "single-shot hdr"),
            add_label(tone_map_for_display(multi, display_lo, display_hi), "multi-exposure fusion"),
        ]],
        output_path,
        width=700,
    )


def process_folder(folder: str, config: FusionConfig, output_root: str) -> None:
    """Обрабатывает одну сцену целиком и сохраняет все результаты по ней."""
    name = os.path.basename(os.path.normpath(folder))
    folder_output = os.path.join(output_root, name)
    ensure_dir(folder_output)

    bracketed_images, bracketed_labels, reference = load_bracketed_set(folder, config)

    useful_images, useful_labels = select_useful_bracketed_images(bracketed_images, bracketed_labels)

    multi_output = os.path.join(folder_output, "multi_exposure")
    ensure_dir(multi_output)
    multi_fused, multi_maps, multi_weights = fuse_exposures(
        useful_images,
        useful_labels,
        reference,
        config,
        is_multi=True,
    )
    save_stage_visuals(
        multi_output,
        reference,
        useful_images,
        useful_labels,
        multi_fused,
        multi_maps,
        multi_weights,
    )

    single_output = os.path.join(folder_output, "single_shot")
    ensure_dir(single_output)
    virtual_images, virtual_labels, curves = synthesize_single_shot_exposures(
        reference,
        config,
        bracketed_images,
        bracketed_labels,
    )
    single_fused, single_maps, single_weights = fuse_exposures(
        virtual_images,
        virtual_labels,
        reference,
        config,
        is_multi=False,
    )
    save_stage_visuals(
        single_output,
        reference,
        virtual_images,
        virtual_labels,
        single_fused,
        single_maps,
        single_weights,
    )
    curve_plot(curves, os.path.join(single_output, "virtual_curves.png"))

    reference_output = os.path.join(folder_output, "reference")
    
    ensure_dir(reference_output)

    comparison_lo, comparison_hi = common_display_range([reference, single_fused, multi_fused])
    cv2.imwrite(
        os.path.join(reference_output, "reference.png"),
        tone_map_for_display(reference, comparison_lo, comparison_hi),
    )
    save_comparison(reference, single_fused, multi_fused, os.path.join(folder_output, "comparison.png"))

    notes = [
        "Single-shot synthesis: multiscale illumination + local gamma + percentile piecewise remap",
        "Multi-exposure fusion: MTB + ECC alignment, motion-aware selector maps, multiplicative weights",
        f"Multi-exposure inputs: {', '.join(useful_labels)}",
        f"Manual hue centers: {', '.join(str(v) for v in config.manual_hue_centers)}",
        "Adaptive hue enabled: yes" if config.use_adaptive_hue else "Adaptive hue enabled: no",
    ]
    stats = {
        "reference": image_stats(reference),
        "single_shot_fused": image_stats(single_fused),
        "multi_exposure_fused": image_stats(multi_fused),
    }
    write_stats_report(
        os.path.join(folder_output, "report.txt"),
        f"Folder {name} report",
        stats,
        notes,
    )


def main() -> None:
    """Точка входа: проходит по сценам и запускает обработку всего набора данных."""
    config = FusionConfig()
    output_root = os.path.join(os.getcwd(), "outputs")
    ensure_dir(output_root)
    for folder in ("1", "2"):
        process_folder(folder, config, output_root)
        print(f"Processed folder {folder}")
    print(f"Saved results to {output_root}")


if __name__ == "__main__":
    main()
