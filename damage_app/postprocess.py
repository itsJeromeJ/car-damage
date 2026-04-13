from __future__ import annotations

import cv2
import numpy as np

VERBOSE_FILTER = True


MODEL_RULES = {
    "scratch": {
        "min_model_score": 0.35,
        "final_threshold": 0.65,
        "min_edge": 0.020,
        "model_weight": 0.52,
        "logic_weight": 0.48,
    },
    "dent": {
        "min_model_score": 0.38,
        "final_threshold": 0.65,
        "min_edge": 0.006,
        "model_weight": 0.55,
        "logic_weight": 0.45,
    },
}


def remove_specular_reflection(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        return image

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    l_chan = lab[:, :, 0].astype(np.float32)

    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    texture = cv2.GaussianBlur(lap, (0, 0), 1.2)

    bright_low_sat = (val > 205) & (sat < 65)
    extreme_glare = (val > 228) & (sat < 48)
    dark_low_sat = (val < 62) & (sat < 78)
    low_texture = texture < 18.0

    spec_mask = (bright_low_sat & low_texture) | extreme_glare
    shadow_mask = dark_low_sat & (texture < 14.0)

    kernel5 = np.ones((5, 5), np.uint8)
    kernel7 = np.ones((7, 7), np.uint8)
    spec_mask = cv2.morphologyEx(spec_mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel5)
    spec_mask = cv2.morphologyEx(spec_mask, cv2.MORPH_OPEN, kernel5)
    shadow_mask = cv2.morphologyEx(shadow_mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel7)

    # Remove strong specular patches but keep the surrounding texture context.
    glare_clean = cv2.inpaint(image, spec_mask, 5, cv2.INPAINT_TELEA)

    # Flatten illumination on the luminance channel while preserving high-frequency detail.
    glare_lab = cv2.cvtColor(glare_clean, cv2.COLOR_BGR2LAB)
    glare_l = glare_lab[:, :, 0].astype(np.float32)
    smooth_l = cv2.GaussianBlur(glare_l, (0, 0), 11.0)
    detail = glare_l - cv2.GaussianBlur(glare_l, (0, 0), 2.0)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    norm_l = clahe.apply(np.clip(glare_l, 0, 255).astype(np.uint8)).astype(np.float32)

    illum_flat = np.clip(0.55 * norm_l + 0.45 * (glare_l - 0.6 * (smooth_l - np.mean(smooth_l))), 0, 255)
    restored_l = np.clip(illum_flat + 0.35 * detail, 0, 255)

    # Lift very dark smooth shadow zones slightly, but avoid washing out real creases.
    shadow_alpha = (shadow_mask.astype(np.float32) / 255.0) * np.clip((80.0 - val) / 80.0, 0.0, 1.0)
    lifted_l = np.clip(restored_l + shadow_alpha * 18.0, 0, 255)

    glare_lab[:, :, 0] = lifted_l.astype(np.uint8)
    enhanced = cv2.cvtColor(glare_lab, cv2.COLOR_LAB2BGR)

    # Re-inject a small amount of original fine detail so scratch texture is not erased.
    base_f = enhanced.astype(np.float32)
    orig_f = image.astype(np.float32)
    micro = orig_f - cv2.GaussianBlur(orig_f, (0, 0), 1.0)
    enhanced = np.clip(base_f + 0.20 * micro, 0, 255).astype(np.uint8)

    return enhanced


def _ring_reference(mask: np.ndarray, width: int = 11) -> np.ndarray:
    dilated = cv2.dilate(mask.astype(np.uint8), np.ones((width, width), np.uint8))
    return (dilated > 0) & (~mask)


def _circular_hue_delta(a: float, b: float) -> float:
    diff = abs(a - b)
    return min(diff, 180.0 - diff)


def _masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
    selected = values[mask]
    if len(selected) == 0:
        return 0.0
    return float(np.nan_to_num(np.mean(selected), nan=0.0, posinf=0.0, neginf=0.0))


def _normalized_delta(a: float, b: float, scale: float) -> float:
    return float(np.clip(abs(a - b) / max(scale, 1e-6), 0.0, 1.0))


def _safe_unit(value: float) -> float:
    return float(np.clip(np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0))


def _compute_lbp(gray: np.ndarray) -> np.ndarray:
    gray = gray.astype(np.uint8)
    center = gray[1:-1, 1:-1]
    lbp = np.zeros_like(center, dtype=np.uint8)

    neighbors = [
        gray[:-2, :-2],
        gray[:-2, 1:-1],
        gray[:-2, 2:],
        gray[1:-1, 2:],
        gray[2:, 2:],
        gray[2:, 1:-1],
        gray[2:, :-2],
        gray[1:-1, :-2],
    ]

    for bit, neighbor in enumerate(neighbors):
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)

    return cv2.copyMakeBorder(lbp, 1, 1, 1, 1, cv2.BORDER_REPLICATE)


def _compute_gabor_max(gray: np.ndarray) -> np.ndarray:
    gray_f = gray.astype(np.float32) / 255.0
    responses = []
    for theta in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0):
        kernel = cv2.getGaborKernel((15, 15), 3.5, theta, 9.0, 0.45, 0, ktype=cv2.CV_32F)
        kernel /= max(float(np.sum(np.abs(kernel))), 1e-6)
        response = cv2.filter2D(gray_f, cv2.CV_32F, kernel)
        responses.append(np.abs(response))
    return np.nan_to_num(np.max(np.stack(responses, axis=0), axis=0), nan=0.0, posinf=0.0, neginf=0.0)


def build_surface_maps(image: np.ndarray) -> dict[str, np.ndarray]:
    if image is None or image.size == 0:
        raise ValueError("Empty image passed to build_surface_maps")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0].astype(np.float32)

    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(sobel_x, sobel_y) / 255.0

    smooth_large = cv2.GaussianBlur(l_chan, (0, 0), 13)
    smooth_small = cv2.GaussianBlur(l_chan, (0, 0), 5)
    shading_residual = l_chan - smooth_large
    micro_residual = l_chan - smooth_small

    top_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8)).astype(np.float32) / 255.0
    black_hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8)).astype(np.float32) / 255.0
    lbp = _compute_lbp(gray)
    gabor = _compute_gabor_max(gray)

    return {
        "hsv": hsv,
        "gray": gray,
        "lab": lab,
        "lap": np.nan_to_num(lap, nan=0.0, posinf=0.0, neginf=0.0),
        "grad_mag": np.nan_to_num(grad_mag, nan=0.0, posinf=0.0, neginf=0.0),
        "shading_residual": np.nan_to_num(shading_residual, nan=0.0, posinf=0.0, neginf=0.0),
        "micro_residual": np.nan_to_num(micro_residual, nan=0.0, posinf=0.0, neginf=0.0),
        "top_hat": np.nan_to_num(top_hat, nan=0.0, posinf=0.0, neginf=0.0),
        "black_hat": np.nan_to_num(black_hat, nan=0.0, posinf=0.0, neginf=0.0),
        "lbp": lbp,
        "gabor": gabor,
    }


def compute_reflection_likelihood(mask: np.ndarray, maps: dict[str, np.ndarray]) -> float:
    hsv = maps["hsv"]
    ref_mask = _ring_reference(mask)
    roi = hsv[mask]
    ref = hsv[ref_mask]
    if len(roi) == 0 or len(ref) == 0:
        return 0.0

    roi_h, roi_s, roi_v = np.median(roi, axis=0)
    ref_h, _, ref_v = np.median(ref, axis=0)
    low_sat = np.clip((72.0 - roi_s) / 72.0, 0.0, 1.0)
    extra_bright = np.clip((roi_v - ref_v) / 68.0, 0.0, 1.0)
    highlight = np.clip((roi_v - 182.0) / 52.0, 0.0, 1.0)
    hue_shift = np.clip(_circular_hue_delta(float(roi_h), float(ref_h)) / 18.0, 0.0, 1.0)

    texture_drop = np.clip(
        (_masked_mean(np.abs(maps["lap"]), ref_mask) - _masked_mean(np.abs(maps["lap"]), mask)) / 18.0,
        0.0,
        1.0,
    )

    return float(
        np.clip(
            low_sat * (0.45 * extra_bright + 0.30 * highlight + 0.25 * texture_drop) * (1.0 - 0.70 * hue_shift),
            0.0,
            1.0,
        )
    )


def compute_shadow_likelihood(mask: np.ndarray, maps: dict[str, np.ndarray]) -> float:
    hsv = maps["hsv"]
    ref_mask = _ring_reference(mask)
    roi = hsv[mask]
    ref = hsv[ref_mask]
    if len(roi) == 0 or len(ref) == 0:
        return 0.0

    roi_h, roi_s, roi_v = np.median(roi, axis=0)
    ref_h, _, ref_v = np.median(ref, axis=0)
    darker = np.clip((ref_v - roi_v) / 62.0, 0.0, 1.0)
    low_sat = np.clip((78.0 - roi_s) / 78.0, 0.0, 1.0)
    hue_shift = np.clip(_circular_hue_delta(float(roi_h), float(ref_h)) / 18.0, 0.0, 1.0)
    texture_drop = np.clip(
        (_masked_mean(np.abs(maps["lap"]), ref_mask) - _masked_mean(np.abs(maps["lap"]), mask)) / 16.0,
        0.0,
        1.0,
    )

    return float(np.clip(darker * (0.65 * low_sat + 0.35 * texture_drop) * (1.0 - 0.60 * hue_shift), 0.0, 1.0))


def compute_cdm(mask: np.ndarray, maps: dict[str, np.ndarray]) -> float:
    hsv = maps["hsv"]
    ref_mask = _ring_reference(mask)
    roi = hsv[mask]
    ref = hsv[ref_mask]
    if len(roi) == 0 or len(ref) == 0:
        return 0.0

    roi_mean = np.mean(roi, axis=0)
    ref_mean = np.mean(ref, axis=0)
    hue_gap = np.clip(_circular_hue_delta(float(roi_mean[0]), float(ref_mean[0])) / 30.0, 0.0, 1.0)
    sat_gap = np.clip(abs(float(roi_mean[1]) - float(ref_mean[1])) / 85.0, 0.0, 1.0)
    val_gap = np.clip(abs(float(roi_mean[2]) - float(ref_mean[2])) / 135.0, 0.0, 1.0)

    base_score = 25.0 * (0.52 * hue_gap + 0.33 * sat_gap + 0.15 * val_gap)
    lighting_penalty = max(compute_reflection_likelihood(mask, maps), compute_shadow_likelihood(mask, maps))
    return float(base_score * (1.0 - 0.72 * lighting_penalty))


def compute_surface_change(mask: np.ndarray, maps: dict[str, np.ndarray]) -> float:
    lab = maps["lab"]
    ref_mask = _ring_reference(mask)
    roi = lab[mask].astype(np.float32)
    ref = lab[ref_mask].astype(np.float32)
    if len(roi) == 0 or len(ref) == 0:
        return 0.0

    roi_med = np.median(roi, axis=0)
    ref_med = np.median(ref, axis=0)
    l_gap = _normalized_delta(float(roi_med[0]), float(ref_med[0]), 45.0)
    a_gap = _normalized_delta(float(roi_med[1]), float(ref_med[1]), 16.0)
    b_gap = _normalized_delta(float(roi_med[2]), float(ref_med[2]), 16.0)

    chroma_score = 0.5 * a_gap + 0.5 * b_gap
    return float(np.clip(0.18 * l_gap + 0.82 * chroma_score, 0.0, 1.0))


def compute_ssi(mask: np.ndarray, maps: dict[str, np.ndarray]) -> float:
    gray = maps["gray"]
    ref_mask = _ring_reference(mask)
    roi = gray[mask].astype(np.float32)
    ref = gray[ref_mask].astype(np.float32)
    if len(roi) == 0 or len(ref) == 0:
        return 1.0

    roi_std = float(np.std(roi))
    ref_std = float(np.std(ref))
    roi_grad = _masked_mean(np.abs(maps["lap"]), mask)
    ref_grad = _masked_mean(np.abs(maps["lap"]), ref_mask)
    roi_med = float(np.median(roi))
    ref_med = float(np.median(ref))

    c = 1e-6
    contrast_similarity = (2.0 * roi_std * ref_std + c) / (roi_std**2 + ref_std**2 + c)
    gradient_similarity = (2.0 * roi_grad * ref_grad + c) / (roi_grad**2 + ref_grad**2 + c)
    luminance_similarity = (2.0 * roi_med * ref_med + c) / (roi_med**2 + ref_med**2 + c)

    similarity = 0.45 * contrast_similarity + 0.40 * gradient_similarity + 0.15 * luminance_similarity
    lighting = max(compute_reflection_likelihood(mask, maps), compute_shadow_likelihood(mask, maps))
    similarity = similarity + (1.0 - similarity) * 0.40 * lighting
    return float(np.clip(similarity, 0.0, 1.0))


def compute_texture_disruption(mask: np.ndarray, maps: dict[str, np.ndarray]) -> float:
    gray = maps["gray"]
    ref_mask = _ring_reference(mask)
    roi = gray[mask].astype(np.float32)
    ref = gray[ref_mask].astype(np.float32)
    if len(roi) == 0 or len(ref) == 0:
        return 0.0

    roi_lap = _masked_mean(np.abs(maps["lap"]), mask)
    ref_lap = _masked_mean(np.abs(maps["lap"]), ref_mask)
    roi_std = float(np.std(roi))
    ref_std = float(np.std(ref))

    mask_u8 = mask.astype(np.uint8)
    ref_u8 = ref_mask.astype(np.uint8)
    roi_hist = cv2.calcHist([gray], [0], mask_u8, [16], [0, 256]).astype(np.float32)
    ref_hist = cv2.calcHist([gray], [0], ref_u8, [16], [0, 256]).astype(np.float32)
    roi_hist /= max(float(roi_hist.sum()), 1.0)
    ref_hist /= max(float(ref_hist.sum()), 1.0)
    hist_delta = float(cv2.compareHist(roi_hist, ref_hist, cv2.HISTCMP_BHATTACHARYYA))

    std_delta = abs(roi_std - ref_std) / max(ref_std + 8.0, 8.0)
    lap_delta = abs(roi_lap - ref_lap) / max(ref_lap + 8.0, 8.0)
    return float(np.clip(0.35 * std_delta + 0.40 * lap_delta + 0.25 * hist_delta, 0.0, 1.0))


def compute_lbp_difference(mask: np.ndarray, maps: dict[str, np.ndarray]) -> float:
    lbp = maps["lbp"]
    ref_mask = _ring_reference(mask)
    roi_vals = lbp[mask]
    ref_vals = lbp[ref_mask]
    if len(roi_vals) == 0 or len(ref_vals) == 0:
        return 0.0

    roi_hist, _ = np.histogram(roi_vals, bins=16, range=(0, 256))
    ref_hist, _ = np.histogram(ref_vals, bins=16, range=(0, 256))
    roi_hist = roi_hist.astype(np.float32)
    ref_hist = ref_hist.astype(np.float32)
    roi_hist /= max(float(roi_hist.sum()), 1.0)
    ref_hist /= max(float(ref_hist.sum()), 1.0)

    return float(cv2.compareHist(roi_hist.reshape(-1, 1), ref_hist.reshape(-1, 1), cv2.HISTCMP_BHATTACHARYYA))


def compute_micro_edge(mask: np.ndarray, maps: dict[str, np.ndarray]) -> float:
    return float(np.clip(_masked_mean(maps["grad_mag"], mask) / 0.18, 0.0, 1.0))


def compute_line_response(mask: np.ndarray, maps: dict[str, np.ndarray]) -> float:
    ref_mask = _ring_reference(mask)
    bright_line = _masked_mean(maps["top_hat"], mask)
    dark_line = _masked_mean(maps["black_hat"], mask)
    gabor_roi = _masked_mean(maps["gabor"], mask)
    gabor_ref = _masked_mean(maps["gabor"], ref_mask)

    top_hat_gain = np.clip((bright_line - _masked_mean(maps["top_hat"], ref_mask)) / 0.08, 0.0, 1.0)
    black_hat_gain = np.clip((dark_line - _masked_mean(maps["black_hat"], ref_mask)) / 0.08, 0.0, 1.0)
    gabor_gain = np.clip((gabor_roi - gabor_ref) / 0.05, 0.0, 1.0)

    return float(np.clip(0.35 * top_hat_gain + 0.35 * black_hat_gain + 0.30 * gabor_gain, 0.0, 1.0))


def compute_shading_distortion(mask: np.ndarray, maps: dict[str, np.ndarray]) -> float:
    ref_mask = _ring_reference(mask)
    roi_res = maps["shading_residual"][mask]
    ref_res = maps["shading_residual"][ref_mask]
    if len(roi_res) == 0 or len(ref_res) == 0:
        return 0.0

    roi_abs = float(np.mean(np.abs(roi_res)))
    ref_abs = float(np.mean(np.abs(ref_res)))
    roi_bias = abs(float(np.mean(roi_res)))
    ref_bias = abs(float(np.mean(ref_res)))

    abs_gain = np.clip((roi_abs - ref_abs) / 10.0, 0.0, 1.0)
    bias_gain = np.clip((roi_bias - ref_bias) / 8.0, 0.0, 1.0)
    return float(np.clip(0.55 * abs_gain + 0.45 * bias_gain, 0.0, 1.0))


def compute_shape(mask: np.ndarray, model_name: str) -> float:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0.0

    w = xs.max() - xs.min() + 1
    h = ys.max() - ys.min() + 1
    area = np.count_nonzero(mask)
    fill = area / max(w * h, 1)
    aspect = max(w, h) / max(min(w, h), 1)

    if model_name == "scratch":
        thin = np.clip(1.0 - fill, 0.0, 1.0)
        elong = np.clip((aspect - 1.0) / 4.5, 0.0, 1.0)
        return float(0.55 * thin + 0.45 * elong)

    compact = np.clip(fill / 0.78, 0.0, 1.0)
    roundness = np.clip(1.0 - abs(aspect - 1.0) / 2.8, 0.0, 1.0)
    return float(0.55 * compact + 0.45 * roundness)


def filter_detection(result, image: np.ndarray):
    rules = MODEL_RULES.get(result.model_name)
    if rules is None:
        return result

    try:
        maps = build_surface_maps(image)
    except Exception:
        if VERBOSE_FILTER:
            print(f"[filter] {result.model_name}: surface-map build failed, bypassing filter")
        return result
    kept_boxes, kept_scores, kept_masks = [], [], []

    for idx, (box, model_score, mask) in enumerate(zip(result.boxes, result.scores, result.masks), start=1):
        try:
            mask = np.asarray(mask, dtype=bool)
            if mask.size == 0 or not np.any(mask):
                if VERBOSE_FILTER:
                    print(f"[filter] {result.model_name} #{idx}: drop invalid/empty mask")
                continue
        except Exception:
            if VERBOSE_FILTER:
                print(f"[filter] {result.model_name} #{idx}: drop mask conversion failure")
            continue

        safe_model_score = float(np.nan_to_num(model_score, nan=0.0, posinf=0.0, neginf=0.0))
        if safe_model_score < rules["min_model_score"]:
            if VERBOSE_FILTER:
                print(f"[filter] {result.model_name} #{idx}: drop low detector score={safe_model_score:.3f}")
            continue

        try:
            cdm_raw = compute_cdm(mask, maps)
            ssi = compute_ssi(mask, maps)
            shape = compute_shape(mask, result.model_name)
            reflection = compute_reflection_likelihood(mask, maps)
            shadow = compute_shadow_likelihood(mask, maps)
            surface = compute_surface_change(mask, maps)
            texture = compute_texture_disruption(mask, maps)
            lbp_diff = compute_lbp_difference(mask, maps)
            micro_edge = compute_micro_edge(mask, maps)

            cdm = _safe_unit(cdm_raw / 25.0)
            ssim = _safe_unit(1.0 - ssi)
            shape = _safe_unit(shape)
            reflection = _safe_unit(reflection)
            shadow = _safe_unit(shadow)
            surface = _safe_unit(surface)
            texture = _safe_unit(texture)
            lbp_diff = _safe_unit(lbp_diff)
            micro_edge = _safe_unit(micro_edge)

            lighting = max(reflection, shadow)
            line_response = 0.0
            shading = 0.0
            rescue_score = 0.0

            if result.model_name == "scratch":
                line_response = _safe_unit(compute_line_response(mask, maps))
                support = (
                    0.16 * cdm
                    + 0.10 * ssim
                    + 0.16 * shape
                    + 0.18 * micro_edge
                    + 0.18 * texture
                    + 0.12 * lbp_diff
                    + 0.10 * surface
                    + 0.20 * line_response
                )
                rescue_score = (
                    0.28 * texture
                    + 0.20 * micro_edge
                    + 0.22 * line_response
                    + 0.15 * lbp_diff
                    + 0.15 * shape
                )
                support *= 1.0 - 0.22 * reflection
                support *= 1.0 - 0.10 * shadow
            else:
                shading = _safe_unit(compute_shading_distortion(mask, maps))
                support = (
                    0.18 * cdm
                    + 0.10 * ssim
                    + 0.14 * shape
                    + 0.10 * micro_edge
                    + 0.16 * texture
                    + 0.10 * lbp_diff
                    + 0.10 * surface
                    + 0.22 * shading
                )
                rescue_score = (
                    0.24 * texture
                    + 0.16 * micro_edge
                    + 0.24 * shading
                    + 0.16 * lbp_diff
                    + 0.10 * surface
                    + 0.10 * shape
                )
                support *= 1.0 - 0.16 * reflection
                support *= 1.0 - 0.16 * shadow

            support = max(_safe_unit(support), _safe_unit(rescue_score * (1.0 - 0.10 * lighting)))
            final_score = float(
                np.nan_to_num(
                    rules["model_weight"] * safe_model_score + rules["logic_weight"] * support,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
            )

            if final_score < rules["final_threshold"]:
                if VERBOSE_FILTER:
                    print(f"[filter] {result.model_name} #{idx}: drop final_score={final_score:.3f}")
                continue
            if micro_edge < rules["min_edge"]:
                if VERBOSE_FILTER:
                    print(f"[filter] {result.model_name} #{idx}: drop micro_edge={micro_edge:.3f}")
                continue
            if lighting > 0.72 and texture < 0.16 and lbp_diff < 0.10 and surface < 0.12:
                if VERBOSE_FILTER:
                    print(f"[filter] {result.model_name} #{idx}: drop lighting gate L={lighting:.3f}")
                continue
            if reflection > 0.76 and micro_edge < 0.16 and texture < 0.18 and surface < 0.14:
                if VERBOSE_FILTER:
                    print(f"[filter] {result.model_name} #{idx}: drop reflection gate R={reflection:.3f}")
                continue
            if shadow > 0.74 and texture < 0.16 and surface < 0.10 and cdm < 0.16:
                if VERBOSE_FILTER:
                    print(f"[filter] {result.model_name} #{idx}: drop shadow gate S={shadow:.3f}")
                continue
            if result.model_name == "scratch":
                if line_response < 0.09 and texture < 0.16 and lighting > 0.68 and rescue_score < 0.20:
                    if VERBOSE_FILTER:
                        print(f"[filter] scratch #{idx}: drop weak-line gate line={line_response:.3f}")
                    continue
                if line_response < 0.07 and lbp_diff < 0.08 and surface < 0.10 and rescue_score < 0.18:
                    if VERBOSE_FILTER:
                        print(f"[filter] scratch #{idx}: drop weak-support gate")
                    continue
            else:
                if shading < 0.09 and texture < 0.16 and lighting > 0.68 and rescue_score < 0.18:
                    if VERBOSE_FILTER:
                        print(f"[filter] dent #{idx}: drop weak-shading gate shading={shading:.3f}")
                    continue
                if shading < 0.07 and lbp_diff < 0.08 and surface < 0.08 and rescue_score < 0.16:
                    if VERBOSE_FILTER:
                        print(f"[filter] dent #{idx}: drop weak-support gate")
                    continue

            kept_boxes.append(box)
            kept_scores.append(float(final_score))
            kept_masks.append(mask)
            if VERBOSE_FILTER:
                print(
                    f"[filter] {result.model_name} #{idx}: keep det={safe_model_score:.3f} "
                    f"final={final_score:.3f} tex={texture:.3f} edge={micro_edge:.3f} "
                    f"light={lighting:.3f}"
                )
        except Exception:
            if safe_model_score >= rules["min_model_score"]:
                kept_boxes.append(box)
                kept_scores.append(float(safe_model_score))
                kept_masks.append(mask)
                if VERBOSE_FILTER:
                    print(f"[filter] {result.model_name} #{idx}: keep on fallback det={safe_model_score:.3f}")

    return result.__class__(
        model_name=result.model_name,
        label=result.label,
        color_bgr=result.color_bgr,
        boxes=kept_boxes,
        scores=kept_scores,
        masks=kept_masks,
    )
