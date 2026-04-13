from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import timm
from timm.data import create_transform, resolve_model_data_config

from .postprocess import (
    build_surface_maps,
    compute_cdm,
    compute_lbp_difference,
    compute_line_response,
    compute_micro_edge,
    compute_reflection_likelihood,
    compute_shape,
    compute_shadow_likelihood,
    compute_shading_distortion,
    compute_ssi,
    compute_surface_change,
    compute_texture_disruption,
)

VERBOSE_CLASSIFIER = True


@dataclass(frozen=True)
class CropClassifierSpec:
    weights_path: Path
    class_names: tuple[str, ...]
    damage_classes: frozenset[str]
    nothing_class: str
    damage_threshold: float = 0.6
    nothing_threshold: float = 0.55
    min_damage_prior: float = 0.22
    min_damage_margin: float = 0.12
    specular_threshold: float = 0.58
    crop_padding: float = 0.12
    model_name: str = "vit_tiny_patch16_224"


class CropDamageClassifier:
    def __init__(self, spec: CropClassifierSpec, device: str | None = None) -> None:
        self.spec = spec
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = timm.create_model(
            spec.model_name,
            pretrained=False,
            num_classes=len(spec.class_names),
        )
        state_dict = torch.load(spec.weights_path, map_location="cpu")
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

        data_cfg = resolve_model_data_config(self.model)
        self.transform = create_transform(**data_cfg, is_training=False)

    def _extract_crop(
        self,
        image_bgr: np.ndarray,
        box: list[float],
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        height, width = image_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        w = max(x2 - x1, 1)
        h = max(y2 - y1, 1)
        pad_x = max(int(round(w * self.spec.crop_padding)), 4)
        pad_y = max(int(round(h * self.spec.crop_padding)), 4)

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(width, x2 + pad_x)
        y2 = min(height, y2 + pad_y)

        crop = image_bgr[y1:y2, x1:x2].copy()
        if crop.size == 0:
            return np.zeros((32, 32, 3), dtype=np.uint8)

        if mask is not None:
            crop_mask = np.asarray(mask[y1:y2, x1:x2], dtype=bool)
            if crop_mask.shape[:2] == crop.shape[:2] and np.any(crop_mask):
                softened = cv2.GaussianBlur(crop, (0, 0), 2.0)
                crop = np.where(crop_mask[..., None], crop, softened)

        return np.ascontiguousarray(np.nan_to_num(crop, nan=0.0, posinf=0.0, neginf=0.0).astype(np.uint8))

    @torch.no_grad()
    def predict_batch(
        self,
        image_bgr: np.ndarray,
        boxes: list[list[float]],
        masks: list[np.ndarray] | None = None,
    ) -> list[dict]:
        if not boxes:
            return []

        tensors = []
        for idx, box in enumerate(boxes):
            try:
                mask = masks[idx] if masks is not None else None
                crop_bgr = self._extract_crop(image_bgr, box, mask)
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                tensor = self.transform(crop_rgb).to(self.device)
                tensors.append(tensor)
            except Exception:
                fallback = np.zeros((224, 224, 3), dtype=np.uint8)
                tensors.append(self.transform(fallback).to(self.device))

        batch = torch.stack(tensors, dim=0)
        logits = self.model(batch)
        probs_all = np.nan_to_num(torch.softmax(logits, dim=1).cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)

        decisions = []
        for probs in probs_all:
            pred_idx = int(np.argmax(probs))
            pred_label = self.spec.class_names[pred_idx]
            max_prob = float(probs[pred_idx])
            decisions.append(
                {
                    "label": pred_label,
                    "label_idx": pred_idx,
                    "max_prob": max_prob,
                    "probs": dict(zip(self.spec.class_names, probs.tolist())),
                    "is_damage": pred_label in self.spec.damage_classes,
                    "is_nothing": pred_label == self.spec.nothing_class,
                }
            )
        return decisions


def _clip01(value: float) -> float:
    return float(np.clip(np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0))


def _dent_step_function(cdm_score: float, t1: float = 0.22, t2: float = 0.48) -> float:
    if cdm_score < t1:
        return 0.0
    if cdm_score < t2:
        return 0.5
    return 1.0


def _dent_fuzzy_membership(cdm_score: float, t1: float = 0.22, t2: float = 0.48) -> float:
    if cdm_score <= t1:
        return 0.0
    if cdm_score >= t2:
        return 1.0
    return float((cdm_score - t1) / max(t2 - t1, 1e-6))


def _compute_surface_priors(image_bgr: np.ndarray, box: list[float], mask: np.ndarray) -> dict[str, float]:
    maps = build_surface_maps(image_bgr)
    mask = np.asarray(mask, dtype=bool)
    hsv = maps["hsv"]
    ref_mask = np.asarray(mask, dtype=bool)

    cdm = _clip01(compute_cdm(mask, maps) / 25.0)
    ssi = _clip01(compute_ssi(mask, maps))
    texture = _clip01(compute_texture_disruption(mask, maps))
    lbp = _clip01(compute_lbp_difference(mask, maps))
    micro_edge = _clip01(compute_micro_edge(mask, maps))
    shape_scratch = _clip01(compute_shape(mask, "scratch"))
    shape_dent = _clip01(compute_shape(mask, "dent"))
    line = _clip01(compute_line_response(mask, maps))
    shading = _clip01(compute_shading_distortion(mask, maps))
    surface = _clip01(compute_surface_change(mask, maps))
    reflection = _clip01(compute_reflection_likelihood(mask, maps))
    shadow = _clip01(compute_shadow_likelihood(mask, maps))

    roi_hsv = hsv[mask]
    if len(roi_hsv):
        low_sat = _clip01(float(np.mean(roi_hsv[:, 1] < 55)))
        high_val = _clip01(float(np.mean(roi_hsv[:, 2] > 210)))
        white_glare_ratio = _clip01(float(np.mean((roi_hsv[:, 1] < 45) & (roi_hsv[:, 2] > 225))))
    else:
        low_sat = 0.0
        high_val = 0.0
        white_glare_ratio = 0.0

    specular_score = _clip01(
        0.42 * reflection
        + 0.18 * low_sat
        + 0.18 * high_val
        + 0.22 * white_glare_ratio
    )

    dent_step = _dent_step_function(cdm)
    dent_fuzzy = _dent_fuzzy_membership(cdm)
    dent_paper = _clip01(0.35 * dent_step + 0.30 * dent_fuzzy + 0.35 * (1.0 - ssi))
    dent_prior = _clip01(0.55 * dent_paper + 0.25 * shading + 0.10 * texture + 0.10 * surface)

    scratch_prior = _clip01(
        0.28 * line
        + 0.22 * texture
        + 0.18 * micro_edge
        + 0.14 * lbp
        + 0.10 * shape_scratch
        + 0.08 * surface
    )

    return {
        "dent_prior": dent_prior,
        "scratch_prior": scratch_prior,
        "dent_paper": dent_paper,
        "texture": texture,
        "lbp": lbp,
        "micro_edge": micro_edge,
        "line": line,
        "shading": shading,
        "surface": surface,
        "shape_dent": shape_dent,
        "shape_scratch": shape_scratch,
        "reflection": reflection,
        "shadow": shadow,
        "low_sat": low_sat,
        "high_val": high_val,
        "white_glare_ratio": white_glare_ratio,
        "specular_score": specular_score,
    }


def refine_results_with_classifier(
    results: list,
    image_bgr: np.ndarray,
    classifier: CropDamageClassifier | None,
) -> list:
    if classifier is None:
        return results

    candidates = []
    for result in results:
        for box, score, mask in zip(result.boxes, result.scores, result.masks):
            candidates.append(
                {
                    "source_label": result.model_name,
                    "box": box,
                    "score": score,
                    "mask": mask,
                    "color_bgr": result.color_bgr,
                    "label": result.label,
                }
            )

    if not candidates:
        return results

    if VERBOSE_CLASSIFIER:
        print(f"[classifier] running ViT on {len(candidates)} candidate boxes")

    try:
        decisions = classifier.predict_batch(
            image_bgr=image_bgr,
            boxes=[candidate["box"] for candidate in candidates],
            masks=[candidate["mask"] for candidate in candidates],
        )
    except Exception:
        return results

    result_index = {result.model_name: result for result in results}
    kept = {
        name: {
            "boxes": [],
            "scores": [],
            "masks": [],
        }
        for name in result_index
    }

    surface_priors = []
    for candidate in candidates:
        try:
            surface_priors.append(
                _compute_surface_priors(image_bgr, candidate["box"], candidate["mask"])
            )
        except Exception:
            surface_priors.append(
                {
                    "dent_prior": 0.0,
                    "scratch_prior": 0.0,
                    "dent_paper": 0.0,
                    "texture": 0.0,
                    "lbp": 0.0,
                    "micro_edge": 0.0,
                    "line": 0.0,
                    "shading": 0.0,
                    "surface": 0.0,
                    "shape_dent": 0.0,
                    "shape_scratch": 0.0,
                }
            )

    for candidate, decision, priors in zip(candidates, decisions, surface_priors):
        dent_prob = _clip01(decision["probs"].get("dent", 0.0))
        scratch_prob = _clip01(decision["probs"].get("scratch", 0.0))
        nothing_prob = _clip01(decision["probs"].get(classifier.spec.nothing_class, 0.0))

        fused_dent = _clip01(0.65 * dent_prob + 0.35 * priors["dent_prior"])
        fused_scratch = _clip01(0.70 * scratch_prob + 0.30 * priors["scratch_prior"])
        fused_nothing = _clip01(
            nothing_prob * (1.0 - 0.25 * max(priors["dent_prior"], priors["scratch_prior"]))
            + 0.20 * priors["specular_score"]
            + 0.10 * priors["shadow"]
        )

        if fused_dent >= fused_scratch and fused_dent >= fused_nothing:
            fused_label = "dent"
            fused_prob = fused_dent
        elif fused_scratch >= fused_dent and fused_scratch >= fused_nothing:
            fused_label = "scratch"
            fused_prob = fused_scratch
        else:
            fused_label = classifier.spec.nothing_class
            fused_prob = fused_nothing

        target_prior = priors["dent_prior"] if fused_label == "dent" else priors["scratch_prior"]
        competing_prob = max(
            fused_nothing,
            fused_scratch if fused_label == "dent" else fused_dent,
        )
        damage_margin = fused_prob - competing_prob

        if fused_label == classifier.spec.nothing_class:
            if VERBOSE_CLASSIFIER:
                print(
                    f"[classifier] drop {candidate['source_label']} det={candidate['score']:.3f} "
                    f"-> nothing={fused_prob:.3f} dent={fused_dent:.3f} scratch={fused_scratch:.3f}"
                )
            continue

        if (
            fused_prob < classifier.spec.damage_threshold
            or target_prior < classifier.spec.min_damage_prior
            or damage_margin < classifier.spec.min_damage_margin
        ):
            if VERBOSE_CLASSIFIER:
                print(
                    f"[classifier] drop {candidate['source_label']} det={candidate['score']:.3f} "
                    f"weak_damage label={fused_label} prob={fused_prob:.3f} "
                    f"prior={target_prior:.3f} margin={damage_margin:.3f}"
                )
            continue

        target_name = fused_label

        if target_name == "scratch":
            scratch_support = _clip01(
                0.40 * priors["scratch_prior"]
                + 0.20 * priors["line"]
                + 0.18 * priors["texture"]
                + 0.12 * priors["lbp"]
                + 0.10 * priors["micro_edge"]
            )
            if (
                priors["specular_score"] >= classifier.spec.specular_threshold
                and scratch_support < 0.28
                and priors["line"] < 0.14
                and priors["texture"] < 0.20
            ):
                if VERBOSE_CLASSIFIER:
                    print(
                        f"[classifier] drop {candidate['source_label']} det={candidate['score']:.3f} "
                        f"specular_scratch spec={priors['specular_score']:.3f} support={scratch_support:.3f}"
                    )
                continue
            if scratch_support < 0.18 or (
                priors["line"] < 0.08 and priors["texture"] < 0.12 and priors["lbp"] < 0.10
            ):
                if VERBOSE_CLASSIFIER:
                    print(
                        f"[classifier] drop {candidate['source_label']} det={candidate['score']:.3f} "
                        f"weak_scratch support={scratch_support:.3f} line={priors['line']:.3f} "
                        f"tex={priors['texture']:.3f} lbp={priors['lbp']:.3f}"
                    )
                continue
        else:
            dent_support = _clip01(
                0.42 * priors["dent_prior"]
                + 0.22 * priors["shading"]
                + 0.14 * priors["texture"]
                + 0.12 * priors["surface"]
                + 0.10 * priors["micro_edge"]
            )
            if (
                priors["specular_score"] >= classifier.spec.specular_threshold
                and dent_support < 0.28
                and priors["shading"] < 0.14
                and priors["surface"] < 0.16
            ):
                if VERBOSE_CLASSIFIER:
                    print(
                        f"[classifier] drop {candidate['source_label']} det={candidate['score']:.3f} "
                        f"specular_dent spec={priors['specular_score']:.3f} support={dent_support:.3f}"
                    )
                continue
            if dent_support < 0.18 or (
                priors["shading"] < 0.08 and priors["texture"] < 0.12 and priors["surface"] < 0.10
            ):
                if VERBOSE_CLASSIFIER:
                    print(
                        f"[classifier] drop {candidate['source_label']} det={candidate['score']:.3f} "
                        f"weak_dent support={dent_support:.3f} shading={priors['shading']:.3f} "
                        f"tex={priors['texture']:.3f} surface={priors['surface']:.3f}"
                    )
                continue

        weak_damage_support = max(
            _clip01(0.45 * priors["texture"] + 0.25 * priors["lbp"] + 0.15 * priors["micro_edge"] + 0.15 * target_prior),
            _clip01(0.45 * priors["line"] + 0.20 * priors["texture"] + 0.20 * priors["lbp"] + 0.15 * priors["scratch_prior"]),
            _clip01(0.45 * priors["shading"] + 0.20 * priors["surface"] + 0.20 * priors["texture"] + 0.15 * priors["dent_prior"]),
        )
        if (
            priors["specular_score"] >= 0.50
            and priors["white_glare_ratio"] >= 0.18
            and weak_damage_support < 0.24
        ):
            if VERBOSE_CLASSIFIER:
                print(
                    f"[classifier] drop {candidate['source_label']} det={candidate['score']:.3f} "
                    f"glare_override spec={priors['specular_score']:.3f} glare={priors['white_glare_ratio']:.3f} "
                    f"support={weak_damage_support:.3f}"
                )
            continue

        if target_name not in kept:
            continue

        class_prior = priors["dent_prior"] if target_name == "dent" else priors["scratch_prior"]
        final_score = float(0.40 * candidate["score"] + 0.40 * _clip01(fused_prob) + 0.20 * _clip01(class_prior))

        if VERBOSE_CLASSIFIER:
            print(
                f"[classifier] keep src={candidate['source_label']} det={candidate['score']:.3f} "
                f"vit={decision['label']}({decision['max_prob']:.3f}) fused=dent:{fused_dent:.3f} "
                f"scratch:{fused_scratch:.3f} nothing:{fused_nothing:.3f} -> final={target_name} {final_score:.3f}"
            )

        kept[target_name]["boxes"].append(candidate["box"])
        kept[target_name]["scores"].append(final_score)
        kept[target_name]["masks"].append(candidate["mask"])

    refined = []
    for result in results:
        payload = kept[result.model_name]
        refined.append(
            result.__class__(
                model_name=result.model_name,
                label=result.label,
                color_bgr=result.color_bgr,
                boxes=payload["boxes"],
                scores=payload["scores"],
                masks=payload["masks"],
            )
        )

    return refined
