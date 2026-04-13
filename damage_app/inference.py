from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import detectron2.config
import numpy as np
import torch
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor

from .config import (
    CLASSIFIER_CLASS_NAMES,
    CLASSIFIER_WEIGHTS,
    MODEL_SPECS,
    ModelSpec,
    OUTPUT_DIR,
)
from . import modeling  # noqa: F401  Registers custom ROI heads.
from .classifier import CropClassifierSpec, CropDamageClassifier, refine_results_with_classifier
from .postprocess import filter_detection, remove_specular_reflection

VERBOSE_PIPELINE = True


@dataclass
class DetectionResult:
    model_name: str
    label: str
    color_bgr: tuple[int, int, int]
    boxes: list[list[float]]
    scores: list[float]
    masks: list[np.ndarray]

    @property
    def count(self) -> int:
        return len(self.scores)


class DamagePredictor:
    def __init__(self, spec: ModelSpec, device: str | None = None) -> None:
        self.spec = spec
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.predictor = DefaultPredictor(self._build_cfg())

    def _build_cfg(self):
        cfg = get_cfg()
        cfg.merge_from_file(str(get_mask_rcnn_config_path()))
        cfg.MODEL.DEVICE = self.device
        cfg.MODEL.ROI_HEADS.NAME = self.spec.roi_heads_name
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.spec.score_threshold
        cfg.MODEL.WEIGHTS = str(self.spec.weights_path)
        cfg.INPUT.MIN_SIZE_TEST = self.spec.min_size_test
        cfg.INPUT.MAX_SIZE_TEST = self.spec.max_size_test
        return cfg

    def predict(self, image_bgr: np.ndarray) -> DetectionResult:
        outputs = self.predictor(image_bgr)
        instances = outputs["instances"].to("cpu")
        if len(instances) == 0:
            return DetectionResult(
                model_name=self.spec.name,
                label=self.spec.label,
                color_bgr=self.spec.color_bgr,
                boxes=[],
                scores=[],
                masks=[],
            )

        boxes = instances.pred_boxes.tensor.numpy().tolist()
        scores = instances.scores.numpy().tolist()
        masks = [mask.astype(bool) for mask in instances.pred_masks.numpy()]
        return DetectionResult(
            model_name=self.spec.name,
            label=self.spec.label,
            color_bgr=self.spec.color_bgr,
            boxes=boxes,
            scores=scores,
            masks=masks,
        )


class DamagePipeline:
    def __init__(self) -> None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.predictors = [DamagePredictor(spec) for spec in MODEL_SPECS]
        self.classifier = self._build_classifier()

    def _build_classifier(self) -> CropDamageClassifier | None:
        if not CLASSIFIER_WEIGHTS.exists():
            return None
        try:
            spec = CropClassifierSpec(
                weights_path=CLASSIFIER_WEIGHTS,
                class_names=CLASSIFIER_CLASS_NAMES,
                damage_classes=frozenset({"dent", "scratch"}),
                nothing_class="nothing",
            )
            return CropDamageClassifier(spec)
        except Exception:
            return None

    def run(self, image_path: str | Path) -> dict:
        image_path = Path(image_path)
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise ValueError(f"Could not read image: {image_path}")
        if VERBOSE_PIPELINE:
            print(f"\n[pipeline] processing {image_path.name}")
        clean_bgr = remove_specular_reflection(image_bgr)

        with ThreadPoolExecutor(max_workers=len(self.predictors)) as executor:
            futures = [
                executor.submit(predictor.predict, clean_bgr.copy())
                for predictor in self.predictors
            ]
            raw_results = [future.result() for future in futures]

        if VERBOSE_PIPELINE:
            for result in raw_results:
                print(f"[pipeline] detector {result.model_name}: {result.count} boxes")

        results = refine_results_with_classifier(raw_results, clean_bgr, self.classifier)
        results = [filter_detection(result, clean_bgr) for result in results]

        if VERBOSE_PIPELINE:
            for result in results:
                print(f"[pipeline] final {result.model_name}: {result.count} boxes")

        merged_bgr = compose_result_image(image_bgr, results)
        output_path = build_output_path(image_path)
        cv2.imwrite(str(output_path), merged_bgr)

        summary = {result.model_name: result.count for result in results}
        return {
            "input_path": image_path,
            "output_path": output_path,
            "input_bgr": image_bgr,
            "output_bgr": merged_bgr,
            "results": results,
            "summary": summary,
        }


def compose_result_image(
    image_bgr: np.ndarray,
    results: list[DetectionResult],
    alpha: float = 0.38,
) -> np.ndarray:
    composed = image_bgr.copy()
    overlay = image_bgr.copy()

    for result in results:
        color = np.array(result.color_bgr, dtype=np.uint8)
        for mask, box, score in zip(result.masks, result.boxes, result.scores):
            overlay[mask] = color
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(composed, (x1, y1), (x2, y2), result.color_bgr, 2)
            label = f"{result.label} {score:.2f}"
            cv2.putText(
                composed,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                result.color_bgr,
                2,
                cv2.LINE_AA,
            )

    composed = cv2.addWeighted(overlay, alpha, composed, 1 - alpha, 0)
    add_summary_banner(composed, results)
    return composed


def add_summary_banner(image_bgr: np.ndarray, results: list[DetectionResult]) -> None:
    summary_text = " | ".join(f"{result.label}: {result.count}" for result in results)
    cv2.rectangle(image_bgr, (0, 0), (image_bgr.shape[1], 42), (24, 24, 24), -1)
    cv2.putText(
        image_bgr,
        summary_text,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def build_output_path(image_path: Path) -> Path:
    stem = image_path.stem
    return OUTPUT_DIR / f"{stem}_combined_result.png"


def get_mask_rcnn_config_path() -> Path:
    detectron2_dir = Path(detectron2.config.__file__).resolve().parent.parent
    repo_root = detectron2_dir.parent
    config_path = (
        repo_root
        / "configs"
        / "COCO-InstanceSegmentation"
        / "mask_rcnn_R_50_FPN_3x.yaml"
    )
    if not config_path.exists():
        raise FileNotFoundError(f"Detectron2 config not found: {config_path}")
    return config_path
