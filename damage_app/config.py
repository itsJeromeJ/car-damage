from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
OUTPUT_DIR = BASE_DIR / "outputs"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    label: str
    weights_path: Path
    score_threshold: float
    min_size_test: int
    max_size_test: int
    color_bgr: tuple[int, int, int]
    roi_heads_name: str = "StandardROIHeads"


SCRATCH_MODEL = ModelSpec(
    name="scratch",
    label="Scratch",
    weights_path=BASE_DIR / "new_scratch" / "mask_cnn_cdm_ssim_15K(scratch).pth",
    score_threshold=0.60,
    min_size_test=800,
    max_size_test=1333,
    color_bgr=(0, 200, 255),
)


DENT_MODEL = ModelSpec(
    name="dent",
    label="Dent",
    weights_path=MODEL_DIR / "mask_cnn_15k_fuz_dm_aug(dent).pth",
    score_threshold=0.60,
    min_size_test=800,
    max_size_test=1333,
    color_bgr=(0, 90, 255),
    roi_heads_name="LogicROIHeads",
)


MODEL_SPECS = (SCRATCH_MODEL, DENT_MODEL)


CLASSIFIER_WEIGHTS = BASE_DIR / "ViT_tinyDamageClassifier_Iter25_20E.pth"
# Assumption: classifier classes follow ImageFolder alphabetical order.
# If your checkpoint uses a different order, update this tuple only.
CLASSIFIER_CLASS_NAMES = ("dent", "nothing", "scratch")
