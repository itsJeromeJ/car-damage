from __future__ import annotations

import torch
from torch import nn

from detectron2.modeling import ROI_HEADS_REGISTRY
from detectron2.modeling.roi_heads import StandardROIHeads


class LogicHead(nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features + 2, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        roi_feat: torch.Tensor,
        cdm: torch.Tensor,
        ssim_score: torch.Tensor,
    ) -> torch.Tensor:
        return self.mlp(torch.cat([roi_feat, cdm, ssim_score], dim=1))


@ROI_HEADS_REGISTRY.register()
class LogicROIHeads(StandardROIHeads):
    """
    Registered to match the dent checkpoint.
    The extra logic head was only used for training loss, so inference falls
    back to StandardROIHeads behavior while still allowing the checkpoint to
    load its saved parameters cleanly.
    """

    def __init__(self, cfg, input_shape):
        super().__init__(cfg, input_shape)
        feat_dim = self.box_head.output_shape.channels
        self.logic_head = LogicHead(feat_dim)

