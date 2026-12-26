"""Minimal Linear Geometry Head on post-GTrXL latent belief ``z_t``.

Leaves ``HybridViTEncoder``, ``GTrXL``, ``Actor``, and ``Critic`` completely
unchanged and attaches ONE strictly linear projection head:

    self.aux_geom_head = nn.Linear(d_model, num_rays + 2)

predicting normalized ground-truth ray distances ``[0, 1]`` plus normalized
linear velocity ``v / v_max`` and angular velocity ``w / w_max`` during
training ONLY. At eval/inference time, ``aux_geom_head`` is dropped and zero
raycasts are queried.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from pomdp_car_mujoco.model import GTrXLActorCritic, _ortho_init


class AuxGeomGTrXLActorCritic(GTrXLActorCritic):
    """``GTrXLActorCritic`` + one training-only linear geometry projection on ``z_t``."""

    def __init__(
        self,
        *args: Any,
        aux_geom_dim: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.aux_geom_dim = int(aux_geom_dim)
        self.aux_geom_head: Optional[nn.Linear] = None
        if self.aux_geom_dim > 0:
            # Strictly linear: no hidden layers, no activation
            self.aux_geom_head = nn.Linear(self.d_model, self.aux_geom_dim)
            _ortho_init(self.aux_geom_head, gain=1.0)

    def predict_aux_geom(self, z_seq: torch.Tensor) -> torch.Tensor:
        """Predict normalized ``[rays, v/v_max, w/w_max]`` from post-GTrXL belief ``z_t``."""
        if self.aux_geom_head is None:
            raise RuntimeError("aux_geom_head is disabled (aux_geom_dim == 0).")
        return self.aux_geom_head(z_seq)


def save_aux_geom_checkpoint(
    path: Path,
    model: AuxGeomGTrXLActorCritic,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    total_steps: int,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
) -> None:
    """Save checkpoint with ``aux_geom_head`` separated from ``model_state_dict``.

    Keeping ``aux_geom_head`` under its own top-level key ensures that standard
    inference loaders (``pomdp_car_mujoco.eval_race_view``, ``eval_vision_probes``)
    load ``model_state_dict`` with ``strict=True`` and automatically drop the
    training-only geometry head at eval time, while ``--resume`` restores it cleanly.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    full_sd = model.state_dict()
    base_sd = {k: v for k, v in full_sd.items() if not k.startswith("aux_geom_head.")}
    aux_geom_sd = (
        model.aux_geom_head.state_dict()
        if model.aux_geom_head is not None
        else None
    )
    torch.save(
        {
            "iteration": int(iteration),
            "total_steps": int(total_steps),
            "config": config,
            "metrics": metrics,
            "model_state_dict": base_sd,
            "aux_geom_head_state_dict": aux_geom_sd,
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )
