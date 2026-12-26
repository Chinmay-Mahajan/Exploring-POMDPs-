"""Minimal Linear Geometry Head (``aux_geom_head``) + Sobel Edge Frontend.

Architecture:
    [RGB or 3-ch Sobel Front Cam] -> HybridViTEncoder -> e_t -> GTrXL -> z_t
                                                                         ├──> Actor Head (train + eval)
                                                                         ├──> Critic Head (train only)
                                                                         └──> nn.Linear(d_model, num_rays + 3) (train only)

Strictly linear geometry head predicts ``[rays (21), v/v_max, w/w_max, nearest_wall/ray_cutoff]``
during training ONLY and is dropped at eval time. When ``use_sobel=True``, raw RGB frames in
``[0, 1]`` are converted on-device to 3-channel color-invariant Sobel edges ``[Gx, Gy, |G|]``
consistently across rollout inference, PPO updates, JEPA EMA targets, and evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pomdp_car_mujoco.model import GTrXLActorCritic, _ortho_init


class AuxGeomGTrXLActorCritic(GTrXLActorCritic):
    """``GTrXLActorCritic`` + optional GPU Sobel frontend + linear ``aux_geom_head`` on ``z_t``."""

    def __init__(
        self,
        *args: Any,
        aux_geom_dim: int = 0,
        use_sobel: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.aux_geom_dim = int(aux_geom_dim)
        self.use_sobel = bool(use_sobel)

        # Fixed non-persistent Sobel 3x3 kernels (normalized /4) & Rec.601 luminance weights
        kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) * 0.25
        ky = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) * 0.25
        luma = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("_sobel_kx", kx, persistent=False)
        self.register_buffer("_sobel_ky", ky, persistent=False)
        self.register_buffer("_luma_w", luma, persistent=False)

        self.aux_geom_head: Optional[nn.Linear] = None
        if self.aux_geom_dim > 0:
            # Strictly linear: no hidden layers, no activation
            self.aux_geom_head = nn.Linear(self.d_model, self.aux_geom_dim)
            _ortho_init(self.aux_geom_head, gain=1.0)

    def preprocess_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Convert RGB ``[N, 3, H, W]`` in ``[0, 1]`` to zero-centered, gain-matched Sobel ``[Gx, Gy, |G|]``.

        - Drops the ``+0.5`` offset so flat regions in ``Gx`` and ``Gy`` are exact ``0.0``.
        - Applies fixed per-channel gains (``18x`` on ``Gx``, ``9x`` on ``Gy`` and centered ``|G|``)
          so all 3 channels have matched ``std ~= 0.50`` and ``mean ~= 0.00`` in ``[-3, +3]``.
        """
        if not self.use_sobel:
            return frames
        gray = (frames * self._luma_w).sum(dim=1, keepdim=True)  # [N, 1, H, W]
        gray_pad = F.pad(gray, (1, 1, 1, 1), mode="replicate")   # zero fake 1px border edges
        gx = F.conv2d(gray_pad, self._sobel_kx, padding=0)
        gy = F.conv2d(gray_pad, self._sobel_ky, padding=0)
        gmag = torch.sqrt(gx * gx + gy * gy + 1e-6)
        ch0 = torch.clamp(gx * 18.0, -3.0, 3.0)
        ch1 = torch.clamp(gy * 9.0, -3.0, 3.0)
        ch2 = torch.clamp((gmag - 0.024) * 9.0, -3.0, 3.0)
        return torch.cat([ch0, ch1, ch2], dim=1)

    def encode_vision(
        self,
        frames: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.vision_encoder is None:
            raise RuntimeError("encode_vision() called on a raycast-mode model.")
        return self.vision_encoder(self.preprocess_frames(frames), return_attn=return_attn)

    def evaluate_vision_sequences(
        self,
        frames: torch.Tensor,
        prev_ar: torch.Tensor,
        dones: torch.Tensor,
        actions: torch.Tensor,
        return_latents: bool = False,
        side_rays: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        if self.vision_encoder is None:
            raise RuntimeError("evaluate_vision_sequences() requires obs_mode='vision'.")
        batch_size, seq_len, c, h, w = frames.shape
        flat_frames = self.preprocess_frames(frames.reshape(batch_size * seq_len, c, h, w))
        e_flat, _ = self.vision_encoder(flat_frames, return_attn=False)
        e_seq = e_flat.reshape(batch_size, seq_len, self.vision_embed_dim)

        if side_rays is not None:
            tokens = torch.cat([e_seq, side_rays, prev_ar], dim=-1)
        else:
            tokens = torch.cat([e_seq, prev_ar], dim=-1)
        z_seq, _ = self.encode(tokens, dones=dones, return_attn=False)
        dist, values = self._dist_and_value_from_latent(z_seq)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        if return_latents:
            return log_probs, entropy, values, e_seq, z_seq
        return log_probs, entropy, values

    @torch.no_grad()
    def encode_target_vision(self, frames: torch.Tensor) -> torch.Tensor:
        if self.target_vit is None:
            raise RuntimeError("target_vit is not enabled on this model.")
        self.target_vit.eval()
        if frames.ndim == 5:
            b, k, c, h, w = frames.shape
            flat = self.preprocess_frames(frames.reshape(b * k, c, h, w))
            e_flat, _ = self.target_vit(flat, return_attn=False)
            return e_flat.reshape(b, k, self.vision_embed_dim)
        e_t, _ = self.target_vit(self.preprocess_frames(frames), return_attn=False)
        return e_t

    def predict_aux_geom(self, z_seq: torch.Tensor) -> torch.Tensor:
        """Predict normalized ``[rays, v/v_max, w/w_max, nearest_wall/ray_cutoff]`` from ``z_t``."""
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
    """Save checkpoint with ``aux_geom_head`` separated from ``model_state_dict``."""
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


def load_aux_geom_policy(
    checkpoint_path: Path | str,
    device: torch.device,
    include_aux_head: bool = False,
) -> Tuple[AuxGeomGTrXLActorCritic, Dict[str, Any]]:
    """Load an ``AuxGeomGTrXLActorCritic`` preserving exact ``use_sobel`` preprocessing.

    By default (``include_aux_head=False``), training-only auxiliary modules
    (``target_vit``, ``aux_next_latent_head``, ``aux_raycast_head``, ``aux_geom_head``)
    are dropped at inference/eval time.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    use_sobel = bool(cfg.get("use_sobel", False))
    aux_geom_dim = int(cfg.get("aux_geom_dim", 0)) if include_aux_head else 0
    raw_grid = cfg.get("vision_grid_size", 8)
    vision_grid_size = tuple(raw_grid) if isinstance(raw_grid, (list, tuple)) else int(raw_grid)

    model = AuxGeomGTrXLActorCritic(
        obs_dim=int(cfg["obs_dim"]),
        act_dim=int(cfg["act_dim"]),
        ctx_len=int(cfg["ctx_len"]),
        d_model=int(cfg["d_model"]),
        n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_heads"]),
        gated=bool(cfg.get("gated", True)),
        gate_bias=float(cfg.get("gate_bias", 0.5)),
        log_std_min=float(cfg.get("log_std_min", GTrXLActorCritic.LOG_STD_MIN)),
        obs_mode=str(cfg.get("obs_mode", "vision")),
        image_size=int(cfg.get("image_size", 64)),
        image_width=int(cfg.get("image_width", cfg.get("image_size", 64))),
        vision_embed_dim=int(cfg.get("vision_embed_dim", 64)),
        vision_side_dim=int(cfg.get("vision_side_dim", 0)),
        vision_grid_size=vision_grid_size,
        detach_critic=bool(cfg.get("detach_critic", True)),
        aux_raycast_dim=0,
        aux_next_latent=False,
        aux_geom_dim=aux_geom_dim,
        use_sobel=use_sobel,
    ).to(device)

    aux_prefixes = ("target_vit.", "aux_next_latent_head.", "aux_raycast_head.", "aux_geom_head.")
    filtered_sd = {
        k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith(aux_prefixes)
    }
    model.load_state_dict(filtered_sd, strict=False if include_aux_head else True)
    if include_aux_head and model.aux_geom_head is not None and ckpt.get("aux_geom_head_state_dict") is not None:
        model.aux_geom_head.load_state_dict(ckpt["aux_geom_head_state_dict"], strict=True)
    model.eval()
    return model, cfg
