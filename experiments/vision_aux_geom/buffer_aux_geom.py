"""Vision rollout buffer extended with privileged ``target_geom = [rays, v/v_max, w/w_max]``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch

from pomdp_car_mujoco.buffer import VisionSequenceRolloutBuffer


@dataclass
class AuxGeomVisionMiniBatch:
    """One shuffled mini-batch of contiguous length-K RGB vision chunks + geom targets."""

    frames: torch.Tensor                  # [B, K, 3, H, W] float32 in [0, 1]
    prev_ar: torch.Tensor                 # [B, K, act_dim + 1]
    dones: torch.Tensor                   # [B, K]
    actions: torch.Tensor                 # [B, K, act_dim]
    log_probs: torch.Tensor               # [B, K]
    values: torch.Tensor                  # [B, K]
    advantages: torch.Tensor              # [B, K]
    returns: torch.Tensor                 # [B, K]
    active_masks: torch.Tensor            # [B, K]
    geom_targets: torch.Tensor            # [B, K, num_rays + 2]


class AuxGeomVisionRolloutBuffer(VisionSequenceRolloutBuffer):
    """Contiguous vision rollout buffer storing uint8 RGB frames + privileged geometry targets."""

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        image_size: int,
        act_dim: int,
        geom_target_dim: int,
        image_width: int | None = None,
    ) -> None:
        super().__init__(
            rollout_steps=rollout_steps,
            num_envs=num_envs,
            image_size=image_size,
            act_dim=act_dim,
            ray_target_dim=0,
            image_width=image_width,
            side_ray_dim=0,
        )
        self.geom_target_dim = int(geom_target_dim)
        self.geom_targets = np.zeros(
            (rollout_steps, num_envs, self.geom_target_dim), dtype=np.float32
        )

    def reset(self) -> None:
        super().reset()
        self.geom_targets.fill(0.0)

    def add(
        self,
        frames_u8: np.ndarray,
        prev_action: np.ndarray,
        prev_reward: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        terminateds: np.ndarray,
        trunc_bootstrap_values: np.ndarray | None = None,
        active_masks: np.ndarray | None = None,
        geom_targets: np.ndarray | None = None,
        **_unused: object,
    ) -> None:
        t = self.ptr
        super().add(
            frames_u8=frames_u8,
            prev_action=prev_action,
            prev_reward=prev_reward,
            actions=actions,
            log_probs=log_probs,
            values=values,
            rewards=rewards,
            dones=dones,
            terminateds=terminateds,
            trunc_bootstrap_values=trunc_bootstrap_values,
            active_masks=active_masks,
        )
        if geom_targets is not None:
            self.geom_targets[t] = geom_targets

    def iter_minibatches(
        self,
        ctx_len: int,
        minibatch_chunks: int,
        device: torch.device,
    ) -> Iterator[AuxGeomVisionMiniBatch]:
        if self.rollout_steps % ctx_len != 0:
            raise ValueError(
                f"rollout_steps ({self.rollout_steps}) must be divisible by ctx_len ({ctx_len})"
            )

        chunks_per_env = self.rollout_steps // ctx_len
        total_chunks = self.num_envs * chunks_per_env

        def _to_chunks(arr: np.ndarray) -> np.ndarray:
            transposed = np.swapaxes(arr, 0, 1)  # [N, T, ...]
            new_shape = (total_chunks, ctx_len) + arr.shape[2:]
            return np.ascontiguousarray(transposed.reshape(new_shape))

        c_frames = _to_chunks(self.frames)
        c_prev_ar = _to_chunks(self.prev_ar)
        c_dones = _to_chunks(self.dones)
        c_actions = _to_chunks(self.actions)
        c_log_probs = _to_chunks(self.log_probs)
        c_values = _to_chunks(self.values)
        c_advantages = _to_chunks(self.advantages)
        c_returns = _to_chunks(self.returns)
        c_active = _to_chunks(self.active_masks)
        c_geom = _to_chunks(self.geom_targets)

        perm = np.random.permutation(total_chunks)
        for start in range(0, total_chunks, minibatch_chunks):
            idx = perm[start : start + minibatch_chunks]
            frames_t = (
                torch.as_tensor(c_frames[idx], dtype=torch.float32, device=device)
                * (1.0 / 255.0)
            )
            yield AuxGeomVisionMiniBatch(
                frames=frames_t,
                prev_ar=torch.as_tensor(c_prev_ar[idx], dtype=torch.float32, device=device),
                dones=torch.as_tensor(c_dones[idx], dtype=torch.float32, device=device),
                actions=torch.as_tensor(c_actions[idx], dtype=torch.float32, device=device),
                log_probs=torch.as_tensor(c_log_probs[idx], dtype=torch.float32, device=device),
                values=torch.as_tensor(c_values[idx], dtype=torch.float32, device=device),
                advantages=torch.as_tensor(c_advantages[idx], dtype=torch.float32, device=device),
                returns=torch.as_tensor(c_returns[idx], dtype=torch.float32, device=device),
                active_masks=torch.as_tensor(c_active[idx], dtype=torch.float32, device=device),
                geom_targets=torch.as_tensor(c_geom[idx], dtype=torch.float32, device=device),
            )
