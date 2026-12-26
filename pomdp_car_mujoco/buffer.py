"""Sequence-aware rolling context buffer and PPO rollout buffer with GAE.

Why Two Buffer Classes?
-----------------------
1. ``ContextWindowBuffer`` (online inference & rollout collection):
   Maintains the rolling ring/sliding window of the last ``K = ctx_len`` tokens
   ``[o_t, a_{t-1}, r_{t-1}]`` and ``done`` flags for each parallel environment.
   At episode start (or before K real steps have elapsed), empty slots carry
   ``done = 1.0`` so ``build_causal_episode_mask`` completely prevents the
   Transformer from attending to padding or prior episodes.

2. ``SequenceRolloutBuffer`` (offline PPO optimization after collecting T steps):
   Stores contiguous ``[T, N, ...]`` rollouts, computes Generalized Advantage
   Estimation (GAE) with exact termination vs. truncation handling, and slices
   each environment's trajectory into contiguous chunks of length ``ctx_len``
   (shape ``[num_chunks, ctx_len, ...]``) for parallel Causal Transformer PPO
   mini-batch updates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Tuple

import numpy as np
import torch


def compose_tokens(
    obs: np.ndarray,
    prev_action: np.ndarray,
    prev_reward: np.ndarray,
) -> np.ndarray:
    """Concatenate ``[o_t, a_{t-1}, r_{t-1}]`` into a Transformer input token.

    Args:
        obs:         Shape ``[..., obs_dim]``
        prev_action: Shape ``[..., act_dim]`` (zeroed right after an episode reset)
        prev_reward: Shape ``[...]`` or ``[..., 1]`` (zeroed right after reset)

    Returns:
        Float32 array of shape ``[..., obs_dim + act_dim + 1]``.
    """
    obs_f = np.asarray(obs, dtype=np.float32)
    act_f = np.asarray(prev_action, dtype=np.float32)
    rew_f = np.asarray(prev_reward, dtype=np.float32)
    if rew_f.ndim == obs_f.ndim - 1:
        rew_f = rew_f[..., None]
    return np.concatenate([obs_f, act_f, rew_f], axis=-1)


class ContextWindowBuffer:
    """Rolling K-step context buffer per parallel environment.

    Alignment Invariant (matches ``build_causal_episode_mask`` 100%):
        - ``self.tokens[:, -1, :]`` holds the CURRENT step's token ``[o_t, a_{t-1}, r_{t-1}]``.
        - ``self.dones[:, m] == 1.0`` means an episode ended *after* slot ``m``,
          blocking any later slot ``i > m`` from attending to ``j <= m``.
        - Unused leading slots are initialized with ``dones = 1.0``, so they are
          strictly masked out until overwritten by real steps from the current episode.
    """

    def __init__(
        self,
        num_envs: int,
        ctx_len: int,
        obs_dim: int,
        act_dim: int,
    ) -> None:
        self.num_envs = int(num_envs)
        self.ctx_len = int(ctx_len)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.token_dim = self.obs_dim + self.act_dim + 1

        self.tokens = np.zeros(
            (self.num_envs, self.ctx_len, self.token_dim), dtype=np.float32
        )
        # Initialize all slots with done=1.0 so empty padding slots are isolated
        self.dones = np.ones((self.num_envs, self.ctx_len), dtype=np.float32)

    def reset_all(self) -> None:
        """Clear all history across all parallel environments."""
        self.tokens.fill(0.0)
        self.dones.fill(1.0)

    def push_token(
        self,
        obs: np.ndarray,
        prev_action: np.ndarray,
        prev_reward: np.ndarray,
    ) -> np.ndarray:
        """Shift the window left by 1 and insert the new current-step token at ``-1``.

        Also sets ``self.dones[:, -1] = 0.0`` because the current step has not
        ended yet while the policy selects ``a_t``.

        Returns:
            The newly composed token array of shape ``[num_envs, token_dim]``.
        """
        new_tokens = compose_tokens(obs, prev_action, prev_reward)

        if self.ctx_len > 1:
            self.tokens[:, :-1, :] = self.tokens[:, 1:, :]
            self.dones[:, :-1] = self.dones[:, 1:]

        self.tokens[:, -1, :] = new_tokens
        self.dones[:, -1] = 0.0
        return new_tokens

    def mark_step_done(self, dones: np.ndarray) -> None:
        """Record which environments ended their episode on the step just taken."""
        self.dones[:, -1] = np.asarray(dones, dtype=np.float32)

    def get_tensors(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(tokens, dones)`` tensors on ``device`` for ``model.act()``."""
        tokens_t = torch.as_tensor(self.tokens, dtype=torch.float32, device=device)
        dones_t = torch.as_tensor(self.dones, dtype=torch.float32, device=device)
        return tokens_t, dones_t


@dataclass
class RolloutMiniBatch:
    """One shuffled mini-batch of contiguous length-K chunks for PPO updates."""

    tokens: torch.Tensor        # [B, K, token_dim]
    dones: torch.Tensor         # [B, K]
    actions: torch.Tensor       # [B, K, act_dim]
    log_probs: torch.Tensor     # [B, K]
    values: torch.Tensor        # [B, K]
    advantages: torch.Tensor    # [B, K]
    returns: torch.Tensor       # [B, K]
    active_masks: torch.Tensor  # [B, K] (1.0 for active steps, 0.0 for post-DNF idle steps)


class SequenceRolloutBuffer:
    """Contiguous rollout buffer supporting GAE and length-K chunk slicing.

    Shapes stored across ``T = rollout_steps`` and ``N = num_envs``:
        - ``tokens``:      ``[T, N, token_dim]``
        - ``actions``:     ``[T, N, act_dim]``
        - ``log_probs``:   ``[T, N]``
        - ``values``:      ``[T, N]``
        - ``rewards``:     ``[T, N]``
        - ``dones``:       ``[T, N]``  (terminated OR truncated)
        - ``terminateds``: ``[T, N]``  (strictly terminated: crash or goal)
        - ``trunc_bootstrap_values``: ``[T, N]`` (critic estimate on final_obs when truncated)
    """

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        token_dim: int,
        act_dim: int,
    ) -> None:
        self.rollout_steps = int(rollout_steps)
        self.num_envs = int(num_envs)
        self.token_dim = int(token_dim)
        self.act_dim = int(act_dim)

        self.tokens = np.zeros((rollout_steps, num_envs, token_dim), dtype=np.float32)
        self.actions = np.zeros((rollout_steps, num_envs, act_dim), dtype=np.float32)
        self.log_probs = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.values = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.rewards = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.dones = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.terminateds = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.trunc_bootstrap_values = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.active_masks = np.ones((rollout_steps, num_envs), dtype=np.float32)

        self.advantages = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.returns = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.ptr: int = 0

    def reset(self) -> None:
        """Reset write pointer for the next rollout collection."""
        self.ptr = 0
        self.trunc_bootstrap_values.fill(0.0)
        self.active_masks.fill(1.0)

    def add(
        self,
        tokens: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        terminateds: np.ndarray,
        trunc_bootstrap_values: np.ndarray | None = None,
        active_masks: np.ndarray | None = None,
    ) -> None:
        """Store one vectorized step across all ``num_envs`` environments."""
        if self.ptr >= self.rollout_steps:
            raise RuntimeError(
                f"SequenceRolloutBuffer overflow (ptr={self.ptr}, max={self.rollout_steps})"
            )
        t = self.ptr
        self.tokens[t] = tokens
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.values[t] = values
        self.rewards[t] = rewards
        self.dones[t] = dones.astype(np.float32)
        self.terminateds[t] = terminateds.astype(np.float32)
        if trunc_bootstrap_values is not None:
            self.trunc_bootstrap_values[t] = trunc_bootstrap_values
        if active_masks is not None:
            self.active_masks[t] = active_masks.astype(np.float32)
        self.ptr += 1

    def compute_gae(
        self,
        last_values: np.ndarray,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        """Compute Generalized Advantage Estimation (GAE) backward in time.

        Termination vs. Truncation Handling (critical RL detail):
            - If ``terminated[t] == 1`` (crash or goal reached):
                * The MDP truly ended -> bootstrap value = 0.0.
                * GAE recursion resets -> ``non_done = 0.0``.
            - If ``truncated[t] == 1`` (hit 600-step time limit, not crashed):
                * The car could have kept driving -> bootstrap from the
                  terminal state's value estimate ``trunc_bootstrap_values[t]``.
                * GAE recursion STILL resets -> ``non_done = 0.0`` so the next
                  episode's rewards never leak backward across the reset!
            - Otherwise (episode continues to step ``t + 1``):
                * Bootstrap from ``values[t + 1]`` (or ``last_values`` at ``t = T - 1``).
                * Continue GAE recursion -> ``non_done = 1.0``.
        """
        if self.ptr != self.rollout_steps:
            raise RuntimeError(
                f"Cannot compute GAE before buffer is full ({self.ptr}/{self.rollout_steps})"
            )

        gae = np.zeros(self.num_envs, dtype=np.float32)
        for t in reversed(range(self.rollout_steps)):
            next_val_cont = last_values if t == self.rollout_steps - 1 else self.values[t + 1]

            done_t = self.dones[t]             # 1.0 if terminated OR truncated
            term_t = self.terminateds[t]       # 1.0 if strictly terminated
            trunc_only_t = done_t * (1.0 - term_t)

            # Select proper bootstrap value for each env:
            #   - continuing: next_val_cont
            #   - truncated:  trunc_bootstrap_values[t]
            #   - terminated: 0.0
            bootstrap_val = (
                (1.0 - done_t) * next_val_cont
                + trunc_only_t * self.trunc_bootstrap_values[t]
            )

            non_done = 1.0 - done_t
            act_t = self.active_masks[t]
            delta = self.rewards[t] + gamma * bootstrap_val - self.values[t]
            gae = act_t * (delta + gamma * gae_lambda * non_done * gae)
            self.advantages[t] = gae

        self.returns = self.advantages + self.values

    def iter_minibatches(
        self,
        ctx_len: int,
        minibatch_chunks: int,
        device: torch.device,
    ) -> Iterator[RolloutMiniBatch]:
        """Slice rollouts into contiguous chunks of length ``ctx_len`` and shuffle.

        Reshaping logic:
            ``[T, N, ...]`` --transpose--> ``[N, T, ...]``
            --reshape--> ``[N * (T // ctx_len), ctx_len, ...]``

        Every single transition in the rollout is covered exactly once per epoch,
        preserving temporal order inside every length-``ctx_len`` chunk.
        """
        if self.rollout_steps % ctx_len != 0:
            raise ValueError(
                f"rollout_steps ({self.rollout_steps}) must be divisible by ctx_len ({ctx_len})"
            )

        chunks_per_env = self.rollout_steps // ctx_len
        total_chunks = self.num_envs * chunks_per_env

        def _to_chunks(arr: np.ndarray) -> np.ndarray:
            # Move env axis first so each env's time steps stay contiguous
            transposed = np.swapaxes(arr, 0, 1)  # [N, T, ...]
            new_shape = (total_chunks, ctx_len) + arr.shape[2:]
            return np.ascontiguousarray(transposed.reshape(new_shape))

        c_tokens = _to_chunks(self.tokens)          # [M, K, token_dim]
        c_dones = _to_chunks(self.dones)            # [M, K]
        c_actions = _to_chunks(self.actions)        # [M, K, act_dim]
        c_log_probs = _to_chunks(self.log_probs)    # [M, K]
        c_values = _to_chunks(self.values)          # [M, K]
        c_advantages = _to_chunks(self.advantages)  # [M, K]
        c_returns = _to_chunks(self.returns)        # [M, K]
        c_active = _to_chunks(self.active_masks)    # [M, K]

        perm = np.random.permutation(total_chunks)
        for start in range(0, total_chunks, minibatch_chunks):
            idx = perm[start : start + minibatch_chunks]
            yield RolloutMiniBatch(
                tokens=torch.as_tensor(c_tokens[idx], dtype=torch.float32, device=device),
                dones=torch.as_tensor(c_dones[idx], dtype=torch.float32, device=device),
                actions=torch.as_tensor(c_actions[idx], dtype=torch.float32, device=device),
                log_probs=torch.as_tensor(c_log_probs[idx], dtype=torch.float32, device=device),
                values=torch.as_tensor(c_values[idx], dtype=torch.float32, device=device),
                advantages=torch.as_tensor(c_advantages[idx], dtype=torch.float32, device=device),
                returns=torch.as_tensor(c_returns[idx], dtype=torch.float32, device=device),
                active_masks=torch.as_tensor(c_active[idx], dtype=torch.float32, device=device),
            )


@dataclass
class VisionRolloutMiniBatch:
    """One shuffled mini-batch of contiguous length-K RGB vision chunks for PPO."""

    frames: torch.Tensor                  # [B, K, 3, H, W] float32 in [0, 1]
    prev_ar: torch.Tensor                 # [B, K, act_dim + 1]
    dones: torch.Tensor                   # [B, K]
    actions: torch.Tensor                 # [B, K, act_dim]
    log_probs: torch.Tensor               # [B, K]
    values: torch.Tensor                  # [B, K]
    advantages: torch.Tensor              # [B, K]
    returns: torch.Tensor                 # [B, K]
    active_masks: torch.Tensor            # [B, K]
    raycast_targets: torch.Tensor | None  # [B, K, ray_dim] or None
    side_rays: torch.Tensor | None = None # [B, K, side_dim] or None


class VisionSequenceRolloutBuffer:
    """Contiguous vision rollout buffer storing compact uint8 RGB frames + GAE.

    Storing raw frames as ``uint8`` keeps RAM footprint small (e.g., 128 x 4 x 3 x 64 x 64
    is only ~6 MB) and converts to normalized ``float32 / 255.0`` per minibatch on device.
    """

    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        image_size: int,
        act_dim: int,
        ray_target_dim: int = 0,
        image_width: int | None = None,
        side_ray_dim: int = 0,
    ) -> None:
        self.rollout_steps = int(rollout_steps)
        self.num_envs = int(num_envs)
        self.image_size = int(image_size)
        self.image_height = int(image_size)
        self.image_width = int(image_width) if image_width is not None else int(image_size)
        self.act_dim = int(act_dim)
        self.ray_target_dim = int(ray_target_dim)
        self.side_ray_dim = int(side_ray_dim)

        self.frames = np.zeros(
            (rollout_steps, num_envs, 3, self.image_height, self.image_width), dtype=np.uint8
        )
        self.prev_ar = np.zeros((rollout_steps, num_envs, act_dim + 1), dtype=np.float32)
        self.raycast_targets = (
            np.zeros((rollout_steps, num_envs, self.ray_target_dim), dtype=np.float32)
            if self.ray_target_dim > 0
            else None
        )
        self.side_rays = (
            np.zeros((rollout_steps, num_envs, self.side_ray_dim), dtype=np.float32)
            if self.side_ray_dim > 0
            else None
        )
        self.actions = np.zeros((rollout_steps, num_envs, act_dim), dtype=np.float32)
        self.log_probs = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.values = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.rewards = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.dones = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.terminateds = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.trunc_bootstrap_values = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.active_masks = np.ones((rollout_steps, num_envs), dtype=np.float32)

        self.advantages = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.returns = np.zeros((rollout_steps, num_envs), dtype=np.float32)
        self.ptr: int = 0

    def reset(self) -> None:
        self.ptr = 0
        self.trunc_bootstrap_values.fill(0.0)
        self.active_masks.fill(1.0)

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
        raycast_targets: np.ndarray | None = None,
        side_rays: np.ndarray | None = None,
    ) -> None:
        if self.ptr >= self.rollout_steps:
            raise RuntimeError(
                f"VisionSequenceRolloutBuffer overflow (ptr={self.ptr}, max={self.rollout_steps})"
            )
        t = self.ptr
        self.frames[t] = frames_u8
        self.prev_ar[t, :, : self.act_dim] = prev_action
        self.prev_ar[t, :, self.act_dim] = prev_reward
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.values[t] = values
        self.rewards[t] = rewards
        self.dones[t] = dones.astype(np.float32)
        self.terminateds[t] = terminateds.astype(np.float32)
        if trunc_bootstrap_values is not None:
            self.trunc_bootstrap_values[t] = trunc_bootstrap_values
        if active_masks is not None:
            self.active_masks[t] = active_masks.astype(np.float32)
        if self.raycast_targets is not None and raycast_targets is not None:
            self.raycast_targets[t] = raycast_targets
        if self.side_rays is not None and side_rays is not None:
            self.side_rays[t] = side_rays
        self.ptr += 1

    def compute_gae(
        self,
        last_values: np.ndarray,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        if self.ptr != self.rollout_steps:
            raise RuntimeError(
                f"Cannot compute GAE before buffer is full ({self.ptr}/{self.rollout_steps})"
            )
        gae = np.zeros(self.num_envs, dtype=np.float32)
        for t in reversed(range(self.rollout_steps)):
            next_val_cont = last_values if t == self.rollout_steps - 1 else self.values[t + 1]
            done_t = self.dones[t]
            term_t = self.terminateds[t]
            trunc_only_t = done_t * (1.0 - term_t)
            bootstrap_val = (
                (1.0 - done_t) * next_val_cont
                + trunc_only_t * self.trunc_bootstrap_values[t]
            )
            non_done = 1.0 - done_t
            act_t = self.active_masks[t]
            delta = self.rewards[t] + gamma * bootstrap_val - self.values[t]
            gae = act_t * (delta + gamma * gae_lambda * non_done * gae)
            self.advantages[t] = gae
        self.returns = self.advantages + self.values

    def iter_minibatches(
        self,
        ctx_len: int,
        minibatch_chunks: int,
        device: torch.device,
    ) -> Iterator[VisionRolloutMiniBatch]:
        if self.rollout_steps % ctx_len != 0:
            raise ValueError(
                f"rollout_steps ({self.rollout_steps}) must be divisible by ctx_len ({ctx_len})"
            )
        chunks_per_env = self.rollout_steps // ctx_len
        total_chunks = self.num_envs * chunks_per_env

        def _to_chunks(arr: np.ndarray) -> np.ndarray:
            transposed = np.swapaxes(arr, 0, 1)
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
        c_rays = _to_chunks(self.raycast_targets) if self.raycast_targets is not None else None
        c_side = _to_chunks(self.side_rays) if self.side_rays is not None else None

        perm = np.random.permutation(total_chunks)
        for start in range(0, total_chunks, minibatch_chunks):
            idx = perm[start : start + minibatch_chunks]
            frames_t = torch.as_tensor(c_frames[idx], dtype=torch.float32, device=device) * (1.0 / 255.0)
            yield VisionRolloutMiniBatch(
                frames=frames_t,
                prev_ar=torch.as_tensor(c_prev_ar[idx], dtype=torch.float32, device=device),
                dones=torch.as_tensor(c_dones[idx], dtype=torch.float32, device=device),
                actions=torch.as_tensor(c_actions[idx], dtype=torch.float32, device=device),
                log_probs=torch.as_tensor(c_log_probs[idx], dtype=torch.float32, device=device),
                values=torch.as_tensor(c_values[idx], dtype=torch.float32, device=device),
                advantages=torch.as_tensor(c_advantages[idx], dtype=torch.float32, device=device),
                returns=torch.as_tensor(c_returns[idx], dtype=torch.float32, device=device),
                active_masks=torch.as_tensor(c_active[idx], dtype=torch.float32, device=device),
                raycast_targets=(
                    torch.as_tensor(c_rays[idx], dtype=torch.float32, device=device)
                    if c_rays is not None
                    else None
                ),
                side_rays=(
                    torch.as_tensor(c_side[idx], dtype=torch.float32, device=device)
                    if c_side is not None
                    else None
                ),
            )
