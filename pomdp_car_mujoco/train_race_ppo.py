"""Phase 2 Headless Parallel Self-Play PPO Trainer for 2-Car (Red & Blue) Racing.

Both Red and Blue cars share ONE GTrXL-Gated Pre-LN Causal Transformer policy
(``TransformerActorCritic``) across ``num_races`` parallel headless MuJoCo
circuits (``2 * num_races`` simultaneous agent streams).

Usage (from repository root):
    source .venv/bin/activate
    python -m pomdp_car_mujoco.train_race_ppo --iterations 400

Outputs:
    - Live terminal progress table every iteration (Return, Clean Finish %,
      Crash %, Mean Lap Progress %, Winning Lap Time, Losses, Entropy, KL, ETA)
    - Checkpoints in ``checkpoints_race/`` (``best_race_model.pt``, ``latest_race_model.pt``)
    - Plots in ``plots_race/`` (``reward_vs_iterations.png``, ``race_training_curves.png``)
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from .buffer import (  # noqa: E402
    ContextWindowBuffer,
    SequenceRolloutBuffer,
    VisionSequenceRolloutBuffer,
    compose_tokens,
)
from .model import GTrXLActorCritic, TransformerActorCritic  # noqa: E402
from .race_env import MuJoCoRacePOMDP  # noqa: E402
from .train_ppo import (  # noqa: E402
    _compute_bootstrap_values,
    _compute_truncated_final_value,
    _format_duration,
    _moving_average,
    resolve_device,
    save_checkpoint,
)


class VectorRaceEnv:
    """Synchronous vectorized wrapper over ``num_races`` N-car ``MuJoCoRacePOMDP`` arenas.

    Exposes ``num_agents = num_cars * num_races`` parallel agent slots with
    SAME_STEP auto-reset semantics matching our shared-policy PPO loop.
    """

    def __init__(self, num_races: int, env_kwargs: Dict[str, Any], seed: int) -> None:
        self.num_races = int(num_races)
        # Share a single MuJoCo offscreen Renderer (GL/EGL context) across all
        # parallel arenas to prevent Linux EGL context-switch stalls/deadlocks.
        first_env = MuJoCoRacePOMDP(**env_kwargs)
        self.envs = [first_env]
        for _ in range(1, self.num_races):
            kw = dict(env_kwargs)
            if first_env.obs_mode == "vision":
                kw["shared_renderer"] = first_env._renderer
                kw["shared_side_renderer"] = first_env._side_renderer
            self.envs.append(MuJoCoRacePOMDP(**kw))
        self.num_cars = self.envs[0].num_cars
        self.num_agents = self.num_cars * self.num_races
        self.obs_mode = self.envs[0].obs_mode
        self.image_size = self.envs[0].image_size
        self.image_height = self.envs[0].image_height
        self.image_width = self.envs[0].image_width
        self.obs_dim = self.envs[0].obs_dim
        self.raycast_obs_dim = self.envs[0].raycast_obs_dim
        self.n_front_rays = self.envs[0].n_front_rays
        self.n_side_rays = self.envs[0].n_side_rays
        self.n_rays = self.envs[0].n_rays
        self.act_dim = self.envs[0].act_dim
        self.dt = self.envs[0].dt
        self.track_length = self.envs[0].track_geom.total_length
        self.target_race_dist = self.envs[0].target_race_dist
        self._base_seed = int(seed)
        self.last_frames_u8 = np.zeros(
            (self.num_agents, 3, self.image_height, self.image_width), dtype=np.uint8
        )
        self.last_raycast_obs = np.zeros(
            (self.num_agents, self.raycast_obs_dim), dtype=np.float32
        )
        self.last_final_side_rays = np.zeros(
            (self.num_agents, self.n_side_rays), dtype=np.float32
        )

    def get_side_rays(self) -> np.ndarray:
        """Return normalized noisy side flank ray distances ``[num_agents, n_side_rays]``."""
        return self.last_raycast_obs[:, self.n_front_rays : self.n_rays].copy()

    def close(self) -> None:
        for env in self.envs:
            env.close()

    def _alloc_obs(self) -> np.ndarray:
        if self.obs_mode == "vision":
            return np.empty(
                (self.num_agents, 3, self.image_height, self.image_width), dtype=np.float32
            )
        return np.empty((self.num_agents, self.obs_dim), dtype=np.float32)

    def reset(self) -> np.ndarray:
        obs_all = self._alloc_obs()
        n = self.num_cars
        for r, env in enumerate(self.envs):
            obs_r, _ = env.reset(seed=self._base_seed + r)
            obs_all[n * r : n * (r + 1)] = obs_r
            if self.obs_mode == "vision":
                self.last_frames_u8[n * r : n * (r + 1)] = env.last_frames_u8
            self.last_raycast_obs[n * r : n * (r + 1)] = env.last_raycast_obs
        return obs_all

    def step(
        self, actions: np.ndarray
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        List[Optional[np.ndarray]],
        List[Dict[str, Any]],
    ]:
        """Step all parallel races and auto-reset only when ``info['race_over']`` is True.

        With ``continue_on_crash=True``, a single crashed car DNFs immediately
        (``terminated[car] = True``) while surviving cars keep racing to the finish!
        Post-DNF parked steps carry ``active_masks[car] = 0.0`` so PPO ignores them.
        """
        next_obs = self._alloc_obs()
        rewards = np.empty((self.num_agents,), dtype=np.float32)
        terminated = np.zeros((self.num_agents,), dtype=bool)
        truncated = np.zeros((self.num_agents,), dtype=bool)
        active_masks = np.ones((self.num_agents,), dtype=np.float32)
        final_obs: List[Optional[np.ndarray]] = [None] * self.num_agents
        completed_races: List[Dict[str, Any]] = []
        n = self.num_cars

        for r, env in enumerate(self.envs):
            lo, hi = n * r, n * (r + 1)
            obs_r, rew_r, term_r, trunc_r, info_r = env.step(actions[lo:hi])
            race_over = bool(info_r.get("race_over", np.any(term_r | trunc_r)))

            rewards[lo:hi] = rew_r
            terminated[lo:hi] = term_r
            truncated[lo:hi] = trunc_r
            active_masks[lo:hi] = info_r.get("active_mask", np.ones(n, dtype=np.float32))

            if race_over:
                for k in range(n):
                    final_obs[lo + k] = obs_r[k].copy()
                    self.last_final_side_rays[lo + k] = info_r["raycast_obs"][
                        k, env.n_front_rays : env.n_rays
                    ].copy()

                completed_races.append(
                    {
                        "winner": info_r["winner"],
                        "all_dnf": bool(info_r.get("all_dnf", False)),
                        "dnf_fraction": float(1.0 - info_r.get("alive_count", 0) / n),
                        "timeout": bool(info_r["timeout"]),
                        "steps": int(info_r["step_count"]),
                        "mean_progress_pct": float(
                            100.0 * np.mean(info_r["progress_m"]) / self.target_race_dist
                        ),
                        "max_progress_pct": float(
                            100.0 * np.max(info_r["progress_m"]) / self.target_race_dist
                        ),
                    }
                )
                reset_obs, _ = env.reset()
                next_obs[lo:hi] = reset_obs
            else:
                next_obs[lo:hi] = obs_r

            if self.obs_mode == "vision":
                self.last_frames_u8[lo:hi] = env.last_frames_u8
            self.last_raycast_obs[lo:hi] = env.last_raycast_obs

        return next_obs, rewards, terminated, truncated, active_masks, final_obs, completed_races


# ---------------------------------------------------------------------------
# Plotting Utilities (Reward vs Iterations + 4-Panel Race Dashboard)
# ---------------------------------------------------------------------------

def save_race_plots(history: List[Dict[str, Any]], plot_dir: Path) -> None:
    """Save ``reward_vs_iterations.png`` and ``race_training_curves.png``."""
    if not history:
        return
    plot_dir.mkdir(parents=True, exist_ok=True)

    iters = np.array([h["iteration"] for h in history], dtype=np.int64)
    mean_ret = np.array(
        [np.nan if h["mean_return"] is None else h["mean_return"] for h in history],
        dtype=np.float64,
    )
    finish_rate = np.array(
        [np.nan if h["finish_rate"] is None else 100.0 * h["finish_rate"] for h in history],
        dtype=np.float64,
    )
    crash_rate = np.array(
        [np.nan if h["crash_rate"] is None else 100.0 * h["crash_rate"] for h in history],
        dtype=np.float64,
    )
    mean_prog = np.array(
        [np.nan if h["mean_progress_pct"] is None else h["mean_progress_pct"] for h in history],
        dtype=np.float64,
    )
    lap_time = np.array(
        [np.nan if h["mean_lap_sec"] is None else h["mean_lap_sec"] for h in history],
        dtype=np.float64,
    )
    entropy = np.array([h["entropy"] for h in history], dtype=np.float64)
    approx_kl = np.array([h["approx_kl"] for h in history], dtype=np.float64)
    policy_loss = np.array([h.get("policy_loss", np.nan) for h in history], dtype=np.float64)
    value_loss = np.array([h.get("value_loss", np.nan) for h in history], dtype=np.float64)

    # Extract per-layer Transformer block pre-clip gradient norms (supports 2+ layers & legacy JSON)
    max_blocks = max(
        (len(h.get("block_grad_norms", [])) for h in history),
        default=0,
    )
    if max_blocks == 0 and any("grad_norm_block0" in h for h in history):
        max_blocks = 2
    block_grads: List[np.ndarray] = []
    for b_idx in range(max_blocks):
        vals = []
        for h in history:
            b_list = h.get("block_grad_norms")
            if isinstance(b_list, list) and b_idx < len(b_list):
                vals.append(float(b_list[b_idx]))
            else:
                v = h.get(f"grad_norm_block{b_idx}")
                vals.append(np.nan if v is None else float(v))
        block_grads.append(np.array(vals, dtype=np.float64))
    total_grad = np.array(
        [np.nan if h.get("grad_norm_total") is None else float(h["grad_norm_total"]) for h in history],
        dtype=np.float64,
    )
    vit_grad = np.array(
        [np.nan if h.get("grad_norm_vit") is None else float(h["grad_norm_vit"]) for h in history],
        dtype=np.float64,
    )
    aux_loss_arr = np.array(
        [np.nan if h.get("aux_loss") is None else float(h["aux_loss"]) for h in history],
        dtype=np.float64,
    )
    aux_cos_arr = np.array(
        [np.nan if h.get("aux_cosine_loss") is None else float(h["aux_cosine_loss"]) for h in history],
        dtype=np.float64,
    )
    et_std_arr = np.array(
        [np.nan if h.get("e_t_std") is None else float(h["e_t_std"]) for h in history],
        dtype=np.float64,
    )
    has_vision_panels = bool(
        np.any(np.nan_to_num(et_std_arr, nan=0.0) > 0.0)
        or np.any(np.nan_to_num(aux_loss_arr, nan=0.0) > 0.0)
        or np.any(np.nan_to_num(aux_cos_arr, nan=0.0) > 0.0)
    )

    smooth_ret = _moving_average(mean_ret, window=max(3, min(15, len(iters) // 5 + 1)))
    valid_ret = ~np.isnan(mean_ret)

    # 1. Dedicated Reward vs Iterations plot
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=140)
    if np.any(valid_ret):
        ax.plot(
            iters[valid_ret],
            mean_ret[valid_ret],
            color="#4C8BF5",
            alpha=0.35,
            linewidth=1.2,
            label="Rolling Mean Car Return",
        )
        ax.plot(
            iters[valid_ret],
            smooth_ret[valid_ret],
            color="#1A56DB",
            linewidth=2.3,
            label="Smoothed Return",
        )
        best_idx = int(np.nanargmax(mean_ret))
        ax.scatter(
            [iters[best_idx]],
            [mean_ret[best_idx]],
            color="#D97706",
            s=55,
            zorder=5,
            label=f"Best Return ({mean_ret[best_idx]:+.1f} @ iter {iters[best_idx]})",
        )
    ax.axhline(0.0, color="#6B7280", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_title("Phase 2 Multi-Car Race (Red vs Blue) — Reward vs Iterations", fontsize=13, fontweight="bold")
    ax.set_xlabel("PPO Iteration", fontsize=11)
    ax.set_ylabel("Mean Per-Car Episodic Return", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.45)
    if np.any(valid_ret):
        ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(plot_dir / "reward_vs_iterations.png")
    plt.close(fig)

    # 2. 6-Panel (3x2) or 8-Panel (4x2 for Vision) Race Dashboard
    n_rows = 4 if has_vision_panels else 3
    fig_h = 15.6 if has_vision_panels else 12.2
    fig, axes = plt.subplots(n_rows, 2, figsize=(13.5, fig_h), dpi=140)

    ax = axes[0, 0]
    if np.any(valid_ret):
        ax.plot(iters[valid_ret], mean_ret[valid_ret], color="#4C8BF5", alpha=0.35, label="Rolling Return")
        ax.plot(iters[valid_ret], smooth_ret[valid_ret], color="#1A56DB", linewidth=2.0, label="Smoothed")
        ax.legend(loc="lower right", fontsize=8.5)
    ax.axhline(0.0, color="#6B7280", linestyle="--", linewidth=0.8)
    ax.set_title("Mean Per-Car Return vs Iterations (Raw Env Scale)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Return")
    ax.grid(True, linestyle=":", alpha=0.45)

    ax = axes[0, 1]
    if np.any(~np.isnan(finish_rate)):
        ax.plot(iters, finish_rate, color="#10B981", linewidth=2.0, label="Clean 1st-Place Finish (%)")
        ax.plot(iters, crash_rate, color="#EF4444", linewidth=2.0, label="Car DNF / Crash Rate (%)")
        ax.legend(loc="center right", fontsize=8.5)
    ax.set_ylim(-5, 105)
    ax.set_title("Clean Race Finish Rate vs Car DNF Rate")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Percentage (%)")
    ax.grid(True, linestyle=":", alpha=0.45)

    ax = axes[1, 0]
    if np.any(~np.isnan(mean_prog)):
        ax.plot(iters, mean_prog, color="#3B82F6", linewidth=1.9, label="Mean Lap Progress (%)")
    ax.set_ylim(-5, 105)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Lap Progress (%)", color="#3B82F6")
    ax.tick_params(axis="y", labelcolor="#3B82F6")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax2 = ax.twinx()
    if np.any(~np.isnan(lap_time)):
        ax2.plot(iters, lap_time, color="#F59E0B", linewidth=1.8, label="Winning Lap Time (s)")
    ax2.set_ylabel("Winning Lap Time (s)", color="#F59E0B")
    ax2.tick_params(axis="y", labelcolor="#F59E0B")
    ax.set_title("Track Progress (%) & Winning Lap Time")

    ax = axes[1, 1]
    l_ent = ax.plot(iters, entropy, color="#8B5CF6", linewidth=1.8, label="Policy Entropy")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Entropy", color="#8B5CF6")
    ax.tick_params(axis="y", labelcolor="#8B5CF6")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax2 = ax.twinx()
    l_kl = ax2.plot(iters, approx_kl, color="#EC4899", linewidth=1.5, alpha=0.85, label="Approx KL")
    ax2.axhline(0.010, color="#BE185D", linestyle="--", linewidth=0.9, alpha=0.6)
    ax2.set_ylabel("Approx KL", color="#EC4899")
    ax2.tick_params(axis="y", labelcolor="#EC4899")
    lines_ek = l_ent + l_kl
    ax.legend(lines_ek, [l.get_label() for l in lines_ek], loc="upper right", fontsize=8.5)
    ax.set_title("Policy Entropy & Approximate KL Divergence")

    # Panel [2, 0]: PPO Policy Loss & Critic (Value) Loss
    ax = axes[2, 0]
    lines_loss = []
    if np.any(~np.isnan(policy_loss)):
        lines_loss += ax.plot(iters, policy_loss, color="#2563EB", linewidth=1.7, label="PPO Policy Loss")
    ax.axhline(0.0, color="#6B7280", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("PPO Policy Loss", color="#2563EB")
    ax.tick_params(axis="y", labelcolor="#2563EB")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax2 = ax.twinx()
    if np.any(~np.isnan(value_loss)):
        lines_loss += ax2.plot(iters, value_loss, color="#DC2626", linewidth=1.7, alpha=0.9, label="Critic Value Loss")
    ax2.set_ylabel("Critic Loss (Clipped SmoothL1)", color="#DC2626")
    ax2.tick_params(axis="y", labelcolor="#DC2626")
    if lines_loss:
        ax.legend(lines_loss, [l.get_label() for l in lines_loss], loc="upper right", fontsize=8.5)
    ax.set_title("PPO Policy Loss & Critic Value Loss")

    # Panel [2, 1]: Pre-Clip Gradient L2 Norms Flowing into Transformer Blocks (Layers 0 & 1)
    ax = axes[2, 1]
    block_colors = ["#0EA5E9", "#F97316", "#10B981", "#A855F7"]
    has_grad_lines = False
    for b_idx, g_arr in enumerate(block_grads):
        valid_g = ~np.isnan(g_arr)
        if np.any(valid_g):
            ax.plot(
                iters[valid_g],
                g_arr[valid_g],
                color=block_colors[b_idx % len(block_colors)],
                linewidth=1.8,
                label=f"Transformer Block {b_idx} (Layer {b_idx + 1}) Grad Norm",
            )
            has_grad_lines = True
    if np.any(np.nan_to_num(vit_grad, nan=0.0) > 0.0):
        valid_vg = ~np.isnan(vit_grad)
        ax.plot(
            iters[valid_vg],
            vit_grad[valid_vg],
            color="#10B981",
            linewidth=1.5,
            alpha=0.85,
            label="Hybrid ViT Pre-Clip Grad Norm",
        )
        has_grad_lines = True
    if np.any(~np.isnan(total_grad)):
        valid_tg = ~np.isnan(total_grad)
        ax.plot(
            iters[valid_tg],
            total_grad[valid_tg],
            color="#64748B",
            linewidth=1.2,
            alpha=0.55,
            linestyle=":",
            label="Total Policy/Trunk Pre-Clip Grad Norm",
        )
        has_grad_lines = True
    ax.axhline(0.5, color="#EF4444", linestyle="--", linewidth=0.9, alpha=0.65, label="Clip Threshold (0.5)")
    ax.set_title("Transformer Block & ViT Gradient Norms (Pre-Clip)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("L2 Gradient Norm")
    ax.grid(True, linestyle=":", alpha=0.45)
    if has_grad_lines:
        ax.legend(loc="upper right", fontsize=8.0)

    if has_vision_panels:
        # Panel [3, 0]: Auxiliary Loss (Total Weighted Aux Loss & Raw JEPA Cosine Loss)
        ax = axes[3, 0]
        lines_aux = []
        if np.any(np.nan_to_num(aux_loss_arr, nan=0.0) > 0.0):
            valid_al = ~np.isnan(aux_loss_arr)
            lines_aux += ax.plot(
                iters[valid_al],
                aux_loss_arr[valid_al],
                color="#0284C7",
                linewidth=1.8,
                label="Weighted Aux Loss (in total PPO loss)",
            )
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Weighted Aux Loss", color="#0284C7")
        ax.tick_params(axis="y", labelcolor="#0284C7")
        ax.grid(True, linestyle=":", alpha=0.45)
        if np.any(np.nan_to_num(aux_cos_arr, nan=0.0) > 0.0):
            ax2 = ax.twinx()
            valid_ac = ~np.isnan(aux_cos_arr)
            lines_aux += ax2.plot(
                iters[valid_ac],
                aux_cos_arr[valid_ac],
                color="#D97706",
                linewidth=1.7,
                alpha=0.9,
                label="JEPA Next-Latent Cosine Loss (1 - cos)",
            )
            ax2.set_ylabel("Cosine Loss (1 - cos)", color="#D97706")
            ax2.tick_params(axis="y", labelcolor="#D97706")
        if lines_aux:
            ax.legend(lines_aux, [l.get_label() for l in lines_aux], loc="upper right", fontsize=8.5)
        ax.set_title("Auxiliary Vision Loss (JEPA Cosine / Raycast / VICReg)")

        # Panel [3, 1]: ViT Embedding e_t Mean Per-Feature Batch Std (Collapse Monitor)
        ax = axes[3, 1]
        valid_es = ~np.isnan(et_std_arr)
        if np.any(valid_es):
            ax.plot(
                iters[valid_es],
                et_std_arr[valid_es],
                color="#7C3AED",
                linewidth=1.9,
                label="e_t Mean Per-Feature Batch Std",
            )
        ax.axhline(0.25, color="#10B981", linestyle="--", linewidth=1.0, alpha=0.75, label="VICReg Target Std (0.25)")
        ax.axhline(0.02, color="#EF4444", linestyle=":", linewidth=1.0, alpha=0.75, label="Collapse Warning (~0.02)")
        ax.set_title("ViT Embedding Spread: Mean Per-Feature Batch Std (e_t_std)")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Mean Feature Std Across Batch")
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Phase 2 POMDP Multi-Car Racing — Shared GTrXL Transformer-PPO", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(plot_dir / "race_training_curves.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Self-Play PPO Training Loop
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    if args.rollout_steps % args.ctx_len != 0:
        raise ValueError(
            f"--rollout-steps ({args.rollout_steps}) must be divisible by --ctx-len ({args.ctx_len})"
        )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)

    # Auto-assign separate checkpoint & plot folders per (track, num_cars, obs_mode, aux)
    is_vision = args.obs_mode == "vision"
    vision_pano = bool(is_vision and args.vision_pano)
    vision_side_rays = bool(is_vision and args.vision_side_rays)
    image_width = (2 * args.image_size) if vision_pano else args.image_size
    vision_grid_size = (8, 16) if vision_pano else 8
    aux_suffix = ""
    if is_vision:
        aux_suffix = "_vision_pano" if vision_pano else "_vision"
        if vision_side_rays:
            aux_suffix += "_sideray"
        if args.aux_raycast:
            aux_suffix += "_auxray"
        if args.aux_next_latent:
            aux_suffix += "_auxlat"
    default_tag = f"{args.track}_{args.num_cars}cars{aux_suffix}"
    save_dir = Path(args.save_dir if args.save_dir is not None else f"checkpoints_race_{default_tag}")
    plot_dir = Path(args.plot_dir if args.plot_dir is not None else f"plots_race_{default_tag}")
    save_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    sensor_noise = not args.no_sensor_noise
    torque_control = not args.velocity_control
    speed_mean = args.speed_mean if args.speed_mean is not None else (5.5 if torque_control else 3.8)
    speed_std = args.speed_std
    action_repeat = args.action_repeat if args.action_repeat is not None else (2 if is_vision else 1)
    target_kl = args.target_kl if args.target_kl is not None else (0.015 if is_vision else 0.010)

    if args.max_steps is not None:
        max_steps = args.max_steps
    elif args.track == "split_circuit":
        max_steps = 2400 // action_repeat
    elif args.track == "mega_circuit":
        max_steps = 1600 // action_repeat
    else:
        max_steps = 800 // action_repeat

    env_kwargs = {
        "track": args.track,
        "num_cars": args.num_cars,
        "n_rays": args.n_rays,
        "ray_cutoff": args.ray_cutoff,
        "side_ray_cutoff": args.side_ray_cutoff,
        "target_laps": args.laps,
        "max_steps": max_steps,
        "start_mode": args.start_mode,
        "sensor_noise": sensor_noise,
        "sensor_noise_std": args.sensor_noise_std,
        "first_place_prize": args.first_place_prize,
        "losing_penalty": args.losing_penalty,
        "lead_reward": args.lead_reward,
        "trail_penalty": args.trail_penalty,
        "overtake_bonus": args.overtake_bonus,
        "overtaken_penalty": args.overtaken_penalty,
        "crash_penalty": args.crash_penalty,
        "car_collision_penalty": args.car_collision_penalty,
        "torque_control": torque_control,
        "speed_mean": speed_mean,
        "speed_std": speed_std,
        "continue_on_crash": not args.stop_on_crash,
        "obs_mode": args.obs_mode,
        "image_size": args.image_size,
        "vision_pano": vision_pano,
        "action_repeat": action_repeat,
    }
    vec_env = VectorRaceEnv(num_races=args.num_races, env_kwargs=env_kwargs, seed=args.seed)
    num_agents = vec_env.num_agents
    vision_side_dim = vec_env.n_side_rays if vision_side_rays else 0
    obs_dim = (args.vision_embed_dim + vision_side_dim) if is_vision else vec_env.obs_dim
    act_dim = vec_env.act_dim
    gated = not args.no_gated
    aux_raycast_dim = vec_env.n_rays if (is_vision and args.aux_raycast) else 0
    use_aux_next_latent = bool(is_vision and args.aux_next_latent)

    config: Dict[str, Any] = {
        "phase": 2,
        "track": args.track,
        "num_cars": args.num_cars,
        "obs_mode": args.obs_mode,
        "image_size": args.image_size,
        "image_width": image_width,
        "vision_pano": vision_pano,
        "vision_side_rays": vision_side_rays,
        "vision_side_dim": vision_side_dim,
        "vision_grid_size": list(vision_grid_size) if isinstance(vision_grid_size, tuple) else vision_grid_size,
        "action_repeat": action_repeat,
        "vision_embed_dim": args.vision_embed_dim,
        "detach_critic": bool(args.detach_critic),
        "aux_raycast": bool(args.aux_raycast and is_vision),
        "aux_raycast_dim": aux_raycast_dim,
        "aux_next_latent": use_aux_next_latent,
        "n_rays": args.n_rays,
        "n_side_rays": vec_env.envs[0].n_side_rays,
        "ray_cutoff": args.ray_cutoff,
        "side_ray_cutoff": args.side_ray_cutoff,
        "torque_control": torque_control,
        "max_speed": speed_mean,
        "speed_mean": speed_mean,
        "speed_std": speed_std,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "ctx_len": args.ctx_len,
        "d_model": args.d_model,
        "n_layers": args.n_layers,
        "n_heads": args.n_heads,
        "gated": gated,
        "gate_bias": args.gate_bias,
        "laps": args.laps,
        "start_mode": args.start_mode,
        "sensor_noise": sensor_noise,
        "sensor_noise_std": args.sensor_noise_std,
        "max_steps": max_steps,
        "reward_scale": args.reward_scale,
        "log_std_min": args.log_std_min,
        "vf_coef": args.vf_coef,
        "vf_clip_eps": args.vf_clip_eps,
        "actor_init_gain": 0.10 if args.detach_critic else 0.01,
        "overtake_bonus": args.overtake_bonus,
        "overtaken_penalty": args.overtaken_penalty,
    }

    model = GTrXLActorCritic(
        obs_dim=obs_dim,
        act_dim=act_dim,
        ctx_len=args.ctx_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        gated=gated,
        gate_bias=args.gate_bias,
        log_std_min=args.log_std_min,
        obs_mode=args.obs_mode,
        image_size=args.image_size,
        image_width=image_width,
        vision_embed_dim=args.vision_embed_dim,
        vision_side_dim=vision_side_dim,
        vision_grid_size=vision_grid_size,
        detach_critic=args.detach_critic,
        aux_raycast_dim=aux_raycast_dim,
        aux_next_latent=use_aux_next_latent,
    ).to(device)

    # Only optimize trainable parameters (excludes frozen EMA target_vit!)
    # Split into 3 independent gradient-clipping groups so large ViT or Critic
    # gradients can never shrink GTrXL + Actor gradients!
    base_params = [
        p for n, p in model.named_parameters() if n != "actor_log_std" and p.requires_grad
    ]
    critic_params = [
        p for n, p in model.named_parameters() if n.startswith("critic.") and p.requires_grad
    ]
    vit_params = [
        p for n, p in model.named_parameters() if n.startswith("vision_encoder.") and p.requires_grad
    ]
    gtrxl_actor_params = [
        p
        for n, p in model.named_parameters()
        if (not n.startswith("critic."))
        and (not n.startswith("vision_encoder."))
        and p.requires_grad
    ]
    optimizer = torch.optim.Adam(
        [
            {"params": base_params, "lr": args.lr, "lr_scale": 1.0},
            {"params": [model.actor_log_std], "lr": args.lr * 1.5, "lr_scale": 1.5},
        ],
        eps=1e-5,
    )

    start_iter = 1
    total_agent_steps = 0
    best_mean_return = -float("inf")
    history: List[Dict[str, Any]] = []

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        # Clamp resumed actor_log_std to the new floor so sigma >= exp(log_std_min) immediately
        with torch.no_grad():
            model.actor_log_std.data.clamp_(model.log_std_min, model.log_std_max)
        ckpt_reward_scale = float(ckpt.get("config", {}).get("reward_scale", 1.0))
        scale_changed = abs(ckpt_reward_scale - args.reward_scale) > 1e-6
        if args.reset_optimizer or scale_changed:
            reason = (
                f"reward_scale changed ({ckpt_reward_scale} -> {args.reward_scale})"
                if scale_changed
                else "--reset-optimizer"
            )
            print(
                f"[Note] Resetting Adam optimizer state ({reason}); critic will "
                f"recalibrate to scaled returns over the first few iterations."
            )
        elif "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                for pg in optimizer.param_groups:
                    pg["lr"] = args.lr * pg.get("lr_scale", 1.0)
            except ValueError:
                print("[Note] Checkpoint optimizer layout differed; starting fresh Adam state.")
        start_iter = int(ckpt.get("iteration", 0)) + 1
        total_agent_steps = int(ckpt.get("total_steps", 0))
        hist_path = save_dir / "training_history.json"
        if hist_path.exists():
            history = json.loads(hist_path.read_text())
        print(f"Resumed race checkpoint from {args.resume} (iter {start_iter})")

    n_params = sum(p.numel() for p in model.parameters())
    steps_per_iter = num_agents * args.rollout_steps
    chunks_per_iter = num_agents * (args.rollout_steps // args.ctx_len)

    print("=" * 112)
    print(f" Phase 2: POMDP {args.num_cars}-Car Racing — Headless Shared GTrXL Transformer-PPO")
    print("=" * 112)
    print(
        f" Track: {args.track} ({vec_env.track_length:.1f} m/lap x {args.laps} lap, max_steps={max_steps}) | "
        f"Races: {args.num_races} x {args.num_cars} cars = {num_agents} agents | Spawn: {args.start_mode} | "
        f"Noise: {'sigma=' + str(args.sensor_noise_std) if sensor_noise else 'OFF'}"
    )
    print(
        f" Model: {'GTrXL-Gated' if gated else 'Pre-LN'} L={args.n_layers}, d={args.d_model}, "
        f"heads={args.n_heads}, K={args.ctx_len} | Params: {n_params:,} | "
        f"Token={model.token_dim} ([o_t:{obs_dim}, a_prev:2, r_prev:1])"
    )
    print(
        f" Rewards: 1st=+{args.first_place_prize:.0f} | Loss=-{args.losing_penalty:.0f} | "
        f"Overtake=+{args.overtake_bonus:.0f}/-{args.overtaken_penalty:.0f} | "
        f"Lead=+{args.lead_reward:.2f}/s | Trail=-{args.trail_penalty:.2f}/s | "
        f"WallCrash=-{args.crash_penalty:.0f} | CarCrash=-{args.car_collision_penalty:.0f}"
    )
    print(
        f" Sensors: front_range={args.ray_cutoff:.1f}m ({args.n_rays} rays) | "
        f"side_range={args.side_ray_cutoff:.1f}m ({vec_env.envs[0].n_side_rays} rays) | "
        f"Drive: {'TORQUE' if torque_control else 'VELOCITY'} speed~N({speed_mean:.1f}, {speed_std:.2f}) m/s | "
        f"DNF={'continue' if not args.stop_on_crash else 'stop'}"
    )
    print(
        f" PPO Stability: reward_scale={args.reward_scale:.3f} (r/{1.0/args.reward_scale:.0f}) | "
        f"vf_coef={args.vf_coef:.2f}, vf_clip={args.vf_clip_eps:.2f}, detach_critic={args.detach_critic} (actor_gain={model.actor_init_gain:.2f}) | "
        f"log_std_min={args.log_std_min:.2f} (sigma>={np.exp(args.log_std_min):.3f}) | "
        f"lr={args.lr:.1e}->{'OFF' if args.no_lr_anneal else f'{args.lr*args.min_lr_ratio:.1e}'} | "
        f"target_kl={target_kl:.3f} (per-mb 1.5x break)"
    )
    if is_vision:
        aux_desc = []
        if aux_raycast_dim > 0:
            aux_desc.append(f"aux_raycast({aux_raycast_dim}d, w={args.aux_raycast_coef})")
        if use_aux_next_latent:
            aux_desc.append(f"JEPA aux_next_latent(cosine, w={args.aux_coef}, ema_tau={args.ema_tau})")
        grid_desc = f"{vision_grid_size[0]}x{vision_grid_size[1]}" if isinstance(vision_grid_size, tuple) else f"{vision_grid_size}x{vision_grid_size}"
        pano_desc = " [Left|Front|Right 198deg pano]" if vision_pano else ""
        side_desc = f" + {vision_side_dim} side flank rays (±75/90/105°, {args.side_ray_cutoff:.1f}m)" if vision_side_dim > 0 else ""
        print(
            f" Vision POMDP: RGB {args.image_size}x{image_width}x3{pano_desc} (action_repeat={action_repeat}, dt={vec_env.dt:.2f}s) -> "
            f"HybridViT(embed={args.vision_embed_dim}, {grid_desc} tokens){side_desc} -> GTrXL | Aux: {', '.join(aux_desc) if aux_desc else 'OFF (pure RL)'}"
        )
    else:
        print(
            f" POMDP Split: True state = MuJoCo qpos({13 * args.num_cars})+qvel({12 * args.num_cars})+track | "
            f"Obs({obs_dim}) = {args.n_rays} front + {vec_env.envs[0].n_side_rays} side noisy rays + is_car flags "
            f"+ near/far lookahead + gap + lap% [NO vel/yaw_rate/steer]"
        )
    print(f" Checkpoints -> {save_dir.resolve()} | Plots -> {plot_dir.resolve()}")
    print("=" * 144)
    print(
        f"{'Iter':>9} | {'AgentStp':>9} | {'FPS':>5} | {'Return':>8} | "
        f"{'Fin%':>5} | {'Crsh%':>5} | {'Prog%':>5} | {'LapS':>5} | "
        f"{'PLoss':>7} | {'VLoss':>6} | {'Ent':>5} | {'KL':>7} | {'G0/G1':>9}"
        + (f" | {'AuxCos':>6} | {'eStd':>5}" if is_vision else "")
        + f" | {'ETA':>7}"
    )
    print("-" * 144)

    ctx_buf = ContextWindowBuffer(num_agents, args.ctx_len, obs_dim, act_dim)
    if is_vision:
        rollout_buf: Any = VisionSequenceRolloutBuffer(
            args.rollout_steps,
            num_agents,
            image_size=args.image_size,
            image_width=image_width,
            act_dim=act_dim,
            ray_target_dim=aux_raycast_dim,
            side_ray_dim=vision_side_dim,
        )
    else:
        rollout_buf = SequenceRolloutBuffer(args.rollout_steps, num_agents, model.token_dim, act_dim)

    obs = vec_env.reset()
    prev_action = np.zeros((num_agents, act_dim), dtype=np.float32)
    prev_reward = np.zeros((num_agents,), dtype=np.float32)

    car_ep_returns = np.zeros((num_agents,), dtype=np.float64)
    recent_returns: Deque[float] = deque(maxlen=args.stat_window * 2)
    recent_finishes: Deque[float] = deque(maxlen=args.stat_window)
    recent_crashes: Deque[float] = deque(maxlen=args.stat_window)
    recent_prog_pct: Deque[float] = deque(maxlen=args.stat_window)
    recent_lap_sec: Deque[float] = deque(maxlen=args.stat_window)

    train_start_time = time.perf_counter()
    last_metrics: Dict[str, Any] = {}
    current_iter = start_iter - 1

    try:
        for iteration in range(start_iter, args.iterations + 1):
            current_iter = iteration
            iter_start = time.perf_counter()
            rollout_buf.reset()
            model.eval()

            # 1. Headless Self-Play Rollout Collection
            for _step in range(args.rollout_steps):
                if is_vision:
                    curr_frames_u8 = vec_env.last_frames_u8.copy()
                    curr_side_rays = vec_env.get_side_rays() if vision_side_dim > 0 else None
                    curr_rays_gt = (
                        vec_env.last_raycast_obs[:, :aux_raycast_dim].copy()
                        if aux_raycast_dim > 0
                        else None
                    )
                    with torch.no_grad():
                        frames_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                        e_t, _ = model.encode_vision(frames_t, return_attn=False)
                        obs_feat = e_t.cpu().numpy().astype(np.float32)
                    if curr_side_rays is not None:
                        obs_feat = np.concatenate([obs_feat, curr_side_rays], axis=-1)
                    step_tokens = ctx_buf.push_token(obs_feat, prev_action, prev_reward)
                else:
                    step_tokens = ctx_buf.push_token(obs, prev_action, prev_reward)

                tokens_t, dones_t = ctx_buf.get_tensors(device)
                act_t, logp_t, val_t, _ = model.act(tokens_t, dones_t, deterministic=False)

                raw_actions = act_t.cpu().numpy().astype(np.float32)
                clipped_actions = np.clip(raw_actions, -1.0, 1.0)
                log_probs_np = logp_t.cpu().numpy().astype(np.float32)
                values_np = val_t.cpu().numpy().astype(np.float32)

                next_obs, rewards_np, term_np, trunc_np, active_np, final_obs, completed_races = vec_env.step(
                    clipped_actions
                )
                done_np = term_np | trunc_np
                # Scale rewards for Critic/GAE stability (returns stay in ~[-10, +10])
                # while keeping reported Return metrics in raw unscaled env units.
                rewards_scaled = rewards_np * args.reward_scale

                # Bootstrap critic value on truncated steps (e.g., timeout)
                trunc_bootstrap = np.zeros((num_agents,), dtype=np.float32)
                for a in range(num_agents):
                    if active_np[a] > 0.5 and trunc_np[a] and not term_np[a] and final_obs[a] is not None:
                        if is_vision:
                            with torch.no_grad():
                                f_t = torch.as_tensor(final_obs[a][None, ...], dtype=torch.float32, device=device)
                                fe_t, _ = model.encode_vision(f_t, return_attn=False)
                                final_feat = fe_t[0].cpu().numpy().astype(np.float32)
                            if vision_side_dim > 0:
                                final_feat = np.concatenate([final_feat, vec_env.last_final_side_rays[a]], axis=-1)
                        else:
                            final_feat = final_obs[a]
                        trunc_bootstrap[a] = _compute_truncated_final_value(
                            model=model,
                            ctx_buf=ctx_buf,
                            env_idx=a,
                            final_obs=final_feat,
                            action_clipped=clipped_actions[a],
                            reward=float(rewards_scaled[a]),
                            device=device,
                        )

                # Isolate both episode ends AND inactive post-DNF steps in the attention mask
                ctx_buf.mark_step_done(done_np | (active_np < 0.5))
                if is_vision:
                    rollout_buf.add(
                        frames_u8=curr_frames_u8,
                        prev_action=prev_action,
                        prev_reward=prev_reward,
                        actions=raw_actions,
                        log_probs=log_probs_np,
                        values=values_np,
                        rewards=rewards_scaled,
                        dones=done_np | (active_np < 0.5),
                        terminateds=term_np,
                        trunc_bootstrap_values=trunc_bootstrap,
                        active_masks=active_np,
                        raycast_targets=curr_rays_gt,
                        side_rays=curr_side_rays,
                    )
                else:
                    rollout_buf.add(
                        tokens=step_tokens,
                        actions=raw_actions,
                        log_probs=log_probs_np,
                        values=values_np,
                        rewards=rewards_scaled,
                        dones=done_np | (active_np < 0.5),
                        terminateds=term_np,
                        trunc_bootstrap_values=trunc_bootstrap,
                        active_masks=active_np,
                    )

                car_ep_returns += rewards_np * active_np
                for a in range(num_agents):
                    if active_np[a] > 0.5 and done_np[a]:
                        recent_returns.append(float(car_ep_returns[a]))
                        car_ep_returns[a] = 0.0

                for race_info in completed_races:
                    finished_clean = race_info["winner"] is not None
                    recent_finishes.append(1.0 if finished_clean else 0.0)
                    recent_crashes.append(race_info["dnf_fraction"])
                    recent_prog_pct.append(race_info["mean_progress_pct"])
                    if finished_clean:
                        recent_lap_sec.append(race_info["steps"] * vec_env.dt)

                prev_action = clipped_actions.copy()
                prev_reward = rewards_scaled.copy()
                reset_prev = done_np | (active_np < 0.5)
                if np.any(reset_prev):
                    prev_action[reset_prev] = 0.0
                    prev_reward[reset_prev] = 0.0

                obs = next_obs
                total_agent_steps += int(np.sum(active_np > 0.5))

            # 2. Compute GAE
            if is_vision:
                with torch.no_grad():
                    e_last, _ = model.encode_vision(
                        torch.as_tensor(obs, dtype=torch.float32, device=device), return_attn=False
                    )
                    last_feat = e_last.cpu().numpy().astype(np.float32)
                if vision_side_dim > 0:
                    last_feat = np.concatenate([last_feat, vec_env.get_side_rays()], axis=-1)
            else:
                last_feat = obs
            last_values = _compute_bootstrap_values(
                model, ctx_buf, last_feat, prev_action, prev_reward, device
            )
            rollout_buf.compute_gae(last_values, gamma=args.gamma, gae_lambda=args.gae_lambda)

            # CRITICAL KL-STABILITY FIX: Recompute baseline log_probs on the exact
            # length-K chunks at theta_old BEFORE any gradient step! This eliminates
            # phantom chunk-boundary positional KL spikes so KL measures 100% pure update drift.
            model.eval()
            with torch.no_grad():
                n_chunks_env = args.rollout_steps // args.ctx_len
                total_chunks = num_agents * n_chunks_env
                done_chunks = np.ascontiguousarray(
                    np.swapaxes(rollout_buf.dones, 0, 1).reshape(total_chunks, args.ctx_len)
                )
                act_chunks = np.ascontiguousarray(
                    np.swapaxes(rollout_buf.actions, 0, 1).reshape(total_chunks, args.ctx_len, act_dim)
                )
                if is_vision:
                    frame_chunks = np.ascontiguousarray(
                        np.swapaxes(rollout_buf.frames, 0, 1).reshape(
                            total_chunks, args.ctx_len, 3, rollout_buf.image_height, rollout_buf.image_width
                        )
                    )
                    ar_chunks = np.ascontiguousarray(
                        np.swapaxes(rollout_buf.prev_ar, 0, 1).reshape(
                            total_chunks, args.ctx_len, act_dim + 1
                        )
                    )
                    side_chunks = (
                        np.ascontiguousarray(
                            np.swapaxes(rollout_buf.side_rays, 0, 1).reshape(
                                total_chunks, args.ctx_len, vision_side_dim
                            )
                        )
                        if rollout_buf.side_rays is not None
                        else None
                    )
                    ref_parts: List[np.ndarray] = []
                    for c0 in range(0, total_chunks, args.minibatch_chunks):
                        c1 = min(c0 + args.minibatch_chunks, total_chunks)
                        f_mb = torch.as_tensor(frame_chunks[c0:c1], dtype=torch.float32, device=device) * (1.0 / 255.0)
                        s_mb = (
                            torch.as_tensor(side_chunks[c0:c1], dtype=torch.float32, device=device)
                            if side_chunks is not None
                            else None
                        )
                        lp_c, _, _ = model.evaluate_vision_sequences(
                            f_mb,
                            torch.as_tensor(ar_chunks[c0:c1], dtype=torch.float32, device=device),
                            torch.as_tensor(done_chunks[c0:c1], dtype=torch.float32, device=device),
                            torch.as_tensor(act_chunks[c0:c1], dtype=torch.float32, device=device),
                            side_rays=s_mb,
                        )
                        ref_parts.append(lp_c.cpu().numpy())
                    ref_logp_np = np.concatenate(ref_parts, axis=0).reshape(num_agents, args.rollout_steps)
                else:
                    tok_chunks = np.ascontiguousarray(
                        np.swapaxes(rollout_buf.tokens, 0, 1).reshape(total_chunks, args.ctx_len, model.token_dim)
                    )
                    ref_logp, _, _ = model.evaluate_sequences(
                        torch.as_tensor(tok_chunks, dtype=torch.float32, device=device),
                        torch.as_tensor(done_chunks, dtype=torch.float32, device=device),
                        torch.as_tensor(act_chunks, dtype=torch.float32, device=device),
                    )
                    ref_logp_np = ref_logp.cpu().numpy().reshape(num_agents, args.rollout_steps)
                rollout_buf.log_probs[:] = np.swapaxes(ref_logp_np, 0, 1)

            # 3. PPO Update: Linear LR/Entropy Anneal, Clipped Huber Critic,
            #    Active Mask, Per-Minibatch Target-KL Guard & Per-Layer Grad Tracking
            total_run_iters = max(1, args.iterations - start_iter)
            frac = 1.0 - (iteration - start_iter) / total_run_iters if args.iterations > start_iter else 1.0
            if not args.no_lr_anneal and args.iterations > start_iter:
                curr_lr = args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * frac)
                for pg in optimizer.param_groups:
                    pg["lr"] = curr_lr * pg.get("lr_scale", 1.0)
            curr_ent_coef = args.ent_coef if args.no_ent_anneal else (args.ent_coef * frac)

            model.train()
            if model.target_vit is not None:
                model.target_vit.eval()
            pg_losses: List[float] = []
            vf_losses: List[float] = []
            aux_losses: List[float] = []
            aux_cos_losses: List[float] = []
            et_stds: List[float] = []
            entropies: List[float] = []
            approx_kls: List[float] = []
            block_grad_hist: List[List[float]] = [[] for _ in range(len(model.blocks))]
            vit_grad_hist: List[float] = []
            total_grad_hist: List[float] = []
            kl_early_stopped = False

            for _epoch in range(args.ppo_epochs):
                epoch_kls: List[float] = []
                for mb in rollout_buf.iter_minibatches(args.ctx_len, args.minibatch_chunks, device):
                    mask = mb.active_masks
                    mask_sum = mask.sum().clamp_min(1.0)
                    if float(mask.sum().item()) < 4.0:
                        continue

                    e_seq: Optional[torch.Tensor] = None
                    z_seq: Optional[torch.Tensor] = None
                    if is_vision:
                        # Always return (e_seq, z_seq) in vision mode for e_t_std collapse logging & aux heads
                        new_logp, entropy, new_values, e_seq, z_seq = model.evaluate_vision_sequences(
                            mb.frames, mb.prev_ar, mb.dones, mb.actions, return_latents=True, side_rays=mb.side_rays
                        )
                    else:
                        new_logp, entropy, new_values = model.evaluate_sequences(
                            mb.tokens, mb.dones, mb.actions
                        )
                    # Normalize advantages over ACTIVE transitions only
                    adv_mean = (mb.advantages * mask).sum() / mask_sum
                    adv_var = (((mb.advantages - adv_mean) ** 2) * mask).sum() / mask_sum
                    adv = (mb.advantages - adv_mean) / (torch.sqrt(adv_var) + 1e-8)

                    log_ratio = new_logp - mb.log_probs
                    ratio = torch.exp(log_ratio)
                    with torch.no_grad():
                        kl = float(((((ratio - 1.0) - log_ratio) * mask).sum() / mask_sum).item())

                    # Per-minibatch KL guard: catches spikes BEFORE overwriting weights
                    if target_kl > 0.0 and kl > 1.5 * target_kl:
                        approx_kls.append(kl)
                        epoch_kls.append(kl)
                        entropies.append(float(((entropy * mask).sum() / mask_sum).item()))
                        kl_early_stopped = True
                        break

                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                    policy_loss = -(torch.min(surr1, surr2) * mask).sum() / mask_sum

                    # Clipped SmoothL1 (Huber) critic loss on scaled returns (~[-10, +10])
                    v_loss_unclipped = F.smooth_l1_loss(new_values, mb.returns, beta=1.0, reduction="none")
                    if args.vf_clip_eps > 0.0:
                        v_pred_clipped = mb.values + torch.clamp(
                            new_values - mb.values, -args.vf_clip_eps, args.vf_clip_eps
                        )
                        v_loss_clipped = F.smooth_l1_loss(
                            v_pred_clipped, mb.returns, beta=1.0, reduction="none"
                        )
                        v_err = torch.max(v_loss_unclipped, v_loss_clipped)
                    else:
                        v_err = v_loss_unclipped
                    value_loss = (v_err * mask).sum() / mask_sum
                    entropy_mean = (entropy * mask).sum() / mask_sum

                    # Task 4 optional auxiliary CV supervision losses
                    aux_loss_total = torch.tensor(0.0, device=device)
                    aux_cos_val = 0.0
                    if is_vision and aux_raycast_dim > 0 and e_seq is not None and mb.raycast_targets is not None:
                        pred_rays = model.predict_aux_raycast(e_seq)
                        ray_err = F.smooth_l1_loss(
                            pred_rays, mb.raycast_targets, beta=0.1, reduction="none"
                        ).mean(dim=-1)
                        aux_ray_loss = (ray_err * mask).sum() / mask_sum
                        aux_loss_total = aux_loss_total + args.aux_raycast_coef * aux_ray_loss

                    if is_vision and use_aux_next_latent and e_seq is not None and z_seq is not None and e_seq.shape[1] > 1:
                        # JEPA-style cosine prediction against frozen EMA target_vit(I_{t+1})
                        pred_e_next = model.predict_aux_next_latent(z_seq[:, :-1, :], mb.actions[:, :-1, :])
                        target_e_next = model.encode_target_vision(mb.frames[:, 1:, ...])
                        valid_next = mask[:, :-1] * (1.0 - mb.dones[:, :-1]) * mask[:, 1:]
                        valid_sum = valid_next.sum().clamp_min(1.0)
                        cos_err = 1.0 - F.cosine_similarity(pred_e_next, target_e_next, dim=-1)
                        aux_cos_loss = (cos_err * valid_next).sum() / valid_sum
                        aux_cos_val = float(aux_cos_loss.item())
                        aux_loss_total = aux_loss_total + args.aux_coef * aux_cos_loss

                    if is_vision and e_seq is not None:
                        e_active = e_seq[mask > 0.5]
                        if e_active.shape[0] > 2:
                            per_dim_std = torch.sqrt(e_active.var(dim=0, unbiased=False) + 1e-4)
                            et_stds.append(float(per_dim_std.mean().detach().item()))
                            # VICReg variance hinge prevents JEPA representation collapse (keeps e_t_std >= var_target)
                            if use_aux_next_latent and args.var_reg_coef > 0.0:
                                var_hinge = F.relu(args.var_target - per_dim_std).mean()
                                aux_loss_total = aux_loss_total + args.var_reg_coef * var_hinge

                    loss = policy_loss + args.vf_coef * value_loss - curr_ent_coef * entropy_mean + aux_loss_total
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()

                    # Record pre-clip L2 gradient norms flowing into each Transformer block (& ViT)
                    with torch.no_grad():
                        for b_idx, block in enumerate(model.blocks):
                            b_sq = 0.0
                            for p in block.parameters():
                                if p.grad is not None:
                                    b_sq += float(p.grad.detach().pow(2).sum().item())
                            block_grad_hist[b_idx].append(float(np.sqrt(b_sq)))
                        if model.vision_encoder is not None:
                            v_sq = 0.0
                            for p in model.vision_encoder.parameters():
                                if p.grad is not None:
                                    v_sq += float(p.grad.detach().pow(2).sum().item())
                            vit_grad_hist.append(float(np.sqrt(v_sq)))

                    # Independent 3-group gradient clipping (ViT | GTrXL+Actor | Critic)
                    # prevents large ViT or Critic grad norms from shrinking GTrXL/Actor!
                    if is_vision or args.detach_critic:
                        total_gn = float(
                            nn.utils.clip_grad_norm_(gtrxl_actor_params, args.max_grad_norm).item()
                        )
                        if vit_params:
                            nn.utils.clip_grad_norm_(vit_params, args.max_grad_norm)
                        if critic_params:
                            nn.utils.clip_grad_norm_(critic_params, args.max_grad_norm)
                    else:
                        total_gn = float(
                            nn.utils.clip_grad_norm_(
                                [p for p in model.parameters() if p.requires_grad],
                                args.max_grad_norm,
                            ).item()
                        )
                    total_grad_hist.append(total_gn)
                    optimizer.step()

                    # EMA update for JEPA target ViT once after every optimizer.step()
                    if use_aux_next_latent:
                        model.update_target_vit(tau=args.ema_tau)

                    # Keep underlying log_std parameter inside [log_std_min, log_std_max]
                    # so Adam momentum cannot push it below the clamp floor.
                    with torch.no_grad():
                        model.actor_log_std.data.clamp_(model.log_std_min, model.log_std_max)

                    pg_losses.append(float(policy_loss.item()))
                    vf_losses.append(float(value_loss.item()))
                    aux_losses.append(float(aux_loss_total.item()))
                    aux_cos_losses.append(aux_cos_val)
                    entropies.append(float(entropy_mean.item()))
                    approx_kls.append(kl)
                    epoch_kls.append(kl)

                if kl_early_stopped or (
                    target_kl > 0.0 and epoch_kls and float(np.mean(epoch_kls)) > target_kl
                ):
                    break

            # 4. Log Progress, Checkpoint & Plot
            iter_time = max(1e-6, time.perf_counter() - iter_start)
            fps = steps_per_iter / iter_time
            elapsed = time.perf_counter() - train_start_time
            eta_sec = (elapsed / (iteration - start_iter + 1)) * (args.iterations - iteration)

            mean_ret = float(np.mean(recent_returns)) if recent_returns else None
            fin_rate = float(np.mean(recent_finishes)) if recent_finishes else None
            crsh_rate = float(np.mean(recent_crashes)) if recent_crashes else None
            prog_pct = float(np.mean(recent_prog_pct)) if recent_prog_pct else None
            lap_sec = float(np.mean(recent_lap_sec)) if recent_lap_sec else None
            mean_block_grads = [
                round(float(np.mean(g_list)), 4) if g_list else 0.0
                for g_list in block_grad_hist
            ]
            mean_total_grad = round(float(np.mean(total_grad_hist)), 4) if total_grad_hist else 0.0

            last_metrics = {
                "iteration": iteration,
                "total_steps": total_agent_steps,
                "fps": round(fps, 1),
                "mean_return": None if mean_ret is None else round(mean_ret, 3),
                "finish_rate": None if fin_rate is None else round(fin_rate, 4),
                "crash_rate": None if crsh_rate is None else round(crsh_rate, 4),
                "mean_progress_pct": None if prog_pct is None else round(prog_pct, 2),
                "mean_lap_sec": None if lap_sec is None else round(lap_sec, 2),
                "policy_loss": round(float(np.mean(pg_losses)) if pg_losses else 0.0, 5),
                "value_loss": round(float(np.mean(vf_losses)) if vf_losses else 0.0, 4),
                "aux_loss": round(float(np.mean(aux_losses)) if aux_losses else 0.0, 4),
                "aux_cosine_loss": round(float(np.mean(aux_cos_losses)) if aux_cos_losses else 0.0, 4),
                "e_t_std": round(float(np.mean(et_stds)) if et_stds else 0.0, 4),
                "entropy": round(float(np.mean(entropies)) if entropies else 0.0, 4),
                "approx_kl": round(float(np.mean(approx_kls)) if approx_kls else 0.0, 5),
                "block_grad_norms": mean_block_grads,
                "grad_norm_block0": mean_block_grads[0] if len(mean_block_grads) > 0 else 0.0,
                "grad_norm_block1": mean_block_grads[1] if len(mean_block_grads) > 1 else 0.0,
                "grad_norm_vit": round(float(np.mean(vit_grad_hist)), 4) if vit_grad_hist else 0.0,
                "grad_norm_total": mean_total_grad,
            }
            history.append(last_metrics)

            saved_best = False
            if mean_ret is not None and len(recent_returns) >= num_agents and mean_ret > best_mean_return:
                best_mean_return = mean_ret
                save_checkpoint(
                    save_dir / "best_race_model.pt",
                    model,
                    optimizer,
                    iteration,
                    total_agent_steps,
                    config,
                    last_metrics,
                )
                saved_best = True

            if iteration % args.save_interval == 0 or iteration == args.iterations:
                save_checkpoint(
                    save_dir / "latest_race_model.pt",
                    model,
                    optimizer,
                    iteration,
                    total_agent_steps,
                    config,
                    last_metrics,
                )
                save_checkpoint(
                    save_dir / f"iter_{iteration:04d}.pt",
                    model,
                    optimizer,
                    iteration,
                    total_agent_steps,
                    config,
                    last_metrics,
                )
                (save_dir / "training_history.json").write_text(json.dumps(history, indent=2))

            if iteration % args.plot_interval == 0 or iteration == args.iterations:
                save_race_plots(history, plot_dir)

            if iteration % args.log_interval == 0 or iteration == args.iterations or saved_best:
                ret_s = f"{mean_ret:+8.2f}" if mean_ret is not None else f"{'n/a':>8}"
                fin_s = f"{100.0 * fin_rate:4.0f}%" if fin_rate is not None else f"{'n/a':>5}"
                cr_s = f"{100.0 * crsh_rate:4.0f}%" if crsh_rate is not None else f"{'n/a':>5}"
                pr_s = f"{prog_pct:4.0f}%" if prog_pct is not None else f"{'n/a':>5}"
                lp_s = f"{lap_sec:4.1f}s" if lap_sec is not None else f"{'n/a':>5}"
                star = " *BEST" if saved_best else ""
                g0 = last_metrics["grad_norm_block0"]
                g1 = last_metrics["grad_norm_block1"]
                g_str = f"{g0:4.2f}/{g1:4.2f}"
                if is_vision:
                    aux_disp = last_metrics["aux_cosine_loss"] if use_aux_next_latent else last_metrics["aux_loss"]
                    aux_s = f" | {aux_disp:6.4f} | {last_metrics['e_t_std']:5.3f}"
                else:
                    aux_s = ""
                print(
                    f"{iteration:4d}/{args.iterations:<4d} | "
                    f"{total_agent_steps:9,d} | "
                    f"{fps:5.0f} | "
                    f"{ret_s} | "
                    f"{fin_s} | "
                    f"{cr_s} | "
                    f"{pr_s} | "
                    f"{lp_s} | "
                    f"{last_metrics['policy_loss']:+7.4f} | "
                    f"{last_metrics['value_loss']:6.3f} | "
                    f"{last_metrics['entropy']:5.2f} | "
                    f"{last_metrics['approx_kl']:7.4f} | "
                    f"{g_str:>9}{aux_s} | "
                    f"{_format_duration(eta_sec):>7}{star}",
                    flush=True,
                )

    except KeyboardInterrupt:
        print("\n[Interrupted] Saving latest race checkpoint, history, and reward plots...")
    finally:
        vec_env.close()
        if current_iter >= start_iter:
            save_checkpoint(
                save_dir / "latest_race_model.pt",
                model,
                optimizer,
                current_iter,
                total_agent_steps,
                config,
                last_metrics,
            )
            (save_dir / "training_history.json").write_text(json.dumps(history, indent=2))
            save_race_plots(history, plot_dir)
            print("=" * 112)
            print(f" Race training finished at iteration {current_iter} ({total_agent_steps:,} agent steps).")
            print(f" Latest weights : {(save_dir / 'latest_race_model.pt').resolve()}")
            if (save_dir / "best_race_model.pt").exists():
                print(f" Best weights   : {(save_dir / 'best_race_model.pt').resolve()} (return {best_mean_return:+.2f})")
            print(f" Reward plot    : {(plot_dir / 'reward_vs_iterations.png').resolve()}")
            print(f" Full dashboard : {(plot_dir / 'race_training_curves.png').resolve()}")
            print("=" * 112)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2 Headless Self-Play PPO Trainer for 2-Car (Red & Blue) Racing."
    )
    parser.add_argument(
        "--track",
        type=str,
        default="mega_circuit",
        choices=["grand_prix", "oval", "mega_circuit", "split_circuit"],
    )
    parser.add_argument("--num-cars", type=int, default=4, help="Number of cars racing simultaneously per arena (>= 2).")
    parser.add_argument("--num-races", type=int, default=2, help="Parallel race arenas (total agents = num_races * num_cars).")
    parser.add_argument("--laps", type=int, default=1, help="Laps required to win 1st place.")
    # Vision observation mode & auxiliary CV experiments
    parser.add_argument("--obs-mode", type=str, default="raycast", choices=["raycast", "vision"], help="Observation mode: raycast (default baseline) or egocentric RGB vision.")
    parser.add_argument("--image-size", type=int, default=64, choices=[64, 84], help="Camera frame height in vision mode (64 or 84; width is 2x when --vision-pano is enabled).")
    parser.add_argument("--vision-pano", action="store_true", help="3-camera horizontal panorama [Left|Front|Right] (~198 deg FOV, H x 2H stitched RGB, 8x16 ViT grid).")
    parser.add_argument("--vision-side-rays", action="store_true", help="Fast hybrid blind-spot radar: append 6 noisy side flank distances (±75°, ±90°, ±105°, 4m) to GTrXL token alongside front RGB ViT e_t (zero extra renders).")
    parser.add_argument("--action-repeat", type=int, default=None, help="Control repeats per rendered frame (default: 2 in vision mode, 1 in raycast mode).")
    parser.add_argument("--vision-embed-dim", type=int, default=64, choices=[64, 128], help="HybridViTEncoder output embedding size e_t (64 or 128).")
    parser.add_argument("--detach-critic", action="store_true", help="Detach temporal latent z_t into critic head so value spikes cannot scramble ViT/GTrXL.")
    parser.add_argument("--aux-raycast", action="store_true", help="Task 4A: Auxiliary MLP head on e_t predicting ground-truth raycasts.")
    parser.add_argument("--aux-raycast-coef", type=float, default=0.5, help="Weight for --aux-raycast loss (default: 0.5).")
    parser.add_argument("--aux-next-latent", action="store_true", help="JEPA-style EMA target-ViT next-latent cosine loss (zero raycasts).")
    parser.add_argument("--aux-coef", "--aux-next-latent-coef", dest="aux_coef", type=float, default=0.15, help="Weight for JEPA --aux-next-latent cosine loss (default: 0.15).")
    parser.add_argument("--ema-tau", type=float, default=0.99, help="EMA momentum tau for JEPA target_vit update (default: 0.99).")
    parser.add_argument("--var-reg-coef", type=float, default=0.05, help="VICReg variance-hinge weight on e_t to prevent JEPA collapse (default: 0.05).")
    parser.add_argument("--var-target", type=float, default=0.25, help="Minimum per-dim batch std target for VICReg variance hinge (default: 0.25).")
    parser.add_argument("--n-rays", type=int, default=15)
    parser.add_argument("--ray-cutoff", type=float, default=8.0, help="Front sensor detection range in meters (default: 8.0).")
    parser.add_argument("--side-ray-cutoff", type=float, default=4.0, help="Side flank sensor detection range in meters (default: 4.0).")
    parser.add_argument("--velocity-control", action="store_true", help="Use velocity servos instead of torque (<motor>) drive.")
    parser.add_argument("--speed-mean", type=float, default=None, help="Mean per-car max speed mu in m/s (default: 5.5 torque, 3.8 velocity).")
    parser.add_argument("--speed-std", type=float, default=0.75, help="Std dev sigma of randomized per-car max speed in m/s (0 = equal speeds).")
    parser.add_argument("--stop-on-crash", action="store_true", help="End entire race when 1 car crashes (default: crashed car DNFs, survivors keep racing).")
    parser.add_argument("--max-steps", type=int, default=None, help="Max steps per race (default: 1600 on mega_circuit, 800 otherwise).")
    parser.add_argument("--start-mode", type=str, default="rolling", choices=["rolling", "grid", "demo"])

    # Sensor noise (enabled by default to prevent overfitting)
    parser.add_argument("--no-sensor-noise", action="store_true", help="Disable sensor noise.")
    parser.add_argument("--sensor-noise-std", type=float, default=0.02, help="Gaussian noise std on normalized rays.")

    # Race reward structure (no negative trailing cycle; 1st >> clean finish >> collision >> wall crash)
    parser.add_argument("--first-place-prize", type=float, default=150.0, help="1st place winner bonus.")
    parser.add_argument("--losing-penalty", type=float, default=20.0, help="Non-winner finish penalty (strictly << crash_penalty).")
    parser.add_argument("--lead-reward", type=float, default=0.08, help="Continuous per-step bonus while in 1st place.")
    parser.add_argument("--trail-penalty", type=float, default=0.0, help="Continuous per-step penalty while NOT in 1st (default 0.0 to prevent rage-quit).")
    parser.add_argument("--overtake-bonus", type=float, default=15.0, help="Immediate bonus for cleanly passing a live rival (+1.2m hysteresis).")
    parser.add_argument("--overtaken-penalty", type=float, default=6.0, help="Penalty when cleanly passed by a live rival.")
    parser.add_argument("--crash-penalty", type=float, default=150.0, help="Wall crash / DNF penalty.")
    parser.add_argument("--car-collision-penalty", type=float, default=80.0, help="Car-to-car collision penalty.")

    # GTrXL Transformer architecture (same defaults as Phase 1)
    parser.add_argument("--ctx-len", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--no-gated", action="store_true")
    parser.add_argument("--gate-bias", type=float, default=0.5, help="Initial GTrXL GRU gate bias (default: 0.5 => ~38% open at init).")

    # PPO hyperparameters
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-chunks", type=int, default=32)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument(
        "--reward-scale",
        type=float,
        default=0.05,
        help="Constant reward multiplier for Critic/GAE stability (default: 0.05 = r/20 so returns stay in ~[-10,+10]).",
    )
    parser.add_argument("--vf-coef", type=float, default=0.25, help="Critic loss weight (default: 0.25 to protect shared trunk).")
    parser.add_argument(
        "--vf-clip-eps",
        type=float,
        default=0.5,
        help="PPO value-function clip epsilon on scaled returns (0 disables value clipping).",
    )
    parser.add_argument(
        "--log-std-min",
        type=float,
        default=-2.5,
        help="Lower clamp floor for Gaussian actor_log_std (default: -2.5 => sigma >= 0.082).",
    )
    parser.add_argument("--ent-coef", type=float, default=0.001)
    parser.add_argument("--no-ent-anneal", action="store_true")
    parser.add_argument("--lr", type=float, default=5e-5, help="Initial Adam learning rate (linearly annealed by default).")
    parser.add_argument("--no-lr-anneal", action="store_true")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="Final LR fraction for linear decay (default: 0.1).")
    parser.add_argument("--target-kl", type=float, default=None, help="Per-minibatch KL guard (default: 0.015 in vision mode, 0.010 in raycast mode).")
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--reset-optimizer", action="store_true", help="Reset Adam state when resuming from a checkpoint.")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "auto", "mps", "cuda"])
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Checkpoint directory (default: checkpoints_race_<track>_<num_cars>cars).",
    )
    parser.add_argument(
        "--plot-dir",
        type=str,
        default=None,
        help="Plot directory (default: plots_race_<track>_<num_cars>cars).",
    )
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--save-interval", type=int, default=25)
    parser.add_argument("--plot-interval", type=int, default=10)
    parser.add_argument("--stat-window", type=int, default=40)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--plot-only", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.plot_only:
        hist_path = Path(args.plot_only)
        hist = json.loads(hist_path.read_text())
        out_dir = Path(args.plot_dir) if args.plot_dir is not None else hist_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        save_race_plots(hist, out_dir)
        print(f"Regenerated race plots from {args.plot_only} -> {out_dir.resolve()}")
        return
    train(args)


if __name__ == "__main__":
    main()
