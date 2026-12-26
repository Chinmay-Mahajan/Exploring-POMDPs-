"""Pure-Vision GTrXL-PPO Trainer with Minimal Linear Geometry Head (``aux_geom_head``).

Architecture:
    RGB Front Cam (64x64) -> HybridViTEncoder -> e_t -> GTrXL -> z_t
                                                                 ├──> Actor Head (train + eval)
                                                                 ├──> Critic Head (train only, detached)
                                                                 └──> nn.Linear(d_model, num_rays + 2) (train only)

Key Spec Features:
1. One strictly linear auxiliary head on post-GTrXL ``z_t`` predicting privileged
   ``target_geom = [rays / max_ray_dist, v / v_max, w / w_max]`` via MSE loss
   (masked to active / non-crashed steps, weighted by ``--aux-geom-coef 0.2``).
2. Combined with JEPA EMA next-latent cosine loss + VICReg variance hinge.
3. Strict per-minibatch KL early stop (``approx_kl > target_kl``, default ``0.010``).
4. LR schedule: constant ``5e-5`` until ``--lr-decay-start 150``, then cosine/linear
   decay down to ``--lr-end 1e-5``.
5. Logs ``aux_geom_loss``, ``clipfrac``, ``max_minibatch_kl``, ``throttle_std``,
   and ``steer_std`` every iteration.
6. Checkpoints store ``aux_geom_head`` separately from ``model_state_dict`` so
   ``eval_race_view``, ``eval_vision_probes``, and ``eval_fixed_seeds`` drop it
   automatically at eval time with zero raycasts queried.

Usage:
    source .venv/bin/activate
    python -m experiments.vision_aux_geom.train --iterations 400 --device auto
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pomdp_car_mujoco.buffer import ContextWindowBuffer  # noqa: E402
from pomdp_car_mujoco.train_ppo import (  # noqa: E402
    _compute_bootstrap_values,
    _compute_truncated_final_value,
    _format_duration,
    _moving_average,
    resolve_device,
)
from pomdp_car_mujoco.train_race_ppo import VectorRaceEnv  # noqa: E402

from experiments.vision_aux_geom.buffer_aux_geom import (  # noqa: E402
    AuxGeomVisionRolloutBuffer,
)
from experiments.vision_aux_geom.model_aux_geom import (  # noqa: E402
    AuxGeomGTrXLActorCritic,
    save_aux_geom_checkpoint,
)


def _collect_geom_targets(
    vec_env: VectorRaceEnv,
    v_max: float = 8.0,
    w_max: float = 4.0,
) -> np.ndarray:
    """Collect privileged ``[rays (21), v/v_max, w/w_max, nearest_wall/ray_cutoff]`` during training ONLY.

    Layout (24 dims when ``num_rays = 21``):
      - ``[0 : num_rays]``   : exact noiseless ray distances normalized to ``[0, 1]`` by ray_cutoffs
      - ``[num_rays]``       : ``v / v_max`` (forward linear speed)
      - ``[num_rays + 1]``   : ``w / w_max`` (yaw angular velocity)
      - ``[num_rays + 2]``   : ``nearest_wall / ray_cutoff`` (direct 24th target matching probe!)
    """
    n_rays = vec_env.n_rays
    out = np.zeros((vec_env.num_agents, n_rays + 3), dtype=np.float32)
    n_cars = vec_env.num_cars
    inv_v = 1.0 / max(float(v_max), 1e-6)
    inv_w = 1.0 / max(float(w_max), 1e-6)

    for r, env in enumerate(vec_env.envs):
        base = r * n_cars
        cutoffs = env.ray_cutoffs
        inv_wall_cut = 1.0 / max(float(env.ray_cutoff), 1e-6)
        for i in range(n_cars):
            if not env.alive[i]:
                continue
            rays_norm = np.clip(env.last_raw_rays[i] / cutoffs, 0.0, 1.0)
            _, _, yaw = env._get_car_pose_2d(i)
            vadr = env.free_qvel_adrs[i]
            vx = float(env.data.qvel[vadr])
            vy = float(env.data.qvel[vadr + 1])
            wz = float(env.data.qvel[vadr + 5])
            fwd_v = vx * math.cos(yaw) + vy * math.sin(yaw)
            nearest_wall_norm = float(np.clip(env.last_min_wall_dist[i] * inv_wall_cut, 0.0, 1.0))

            out[base + i, :n_rays] = rays_norm
            out[base + i, n_rays] = float(np.clip(fwd_v * inv_v, -1.5, 1.5))
            out[base + i, n_rays + 1] = float(np.clip(wz * inv_w, -2.0, 2.0))
            out[base + i, n_rays + 2] = nearest_wall_norm
    return out


def _compute_scheduled_lr(
    iteration: int,
    total_iters: int,
    lr_start: float,
    lr_end: float,
    decay_start: int,
    decay_type: str,
) -> float:
    """Hold ``lr_start`` until ``decay_start``, then cosine/linear decay to ``lr_end``."""
    if decay_type == "none" or iteration <= decay_start or total_iters <= decay_start:
        return float(lr_start)
    prog = min(1.0, max(0.0, (iteration - decay_start) / max(1, total_iters - decay_start)))
    if decay_type == "cosine":
        mult = 0.5 * (1.0 + math.cos(math.pi * prog))
    else:
        mult = 1.0 - prog
    return float(lr_end + (lr_start - lr_end) * mult)


def save_aux_geom_plots(history: List[Dict[str, Any]], plot_dir: Path) -> None:
    """Save 8-panel training dashboard highlighting aux_geom_loss, KL/clipfrac, and action stds."""
    if not history:
        return
    plot_dir.mkdir(parents=True, exist_ok=True)

    iters = np.array([h["iteration"] for h in history], dtype=np.int64)
    mean_ret = np.array(
        [np.nan if h.get("mean_return") is None else h["mean_return"] for h in history],
        dtype=np.float64,
    )
    fin_pct = np.array(
        [np.nan if h.get("finish_rate") is None else 100.0 * h["finish_rate"] for h in history],
        dtype=np.float64,
    )
    crsh_pct = np.array(
        [np.nan if h.get("crash_rate") is None else 100.0 * h["crash_rate"] for h in history],
        dtype=np.float64,
    )
    prog_pct = np.array(
        [np.nan if h.get("mean_progress_pct") is None else h["mean_progress_pct"] for h in history],
        dtype=np.float64,
    )
    aux_geom = np.array([h.get("aux_geom_loss", np.nan) for h in history], dtype=np.float64)
    aux_cos = np.array([h.get("aux_cosine_loss", np.nan) for h in history], dtype=np.float64)
    e_std = np.array([h.get("e_t_std", np.nan) for h in history], dtype=np.float64)
    clipfrac = np.array([h.get("clipfrac", np.nan) for h in history], dtype=np.float64)
    max_kl = np.array([h.get("max_minibatch_kl", np.nan) for h in history], dtype=np.float64)
    mean_kl = np.array([h.get("approx_kl", np.nan) for h in history], dtype=np.float64)
    thr_std = np.array([h.get("throttle_std", np.nan) for h in history], dtype=np.float64)
    str_std = np.array([h.get("steer_std", np.nan) for h in history], dtype=np.float64)
    g0 = np.array([h.get("grad_norm_block0", np.nan) for h in history], dtype=np.float64)
    g1 = np.array([h.get("grad_norm_block1", np.nan) for h in history], dtype=np.float64)
    g_vit = np.array([h.get("grad_norm_vit", np.nan) for h in history], dtype=np.float64)
    lrs = np.array([h.get("lr", np.nan) for h in history], dtype=np.float64)

    fig, axes = plt.subplots(4, 2, figsize=(13.5, 16.0), dpi=140)
    valid_ret = ~np.isnan(mean_ret)
    smooth_ret = _moving_average(mean_ret, window=max(3, min(15, len(iters) // 5 + 1)))

    # [0,0] Return
    ax = axes[0, 0]
    if np.any(valid_ret):
        ax.plot(iters[valid_ret], mean_ret[valid_ret], color="#4C8BF5", alpha=0.35, label="Rolling Return")
        ax.plot(iters[valid_ret], smooth_ret[valid_ret], color="#1A56DB", linewidth=2.0, label="Smoothed")
        ax.legend(loc="lower right", fontsize=8.5)
    ax.axhline(0.0, color="#6B7280", linestyle="--", linewidth=0.8)
    ax.set_title("Mean Per-Car Return")
    ax.set_xlabel("Iteration")
    ax.grid(True, linestyle=":", alpha=0.45)

    # [0,1] Finish % & Crash % & Progress %
    ax = axes[0, 1]
    if np.any(~np.isnan(fin_pct)):
        ax.plot(iters, fin_pct, color="#10B981", linewidth=2.0, label="Finish %")
        ax.plot(iters, crsh_pct, color="#EF4444", linewidth=1.8, label="Crash %")
        ax.plot(iters, prog_pct, color="#3B82F6", linewidth=1.6, linestyle="--", label="Progress %")
        ax.legend(loc="center right", fontsize=8.5)
    ax.set_ylim(-5, 105)
    ax.set_title("Finish %, Crash %, and Lap Progress %")
    ax.set_xlabel("Iteration")
    ax.grid(True, linestyle=":", alpha=0.45)

    # [1,0] Linear Geometry Auxiliary MSE Loss
    ax = axes[1, 0]
    ax.plot(iters, aux_geom, color="#0EA5E9", linewidth=2.0, label="aux_geom_loss (MSE [rays,v,w])")
    ax.set_title("Linear Geometry Head MSE Loss (on z_t)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("MSE")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.45)

    # [1,1] JEPA Cosine Loss & e_t Std
    ax = axes[1, 1]
    l1 = ax.plot(iters, aux_cos, color="#F97316", linewidth=1.8, label="JEPA Cosine Loss")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Cosine Loss", color="#F97316")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax2 = ax.twinx()
    l2 = ax2.plot(iters, e_std, color="#10B981", linewidth=1.8, label="e_t Mean Feature Std")
    ax2.set_ylabel("e_t Std", color="#10B981")
    ax.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="upper right", fontsize=8.5)
    ax.set_title("JEPA Loss & ViT Embedding Std")

    # [2,0] Clipfrac & Max Minibatch KL
    ax = axes[2, 0]
    l1 = ax.plot(iters, max_kl, color="#EC4899", linewidth=1.8, label="max_minibatch_kl")
    l1 += ax.plot(iters, mean_kl, color="#9D174D", linewidth=1.2, alpha=0.7, linestyle="--", label="mean_kl")
    ax.axhline(0.010, color="#BE185D", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("KL", color="#EC4899")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax2 = ax.twinx()
    l2 = ax2.plot(iters, clipfrac, color="#6366F1", linewidth=1.6, label="clipfrac")
    ax2.set_ylabel("Clip Fraction", color="#6366F1")
    ax.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="upper right", fontsize=8.5)
    ax.set_title("Per-Minibatch Max KL & PPO Clip Fraction")

    # [2,1] Separate Throttle Std & Steer Std
    ax = axes[2, 1]
    ax.plot(iters, thr_std, color="#2563EB", linewidth=2.0, label="throttle_std")
    ax.plot(iters, str_std, color="#D97706", linewidth=2.0, label="steer_std")
    ax.set_title("Policy Action Std (Throttle vs. Steer)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Std (sigma)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.45)

    # [3,0] Pre-Clip Gradient Norms
    ax = axes[3, 0]
    ax.plot(iters, g0, color="#0EA5E9", linewidth=1.7, label="GTrXL Block 0")
    ax.plot(iters, g1, color="#F97316", linewidth=1.7, label="GTrXL Block 1")
    ax.plot(iters, g_vit, color="#10B981", linewidth=1.5, alpha=0.85, label="HybridViT")
    ax.set_title("Pre-Clip Gradient Norms")
    ax.set_xlabel("Iteration")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.45)

    # [3,1] Learning Rate Schedule
    ax = axes[3, 1]
    ax.plot(iters, lrs, color="#7C3AED", linewidth=2.0, label="Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("LR")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.45)

    fig.suptitle("Pure-Vision GTrXL-PPO + Minimal Linear Geometry Head (z_t -> [rays, v, w])", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(plot_dir / "vision_aux_geom_curves.png")
    plt.close(fig)


def train(args: argparse.Namespace) -> None:
    if args.rollout_steps % args.ctx_len != 0:
        raise ValueError(
            f"--rollout-steps ({args.rollout_steps}) must be divisible by --ctx-len ({args.ctx_len})"
        )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)

    save_dir = Path(args.save_dir) if args.save_dir else (EXP_DIR / "checkpoints")
    plot_dir = Path(args.plot_dir) if args.plot_dir else (EXP_DIR / "plots")
    save_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    action_repeat = max(1, int(args.action_repeat))
    max_steps = args.max_steps if args.max_steps is not None else max(200, 800 // action_repeat)
    detach_critic = not args.no_detach_critic
    use_jepa = not args.no_aux_next_latent

    env_kwargs: Dict[str, Any] = {
        "track": args.track,
        "num_cars": args.num_cars,
        "n_rays": args.n_rays,
        "ray_cutoff": args.ray_cutoff,
        "side_ray_cutoff": args.side_ray_cutoff,
        "target_laps": args.laps,
        "max_steps": max_steps,
        "start_mode": args.start_mode,
        "sensor_noise": True,
        "sensor_noise_std": 0.02,
        "first_place_prize": args.first_place_prize,
        "losing_penalty": args.losing_penalty,
        "lead_reward": args.lead_reward,
        "trail_penalty": args.trail_penalty,
        "overtake_bonus": args.overtake_bonus,
        "overtaken_penalty": args.overtaken_penalty,
        "crash_penalty": args.crash_penalty,
        "car_collision_penalty": args.car_collision_penalty,
        "torque_control": True,
        "speed_mean": args.speed_mean,
        "speed_std": args.speed_std,
        "continue_on_crash": True,
        "obs_mode": "vision",
        "image_size": args.image_size,
        "vision_pano": False,
        "action_repeat": action_repeat,
    }
    vec_env = VectorRaceEnv(num_races=args.num_races, env_kwargs=env_kwargs, seed=args.seed)
    num_agents = vec_env.num_agents
    num_rays = vec_env.n_rays  # 15 front + 6 side = 21 rays
    aux_geom_dim = num_rays + 3  # [rays (21), v/v_max, w/w_max, nearest_wall/ray_cutoff] = 24
    use_sobel = not args.no_sobel
    obs_dim = args.vision_embed_dim
    act_dim = vec_env.act_dim

    config: Dict[str, Any] = {
        "phase": 2,
        "experiment": "vision_aux_geom",
        "track": args.track,
        "num_cars": args.num_cars,
        "obs_mode": "vision",
        "use_sobel": use_sobel,
        "image_size": args.image_size,
        "image_width": args.image_size,
        "vision_pano": False,
        "vision_side_rays": False,
        "vision_side_dim": 0,
        "vision_grid_size": 8,
        "action_repeat": action_repeat,
        "vision_embed_dim": args.vision_embed_dim,
        "detach_critic": detach_critic,
        "aux_raycast": False,
        "aux_raycast_dim": 0,
        "aux_next_latent": use_jepa,
        "aux_geom_dim": aux_geom_dim,
        "aux_geom_coef": args.aux_geom_coef,
        "geom_v_max": args.v_max,
        "geom_w_max": args.w_max,
        "n_rays": args.n_rays,
        "n_side_rays": vec_env.n_side_rays,
        "ray_cutoff": args.ray_cutoff,
        "side_ray_cutoff": args.side_ray_cutoff,
        "torque_control": True,
        "max_speed": args.speed_mean,
        "speed_mean": args.speed_mean,
        "speed_std": args.speed_std,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "ctx_len": args.ctx_len,
        "d_model": args.d_model,
        "n_layers": args.n_layers,
        "n_heads": args.n_heads,
        "gated": True,
        "gate_bias": args.gate_bias,
        "laps": args.laps,
        "start_mode": args.start_mode,
        "max_steps": max_steps,
        "reward_scale": args.reward_scale,
        "log_std_min": args.log_std_min,
        "vf_coef": args.vf_coef,
        "vf_clip_eps": args.vf_clip_eps,
        "target_kl": args.target_kl,
        "lr": args.lr,
        "lr_end": args.lr_end,
        "lr_decay_start": args.lr_decay_start,
        "lr_decay_type": args.lr_decay_type,
    }

    model = AuxGeomGTrXLActorCritic(
        obs_dim=obs_dim,
        act_dim=act_dim,
        ctx_len=args.ctx_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        gated=True,
        gate_bias=args.gate_bias,
        log_std_min=args.log_std_min,
        obs_mode="vision",
        image_size=args.image_size,
        vision_embed_dim=args.vision_embed_dim,
        vision_side_dim=0,
        vision_grid_size=8,
        detach_critic=detach_critic,
        aux_raycast_dim=0,
        aux_next_latent=use_jepa,
        aux_geom_dim=aux_geom_dim,
        use_sobel=use_sobel,
    ).to(device)

    # 3 independent grad-clipping groups (ViT | GTrXL+Actor+AuxGeom | Critic)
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
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        if ckpt.get("aux_geom_head_state_dict") is not None and model.aux_geom_head is not None:
            model.aux_geom_head.load_state_dict(ckpt["aux_geom_head_state_dict"], strict=True)
        with torch.no_grad():
            model.actor_log_std.data.clamp_(model.log_std_min, model.log_std_max)
        if not args.reset_optimizer and "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except ValueError:
                print("[Note] Optimizer layout differed; starting fresh Adam state.")
        start_iter = int(ckpt.get("iteration", 0)) + 1
        total_agent_steps = int(ckpt.get("total_steps", 0))
        hist_path = save_dir / "training_history.json"
        if hist_path.exists():
            history = json.loads(hist_path.read_text())
        print(f"[Resume] Loaded {args.resume} -> continuing from iter {start_iter}")

    n_params = sum(p.numel() for p in model.parameters())
    n_aux_params = sum(p.numel() for p in model.aux_geom_head.parameters()) if model.aux_geom_head else 0
    steps_per_iter = num_agents * args.rollout_steps

    print("=" * 166)
    print(f" PURE-VISION GTrXL-PPO + MINIMAL LINEAR GEOMETRY HEAD ({args.track}, {args.num_cars} Cars)")
    print("=" * 166)
    cam_tag = "Sobel[Gx,Gy,|G|]" if use_sobel else "RGB"
    print(
        f" Track: {args.track} ({vec_env.track_length:.1f} m) | Races: {args.num_races}x{args.num_cars}={num_agents} agents | "
        f"Obs: {cam_tag} {args.image_size}x{args.image_size} (rep={action_repeat}, dt={vec_env.dt:.2f}s) | ZERO raycasts at eval"
    )
    print(
        f" Model: HybridViT({args.vision_embed_dim}) -> GTrXL(L={args.n_layers}, d={args.d_model}, K={args.ctx_len}) | "
        f"Total Params: {n_params:,} | aux_geom_head: Linear({args.d_model}->{aux_geom_dim}) [{n_aux_params:,} params]"
    )
    print(
        f" Aux Losses: aux_geom MSE(w={args.aux_geom_coef:.2f}, rays={num_rays}+vw=2+nearest_wall=1, side_w={args.side_ray_weight:.1f}) | "
        f"JEPA={'ON (w=' + str(args.aux_coef) + ', var_reg=' + str(args.var_reg_coef) + ')' if use_jepa else 'OFF'}"
    )
    print(
        f" Guardrails: strict per-mb KL stop > {args.target_kl:.3f} | "
        f"LR={args.lr:.1e} -> {args.lr_end:.1e} ({args.lr_decay_type} from iter {args.lr_decay_start}) | "
        f"detach_critic={detach_critic} | device={device}"
    )
    print(f" Checkpoints -> {save_dir.resolve()} | Plots -> {plot_dir.resolve()}")
    print("=" * 166)
    print(
        f"{'Iter':>9} | {'AgentStp':>9} | {'FPS':>4} | {'Return':>8} | "
        f"{'Fin%':>4} | {'Crsh%':>5} | {'Prog%':>5} | "
        f"{'AuxGeo':>7} | {'AuxCos':>6} | {'eStd':>5} | "
        f"{'ClipF':>5} | {'MaxKL':>7} | {'ThrS':>5} | {'StrS':>5} | "
        f"{'G0/G1':>9} | {'LR':>7} | {'ETA':>7}"
    )
    print("-" * 166)

    ctx_buf = ContextWindowBuffer(num_agents, args.ctx_len, obs_dim, act_dim)
    rollout_buf = AuxGeomVisionRolloutBuffer(
        rollout_steps=args.rollout_steps,
        num_envs=num_agents,
        image_size=args.image_size,
        act_dim=act_dim,
        geom_target_dim=aux_geom_dim,
    )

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

            # 1. Rollout Collection (privileged geom targets collected ONLY here during training)
            for _step in range(args.rollout_steps):
                curr_frames_u8 = vec_env.last_frames_u8.copy()
                curr_geom_targets = _collect_geom_targets(vec_env, v_max=args.v_max, w_max=args.w_max)

                with torch.no_grad():
                    frames_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                    e_t, _ = model.encode_vision(frames_t, return_attn=False)
                    obs_feat = e_t.cpu().numpy().astype(np.float32)

                ctx_buf.push_token(obs_feat, prev_action, prev_reward)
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
                rewards_scaled = rewards_np * args.reward_scale

                trunc_bootstrap = np.zeros((num_agents,), dtype=np.float32)
                for a in range(num_agents):
                    if active_np[a] > 0.5 and trunc_np[a] and not term_np[a] and final_obs[a] is not None:
                        with torch.no_grad():
                            f_fin = torch.as_tensor(final_obs[a], dtype=torch.float32, device=device).unsqueeze(0)
                            e_fin, _ = model.encode_vision(f_fin, return_attn=False)
                            fin_feat = e_fin.squeeze(0).cpu().numpy().astype(np.float32)
                        trunc_bootstrap[a] = _compute_truncated_final_value(
                            model=model,
                            ctx_buf=ctx_buf,
                            env_idx=a,
                            final_obs=fin_feat,
                            action_clipped=clipped_actions[a],
                            reward=float(rewards_scaled[a]),
                            device=device,
                        )

                ctx_buf.mark_step_done(done_np | (active_np < 0.5))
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
                    geom_targets=curr_geom_targets,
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

            # 2. Compute GAE + Chunk-Aligned Baseline log_probs
            with torch.no_grad():
                e_last, _ = model.encode_vision(
                    torch.as_tensor(obs, dtype=torch.float32, device=device), return_attn=False
                )
                last_feat = e_last.cpu().numpy().astype(np.float32)
            last_values = _compute_bootstrap_values(
                model, ctx_buf, last_feat, prev_action, prev_reward, device
            )
            rollout_buf.compute_gae(last_values, gamma=args.gamma, gae_lambda=args.gae_lambda)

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
                frame_chunks = np.ascontiguousarray(
                    np.swapaxes(rollout_buf.frames, 0, 1).reshape(
                        total_chunks, args.ctx_len, 3, rollout_buf.image_height, rollout_buf.image_width
                    )
                )
                ar_chunks = np.ascontiguousarray(
                    np.swapaxes(rollout_buf.prev_ar, 0, 1).reshape(total_chunks, args.ctx_len, act_dim + 1)
                )
                ref_parts: List[np.ndarray] = []
                for c0 in range(0, total_chunks, args.minibatch_chunks):
                    c1 = min(c0 + args.minibatch_chunks, total_chunks)
                    f_mb = torch.as_tensor(frame_chunks[c0:c1], dtype=torch.float32, device=device) * (1.0 / 255.0)
                    lp_c, _, _ = model.evaluate_vision_sequences(
                        f_mb,
                        torch.as_tensor(ar_chunks[c0:c1], dtype=torch.float32, device=device),
                        torch.as_tensor(done_chunks[c0:c1], dtype=torch.float32, device=device),
                        torch.as_tensor(act_chunks[c0:c1], dtype=torch.float32, device=device),
                    )
                    ref_parts.append(lp_c.cpu().numpy())
                ref_logp_np = np.concatenate(ref_parts, axis=0).reshape(num_agents, args.rollout_steps)
                rollout_buf.log_probs[:] = np.swapaxes(ref_logp_np, 0, 1)

            # 3. PPO + JEPA + Linear Geometry Update with Guardrails
            curr_lr = _compute_scheduled_lr(
                iteration=iteration,
                total_iters=args.iterations,
                lr_start=args.lr,
                lr_end=args.lr_end,
                decay_start=args.lr_decay_start,
                decay_type=args.lr_decay_type,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = curr_lr * pg.get("lr_scale", 1.0)

            frac = 1.0 - (iteration - 1) / max(1, args.iterations - 1) if args.iterations > 1 else 1.0
            curr_ent_coef = args.ent_coef * frac

            model.train()
            if model.target_vit is not None:
                model.target_vit.eval()

            pg_losses: List[float] = []
            vf_losses: List[float] = []
            aux_geom_losses: List[float] = []
            aux_geom_rays_losses: List[float] = []
            aux_geom_vw_losses: List[float] = []
            aux_cos_losses: List[float] = []
            et_stds: List[float] = []
            entropies: List[float] = []
            approx_kls: List[float] = []
            clipfracs: List[float] = []
            max_minibatch_kl = 0.0
            block_grad_hist: List[List[float]] = [[] for _ in range(len(model.blocks))]
            vit_grad_hist: List[float] = []
            kl_early_stopped = False
            kl_rolled_back = False
            last_safe_sd: Optional[Dict[str, torch.Tensor]] = None

            for _epoch in range(args.ppo_epochs):
                for mb in rollout_buf.iter_minibatches(args.ctx_len, args.minibatch_chunks, device):
                    mask = mb.active_masks
                    mask_sum = mask.sum().clamp_min(1.0)
                    if float(mask.sum().item()) < 4.0:
                        continue

                    new_logp, entropy, new_values, e_seq, z_seq = model.evaluate_vision_sequences(
                        mb.frames, mb.prev_ar, mb.dones, mb.actions, return_latents=True
                    )
                    adv_mean = (mb.advantages * mask).sum() / mask_sum
                    adv_var = (((mb.advantages - adv_mean) ** 2) * mask).sum() / mask_sum
                    adv = (mb.advantages - adv_mean) / (torch.sqrt(adv_var) + 1e-8)

                    log_ratio = new_logp - mb.log_probs
                    ratio = torch.exp(log_ratio)
                    with torch.no_grad():
                        kl = float(((((ratio - 1.0) - log_ratio) * mask).sum() / mask_sum).item())
                        cf = float((((torch.abs(ratio - 1.0) > args.clip_eps).float() * mask).sum() / mask_sum).item())
                    max_minibatch_kl = max(max_minibatch_kl, kl)

                    # Guardrail 1: Strict per-minibatch KL early stop + rollback if kl > 2*target_kl (0.020)
                    if args.target_kl > 0.0 and kl > args.target_kl:
                        approx_kls.append(kl)
                        clipfracs.append(cf)
                        if kl > args.kl_rollback_mult * args.target_kl and last_safe_sd is not None:
                            model.load_state_dict(last_safe_sd)
                            kl_rolled_back = True
                        kl_early_stopped = True
                        break

                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                    policy_loss = -(torch.min(surr1, surr2) * mask).sum() / mask_sum

                    v_unclipped = F.smooth_l1_loss(new_values, mb.returns, beta=1.0, reduction="none")
                    if args.vf_clip_eps > 0.0:
                        v_pred_clip = mb.values + torch.clamp(
                            new_values - mb.values, -args.vf_clip_eps, args.vf_clip_eps
                        )
                        v_clipped = F.smooth_l1_loss(v_pred_clip, mb.returns, beta=1.0, reduction="none")
                        v_err = torch.max(v_unclipped, v_clipped)
                    else:
                        v_err = v_unclipped
                    value_loss = (v_err * mask).sum() / mask_sum
                    entropy_mean = (entropy * mask).sum() / mask_sum
                    ppo_loss = policy_loss + args.vf_coef * value_loss - curr_ent_coef * entropy_mean

                    # JEPA EMA next-latent cosine loss + VICReg variance hinge
                    jepa_loss = torch.tensor(0.0, device=device)
                    aux_cos_val = 0.0
                    if use_jepa and e_seq.shape[1] > 1:
                        pred_e_next = model.predict_aux_next_latent(z_seq[:, :-1, :], mb.actions[:, :-1, :])
                        target_e_next = model.encode_target_vision(mb.frames[:, 1:, ...])
                        valid_next = mask[:, :-1] * (1.0 - mb.dones[:, :-1]) * mask[:, 1:]
                        valid_sum = valid_next.sum().clamp_min(1.0)
                        cos_err = 1.0 - F.cosine_similarity(pred_e_next, target_e_next, dim=-1)
                        aux_cos_loss = (cos_err * valid_next).sum() / valid_sum
                        aux_cos_val = float(aux_cos_loss.item())
                        jepa_loss = jepa_loss + args.aux_coef * aux_cos_loss

                    e_active = e_seq[mask > 0.5]
                    if e_active.shape[0] > 2:
                        per_dim_std = torch.sqrt(e_active.var(dim=0, unbiased=False) + 1e-4)
                        et_stds.append(float(per_dim_std.mean().detach().item()))
                        if use_jepa and args.var_reg_coef > 0.0:
                            jepa_loss = jepa_loss + args.var_reg_coef * F.relu(args.var_target - per_dim_std).mean()

                    # Minimal Linear Geometry Head MSE loss on post-GTrXL z_t (active frames only!)
                    # Targets (24d): [15 front rays, 6 side rays, v/v_max, w/w_max, nearest_wall/ray_cutoff]
                    pred_geom = model.predict_aux_geom(z_seq)  # [B, K, num_rays + 3]
                    sq_err = (pred_geom - mb.geom_targets).pow(2)
                    # Per-target weights (optionally up-weight side rays, v/w, and nearest_wall)
                    geom_w = torch.ones(aux_geom_dim, device=device, dtype=sq_err.dtype)
                    n_front = vec_env.n_front_rays
                    geom_w[n_front:num_rays] = float(args.side_ray_weight)
                    geom_w[num_rays : num_rays + 2] = 2.0
                    geom_w[num_rays + 2] = 2.0
                    geom_mse_step = (sq_err * geom_w).sum(dim=-1) / geom_w.sum()  # [B, K]
                    loss_aux_geom = (geom_mse_step * mask).sum() / mask_sum
                    with torch.no_grad():
                        rays_mse = float(((sq_err[..., :num_rays].mean(dim=-1) * mask).sum() / mask_sum).item())
                        vw_mse = float(((sq_err[..., num_rays : num_rays + 2].mean(dim=-1) * mask).sum() / mask_sum).item())

                    total_loss = ppo_loss + jepa_loss + args.aux_geom_coef * loss_aux_geom
                    optimizer.zero_grad(set_to_none=True)
                    total_loss.backward()

                    with torch.no_grad():
                        for b_idx, block in enumerate(model.blocks):
                            b_sq = sum(float(p.grad.detach().pow(2).sum().item()) for p in block.parameters() if p.grad is not None)
                            block_grad_hist[b_idx].append(b_sq ** 0.5)
                        if model.vision_encoder is not None:
                            v_sq = sum(float(p.grad.detach().pow(2).sum().item()) for p in model.vision_encoder.parameters() if p.grad is not None)
                            vit_grad_hist.append(v_sq ** 0.5)

                    # Snapshot safe pre-step weights (~1.6 MB) so an oversized step can be rolled back
                    if args.target_kl > 0.0 and args.kl_rollback_mult > 0.0:
                        last_safe_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

                    nn.utils.clip_grad_norm_(gtrxl_actor_params, args.max_grad_norm)
                    if vit_params:
                        nn.utils.clip_grad_norm_(vit_params, args.max_grad_norm)
                    if critic_params:
                        nn.utils.clip_grad_norm_(critic_params, args.max_grad_norm)
                    optimizer.step()

                    if use_jepa:
                        model.update_target_vit(tau=args.ema_tau)
                    with torch.no_grad():
                        model.actor_log_std.data.clamp_(model.log_std_min, model.log_std_max)

                    pg_losses.append(float(policy_loss.item()))
                    vf_losses.append(float(value_loss.item()))
                    aux_geom_losses.append(float(loss_aux_geom.item()))
                    aux_geom_rays_losses.append(rays_mse)
                    aux_geom_vw_losses.append(vw_mse)
                    aux_cos_losses.append(aux_cos_val)
                    entropies.append(float(entropy_mean.item()))
                    approx_kls.append(kl)
                    clipfracs.append(cf)

                if kl_early_stopped:
                    break

            # 4. Log All Required Scalars, Checkpoint & Plot
            iter_sec = max(1e-6, time.perf_counter() - iter_start)
            fps = steps_per_iter / iter_sec
            elapsed = time.perf_counter() - train_start_time
            done_iters = iteration - start_iter + 1
            eta_sec = (elapsed / max(done_iters, 1)) * max(0, args.iterations - iteration)

            with torch.no_grad():
                act_stds = torch.exp(model.actor_log_std).cpu().numpy()
                throttle_std = float(act_stds[0])
                steer_std = float(act_stds[1])

            mean_ret = float(np.mean(recent_returns)) if recent_returns else None
            fin_rate = float(np.mean(recent_finishes)) if recent_finishes else None
            crsh_rate = float(np.mean(recent_crashes)) if recent_crashes else None
            prog_pct = float(np.mean(recent_prog_pct)) if recent_prog_pct else None
            lap_sec = float(np.mean(recent_lap_sec)) if recent_lap_sec else None
            g_blocks = [float(np.mean(h)) if h else 0.0 for h in block_grad_hist]

            last_metrics = {
                "iteration": iteration,
                "total_steps": total_agent_steps,
                "fps": round(fps, 1),
                "mean_return": mean_ret,
                "finish_rate": fin_rate,
                "crash_rate": crsh_rate,
                "mean_progress_pct": prog_pct,
                "mean_lap_sec": lap_sec,
                "policy_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
                "value_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
                "aux_geom_loss": float(np.mean(aux_geom_losses)) if aux_geom_losses else 0.0,
                "aux_geom_rays_mse": float(np.mean(aux_geom_rays_losses)) if aux_geom_rays_losses else 0.0,
                "aux_geom_vw_mse": float(np.mean(aux_geom_vw_losses)) if aux_geom_vw_losses else 0.0,
                "aux_cosine_loss": float(np.mean(aux_cos_losses)) if aux_cos_losses else 0.0,
                "e_t_std": float(np.mean(et_stds)) if et_stds else 0.0,
                "entropy": float(np.mean(entropies)) if entropies else 0.0,
                "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
                "max_minibatch_kl": float(max_minibatch_kl),
                "kl_rolled_back": bool(kl_rolled_back),
                "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
                "throttle_std": throttle_std,
                "steer_std": steer_std,
                "grad_norm_block0": g_blocks[0] if len(g_blocks) > 0 else 0.0,
                "grad_norm_block1": g_blocks[1] if len(g_blocks) > 1 else 0.0,
                "grad_norm_vit": float(np.mean(vit_grad_hist)) if vit_grad_hist else 0.0,
                "lr": curr_lr,
            }
            history.append(last_metrics)

            saved_best = False
            if mean_ret is not None and len(recent_returns) >= 6 and mean_ret > best_mean_return:
                best_mean_return = mean_ret
                save_aux_geom_checkpoint(
                    save_dir / "best_race_model.pt", model, optimizer, iteration, total_agent_steps, config, last_metrics
                )
                saved_best = True

            if iteration % args.save_interval == 0 or iteration == args.iterations:
                save_aux_geom_checkpoint(
                    save_dir / "latest_race_model.pt", model, optimizer, iteration, total_agent_steps, config, last_metrics
                )
                save_aux_geom_checkpoint(
                    save_dir / f"iter_{iteration:04d}.pt", model, optimizer, iteration, total_agent_steps, config, last_metrics
                )
                (save_dir / "training_history.json").write_text(json.dumps(history, indent=2))

            if iteration % args.plot_interval == 0 or iteration == args.iterations:
                save_aux_geom_plots(history, plot_dir)

            ret_s = f"{mean_ret:+8.2f}" if mean_ret is not None else f"{'n/a':>8}"
            fin_s = f"{100.0 * fin_rate:3.0f}%" if fin_rate is not None else f"{'n/a':>4}"
            cr_s = f"{100.0 * crsh_rate:4.0f}%" if crsh_rate is not None else f"{'n/a':>5}"
            pr_s = f"{prog_pct:4.0f}%" if prog_pct is not None else f"{'n/a':>5}"
            g_str = f"{last_metrics['grad_norm_block0']:.2f}/{last_metrics['grad_norm_block1']:.2f}"
            star = (" *BEST" if saved_best else "") + (" [RB]" if kl_rolled_back else "")
            print(
                f"{iteration:4d}/{args.iterations:<4d} | {total_agent_steps:9,d} | {fps:4.0f} | {ret_s} | "
                f"{fin_s} | {cr_s} | {pr_s} | "
                f"{last_metrics['aux_geom_loss']:7.4f} | {last_metrics['aux_cosine_loss']:6.4f} | {last_metrics['e_t_std']:5.3f} | "
                f"{last_metrics['clipfrac']:5.3f} | {last_metrics['max_minibatch_kl']:7.4f} | "
                f"{throttle_std:5.3f} | {steer_std:5.3f} | {g_str:>9} | {curr_lr:7.1e} | {_format_duration(eta_sec):>7}{star}",
                flush=True,
            )

    except KeyboardInterrupt:
        print("\n[Interrupted] Saving latest checkpoint, history, and plots...")
    finally:
        vec_env.close()
        if current_iter >= start_iter:
            save_aux_geom_checkpoint(
                save_dir / "latest_race_model.pt", model, optimizer, current_iter, total_agent_steps, config, last_metrics
            )
            (save_dir / "training_history.json").write_text(json.dumps(history, indent=2))
            save_aux_geom_plots(history, plot_dir)
            print("=" * 110)
            print(f" Training finished at iter {current_iter} ({total_agent_steps:,} agent steps).")
            print(f" Latest weights : {(save_dir / 'latest_race_model.pt').resolve()}")
            if (save_dir / "best_race_model.pt").exists():
                print(f" Best weights   : {(save_dir / 'best_race_model.pt').resolve()} (return {best_mean_return:+.2f})")
            print(f" Dashboard plot : {(plot_dir / 'vision_aux_geom_curves.png').resolve()}")
            print("=" * 110)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pure-Vision GTrXL-PPO with Minimal Linear Geometry Head on z_t.")
    p.add_argument("--track", type=str, default="grand_prix")
    p.add_argument("--num-cars", type=int, default=2)
    p.add_argument("--num-races", type=int, default=4)
    p.add_argument("--laps", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--start-mode", type=str, default="rolling", choices=["rolling", "grid", "demo"])
    p.add_argument("--speed-mean", type=float, default=5.5)
    p.add_argument("--speed-std", type=float, default=0.75)

    # Vision & privileged geometry target scaling
    p.add_argument("--no-sobel", action="store_true", help="Use raw RGB instead of 3-channel Sobel [Gx, Gy, |G|] edge frontend.")
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--action-repeat", type=int, default=2)
    p.add_argument("--vision-embed-dim", type=int, default=64)
    p.add_argument("--n-rays", type=int, default=15)
    p.add_argument("--ray-cutoff", type=float, default=8.0)
    p.add_argument("--side-ray-cutoff", type=float, default=4.0)
    p.add_argument("--v-max", type=float, default=8.0, help="Normalization scale v_max (m/s) for target linear speed.")
    p.add_argument("--w-max", type=float, default=4.0, help="Normalization scale w_max (rad/s) for target yaw rate.")

    # Auxiliary losses
    p.add_argument("--aux-geom-coef", type=float, default=0.2, help="Weight on linear z_t -> [rays, v, w, nearest_wall] MSE loss.")
    p.add_argument("--side-ray-weight", type=float, default=2.0, help="Relative MSE weight on the 6 side-wall flank rays in aux_geom loss.")
    p.add_argument("--no-aux-next-latent", action="store_true", help="Disable JEPA EMA next-latent cosine loss.")
    p.add_argument("--aux-coef", type=float, default=0.15, help="Weight on JEPA cosine loss.")
    p.add_argument("--ema-tau", type=float, default=0.99)
    p.add_argument("--var-reg-coef", type=float, default=0.10)
    p.add_argument("--var-target", type=float, default=0.25)

    # Rewards
    p.add_argument("--first-place-prize", type=float, default=150.0)
    p.add_argument("--losing-penalty", type=float, default=20.0)
    p.add_argument("--lead-reward", type=float, default=0.08)
    p.add_argument("--trail-penalty", type=float, default=0.0)
    p.add_argument("--overtake-bonus", type=float, default=15.0)
    p.add_argument("--overtaken-penalty", type=float, default=6.0)
    p.add_argument("--crash-penalty", type=float, default=150.0)
    p.add_argument("--car-collision-penalty", type=float, default=80.0)

    # Architecture & PPO guardrails
    p.add_argument("--ctx-len", type=int, default=16)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--gate-bias", type=float, default=0.5)
    p.add_argument("--no-detach-critic", action="store_true")

    p.add_argument("--iterations", type=int, default=400)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-chunks", type=int, default=16)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--reward-scale", type=float, default=0.05)
    p.add_argument("--vf-coef", type=float, default=0.25)
    p.add_argument("--vf-clip-eps", type=float, default=0.5)
    p.add_argument("--log-std-min", type=float, default=-2.5)
    p.add_argument("--ent-coef", type=float, default=0.002)
    p.add_argument("--max-grad-norm", type=float, default=0.5)

    # Optimization guardrails from spec
    p.add_argument("--target-kl", type=float, default=0.010, help="Strict per-minibatch KL early stop threshold.")
    p.add_argument("--kl-rollback-mult", type=float, default=2.0, help="Roll back previous step if minibatch KL exceeds mult * target_kl (default 0.020).")
    p.add_argument("--lr", type=float, default=2.5e-5, help="Initial learning rate.")
    p.add_argument("--lr-end", type=float, default=5e-6, help="Final learning rate after decay.")
    p.add_argument("--lr-decay-start", type=int, default=80, help="Iteration at which LR decay begins.")
    p.add_argument("--lr-decay-type", type=str, default="cosine", choices=["cosine", "linear", "none"])

    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--reset-optimizer", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["cpu", "auto", "mps", "cuda"])
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--plot-dir", type=str, default=None)
    p.add_argument("--save-interval", type=int, default=25)
    p.add_argument("--plot-interval", type=int, default=10)
    p.add_argument("--stat-window", type=int, default=40)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
