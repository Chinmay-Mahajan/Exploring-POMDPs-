"""Headless parallelized Causal Transformer-PPO training loop with live logging & plotting.

Run from repository root using the local virtual environment:
    source .venv/bin/activate
    python -m pomdp_car_mujoco.train_ppo --iterations 300

Key Features
------------
- Pure headless MuJoCo simulation across ``num_envs`` parallel environments
  (``SyncVectorEnv`` by default, or ``--async-envs`` for ``AsyncVectorEnv``).
- Explicit PPO + GAE + Causal/Episode-Boundary Transformer updates (no wrapper libs).
- Live terminal progress logging on every iteration (return, success rate,
  crash rate, episode length, time-to-goal, policy/value loss, entropy, KL, FPS, ETA).
- Automatic checkpointing (``checkpoints/best_model.pt``, ``latest_model.pt``,
  periodic ``iter_XXXX.pt``) and JSON metric history.
- Automatic headless plotting of **Reward vs Iterations**
  (``plots/reward_vs_iterations.png``) and multi-metric training curves
  (``plots/training_curves.png``).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional

import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv
import matplotlib

# Force non-interactive backend so training stays 100% headless
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from .buffer import ContextWindowBuffer, SequenceRolloutBuffer, compose_tokens  # noqa: E402
from .env import MuJoCoCarPOMDP  # noqa: E402
from .model import TransformerActorCritic  # noqa: E402


# ---------------------------------------------------------------------------
# Plotting Utilities (Reward vs Iterations + 4-Panel Dashboard)
# ---------------------------------------------------------------------------

def _moving_average(values: np.ndarray, window: int = 10) -> np.ndarray:
    """Compute a centered/trailing moving average ignoring NaNs."""
    out = np.full_like(values, np.nan, dtype=np.float64)
    for i in range(len(values)):
        start = max(0, i - window + 1)
        slice_vals = values[start : i + 1]
        valid = slice_vals[~np.isnan(slice_vals)]
        if len(valid) > 0:
            out[i] = float(np.mean(valid))
    return out


def save_training_plots(history: List[Dict[str, Any]], plot_dir: Path) -> None:
    """Generate ``reward_vs_iterations.png`` and ``training_curves.png`` from history."""
    if not history:
        return

    plot_dir.mkdir(parents=True, exist_ok=True)

    iters = np.array([h["iteration"] for h in history], dtype=np.int64)
    mean_ret = np.array(
        [np.nan if h["mean_return"] is None else h["mean_return"] for h in history],
        dtype=np.float64,
    )
    succ_rate = np.array(
        [np.nan if h["success_rate"] is None else 100.0 * h["success_rate"] for h in history],
        dtype=np.float64,
    )
    crash_rate = np.array(
        [np.nan if h["crash_rate"] is None else 100.0 * h["crash_rate"] for h in history],
        dtype=np.float64,
    )
    ep_len = np.array(
        [np.nan if h["mean_ep_len"] is None else h["mean_ep_len"] for h in history],
        dtype=np.float64,
    )
    ttg = np.array(
        [np.nan if h["mean_ttg_steps"] is None else h["mean_ttg_steps"] for h in history],
        dtype=np.float64,
    )
    entropy = np.array([h["entropy"] for h in history], dtype=np.float64)
    approx_kl = np.array([h["approx_kl"] for h in history], dtype=np.float64)

    smooth_ret = _moving_average(mean_ret, window=max(3, min(15, len(iters) // 5 + 1)))

    # ------------------------------------------------------------------
    # 1. Dedicated Reward vs Iterations Plot
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=140)
    valid_mask = ~np.isnan(mean_ret)
    if np.any(valid_mask):
        ax.plot(
            iters[valid_mask],
            mean_ret[valid_mask],
            color="#4C8BF5",
            alpha=0.35,
            linewidth=1.2,
            label="Rolling Mean Episodic Return",
        )
        ax.plot(
            iters[valid_mask],
            smooth_ret[valid_mask],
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
    ax.set_title("POMDP Car Transformer-PPO: Reward vs Iterations", fontsize=13, fontweight="bold")
    ax.set_xlabel("PPO Iteration", fontsize=11)
    ax.set_ylabel("Mean Episodic Return", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(plot_dir / "reward_vs_iterations.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. Comprehensive 4-Panel Training Dashboard
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=140)

    # Panel A: Reward vs Iterations
    ax = axes[0, 0]
    if np.any(valid_mask):
        ax.plot(iters[valid_mask], mean_ret[valid_mask], color="#4C8BF5", alpha=0.35, label="Rolling Return")
        ax.plot(iters[valid_mask], smooth_ret[valid_mask], color="#1A56DB", linewidth=2.0, label="Smoothed")
    ax.axhline(0.0, color="#6B7280", linestyle="--", linewidth=0.8)
    ax.set_title("Mean Episodic Return vs Iterations")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Return")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel B: Success Rate & Crash Rate
    ax = axes[0, 1]
    if np.any(~np.isnan(succ_rate)):
        ax.plot(iters, succ_rate, color="#10B981", linewidth=2.0, label="Success Rate (%)")
        ax.plot(iters, crash_rate, color="#EF4444", linewidth=2.0, label="Crash Rate (%)")
    ax.axhline(85.0, color="#059669", linestyle="--", linewidth=0.9, alpha=0.7, label="85% Target")
    ax.set_ylim(-5, 105)
    ax.set_title("Goal Success Rate vs Crash Rate")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Percentage (%)")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="center right", fontsize=8.5)

    # Panel C: Episode Length & Time-to-Goal
    ax = axes[1, 0]
    if np.any(~np.isnan(ep_len)):
        ax.plot(iters, ep_len, color="#6366F1", linewidth=1.8, label="Mean Episode Length (steps)")
    if np.any(~np.isnan(ttg)):
        ax.plot(iters, ttg, color="#F59E0B", linewidth=2.0, label="Avg Time-to-Goal (steps)")
    ax.set_title("Episode Length & Time-to-Goal (20 Hz steps)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Steps")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel D: Policy Entropy & Approx KL
    ax = axes[1, 1]
    ax.plot(iters, entropy, color="#8B5CF6", linewidth=1.8, label="Policy Entropy")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Entropy", color="#8B5CF6")
    ax.tick_params(axis="y", labelcolor="#8B5CF6")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax2 = ax.twinx()
    ax2.plot(iters, approx_kl, color="#EC4899", linewidth=1.5, alpha=0.85, label="Approx KL")
    ax2.axhline(0.015, color="#BE185D", linestyle="--", linewidth=0.9, alpha=0.6, label="Target KL (0.015)")
    ax2.set_ylabel("Approx KL", color="#EC4899")
    ax2.tick_params(axis="y", labelcolor="#EC4899")
    ax.set_title("Policy Entropy & Approximate KL Divergence")

    fig.suptitle("POMDP Car Navigation — Causal Transformer-PPO Training Progress", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(plot_dir / "training_curves.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Environment Factory & Helpers
# ---------------------------------------------------------------------------

def make_env_fn(
    arena: str,
    n_rays: int,
    sensor_noise: bool,
    start_mode: str,
    near_wall_prob: float,
    max_steps: int,
    seed: int,
    min_speed: float = 0.35,
    stall_penalty: float = 0.10,
    timeout_penalty: float = 20.0,
    crash_penalty: float = 35.0,
) -> Callable[[], gym.Env]:
    """Create a picklable env constructor for SyncVectorEnv / AsyncVectorEnv."""

    def _init() -> gym.Env:
        env = MuJoCoCarPOMDP(
            arena=arena,
            n_rays=n_rays,
            sensor_noise=sensor_noise,
            start_mode=start_mode,
            near_wall_prob=near_wall_prob,
            max_steps=max_steps,
            min_speed=min_speed,
            stall_penalty=stall_penalty,
            timeout_penalty=timeout_penalty,
            crash_penalty=crash_penalty,
        )
        env.reset(seed=seed)
        return env

    return _init


def resolve_device(device_arg: str) -> torch.device:
    """Resolve PyTorch device.

    Note: For small Transformers (d_model=64, ctx_len=16, batch=32), CPU on
    Apple Silicon is often faster than MPS due to kernel launch overhead.
    """
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


def _format_duration(seconds: float) -> str:
    """Format seconds as MMmSSs or HHhMMmSSs."""
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}h{m:02d}m{sec:02d}s"
    return f"{m:02d}m{sec:02d}s"


def _compute_bootstrap_values(
    model: TransformerActorCritic,
    ctx_buf: ContextWindowBuffer,
    next_obs: np.ndarray,
    prev_action: np.ndarray,
    prev_reward: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Evaluate V(s_{T}) without mutating the live ``ctx_buf``."""
    tmp_tokens = ctx_buf.tokens.copy()
    tmp_dones = ctx_buf.dones.copy()

    if ctx_buf.ctx_len > 1:
        tmp_tokens[:, :-1, :] = tmp_tokens[:, 1:, :]
        tmp_dones[:, :-1] = tmp_dones[:, 1:]

    tmp_tokens[:, -1, :] = compose_tokens(next_obs, prev_action, prev_reward)
    tmp_dones[:, -1] = 0.0

    with torch.no_grad():
        tokens_t = torch.as_tensor(tmp_tokens, dtype=torch.float32, device=device)
        dones_t = torch.as_tensor(tmp_dones, dtype=torch.float32, device=device)
        _, _, values, _ = model.act(tokens_t, dones_t, deterministic=True)
    return values.cpu().numpy().astype(np.float32)


def _compute_truncated_final_value(
    model: TransformerActorCritic,
    ctx_buf: ContextWindowBuffer,
    env_idx: int,
    final_obs: np.ndarray,
    action_clipped: np.ndarray,
    reward: float,
    device: torch.device,
) -> float:
    """Evaluate V(s_final) for a single truncated env before marking done."""
    tmp_tok = ctx_buf.tokens[env_idx : env_idx + 1].copy()
    tmp_done = ctx_buf.dones[env_idx : env_idx + 1].copy()

    if ctx_buf.ctx_len > 1:
        tmp_tok[:, :-1, :] = tmp_tok[:, 1:, :]
        tmp_done[:, :-1] = tmp_done[:, 1:]

    tmp_tok[:, -1, :] = compose_tokens(
        final_obs[None, :],
        action_clipped[None, :],
        np.array([reward], dtype=np.float32),
    )
    tmp_done[:, -1] = 0.0

    with torch.no_grad():
        tokens_t = torch.as_tensor(tmp_tok, dtype=torch.float32, device=device)
        dones_t = torch.as_tensor(tmp_done, dtype=torch.float32, device=device)
        _, _, val, _ = model.act(tokens_t, dones_t, deterministic=True)
    return float(val[0].item())


def save_checkpoint(
    path: Path,
    model: TransformerActorCritic,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    total_steps: int,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
) -> None:
    """Persist model weights, optimizer state, architecture config, and metrics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "iteration": iteration,
            "total_steps": total_steps,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "metrics": metrics,
        },
        path,
    )


# ---------------------------------------------------------------------------
# Main PPO Training Loop
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    """Run headless parallel Causal Transformer-PPO training."""
    if args.rollout_steps % args.ctx_len != 0:
        raise ValueError(
            f"--rollout-steps ({args.rollout_steps}) must be divisible by --ctx-len ({args.ctx_len})"
        )

    # Reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)

    save_dir = Path(args.save_dir)
    plot_dir = Path(args.plot_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    start_mode = "fixed" if args.fixed_start else args.start_mode

    # Create vectorized headless MuJoCo environments with SAME_STEP autoreset
    env_fns = [
        make_env_fn(
            arena=args.arena,
            n_rays=args.n_rays,
            sensor_noise=args.sensor_noise,
            start_mode=start_mode,
            near_wall_prob=args.near_wall_prob,
            max_steps=args.max_steps,
            seed=args.seed + i,
            min_speed=args.min_speed,
            stall_penalty=args.stall_penalty,
            timeout_penalty=args.timeout_penalty,
            crash_penalty=args.crash_penalty,
        )
        for i in range(args.num_envs)
    ]
    vec_cls = AsyncVectorEnv if args.async_envs else SyncVectorEnv
    envs = vec_cls(env_fns, autoreset_mode=AutoresetMode.SAME_STEP)

    obs_dim = int(envs.single_observation_space.shape[0])
    act_dim = int(envs.single_action_space.shape[0])

    gated = not args.no_gated

    config: Dict[str, Any] = {
        "arena": args.arena,
        "n_rays": args.n_rays,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "ctx_len": args.ctx_len,
        "d_model": args.d_model,
        "n_layers": args.n_layers,
        "n_heads": args.n_heads,
        "gated": gated,
        "sensor_noise": args.sensor_noise,
        "start_mode": start_mode,
        "near_wall_prob": args.near_wall_prob,
        "randomize_start": start_mode != "fixed",
        "max_steps": args.max_steps,
    }

    model = TransformerActorCritic(
        obs_dim=obs_dim,
        act_dim=act_dim,
        ctx_len=args.ctx_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        gated=gated,
    ).to(device)
    # Give actor_log_std a 3x LR multiplier so action std / entropy can tighten
    # smoothly over 300 iterations without destabilizing the Transformer backbone.
    base_params = [p for n, p in model.named_parameters() if n != "actor_log_std"]
    std_params = [model.actor_log_std]
    optimizer = torch.optim.Adam(
        [
            {"params": base_params, "lr": args.lr, "lr_scale": 1.0},
            {"params": std_params, "lr": args.lr * 3.0, "lr_scale": 3.0},
        ],
        eps=1e-5,
    )

    start_iter = 1
    total_steps = 0
    best_mean_return = -float("inf")
    history: List[Dict[str, Any]] = []

    # Optional resume from existing checkpoint
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except ValueError:
                print("[Note] Checkpoint optimizer layout differed; continuing with fresh Adam state.")
        start_iter = int(ckpt.get("iteration", 0)) + 1
        total_steps = int(ckpt.get("total_steps", 0))
        print(f"Resumed checkpoint from {args.resume} (starting at iteration {start_iter})")
        hist_path = save_dir / "training_history.json"
        if hist_path.exists():
            history = json.loads(hist_path.read_text())

    n_params = sum(p.numel() for p in model.parameters())
    steps_per_iter = args.num_envs * args.rollout_steps
    chunks_per_iter = args.num_envs * (args.rollout_steps // args.ctx_len)

    # Clear startup banner (including explicit State vs Observation summary)
    print("=" * 102)
    print(" POMDP Autonomous Car Navigation — Headless Causal Transformer-PPO Training")
    print("=" * 102)
    spawn_desc = (
        f"mixed ({int(round(100 * args.near_wall_prob))}% near-wall)"
        if start_mode == "mixed"
        else start_mode
    )
    print(
        f" Arena: {args.arena} (spawn={spawn_desc}) | "
        f"Envs: {args.num_envs} ({'Async' if args.async_envs else 'Sync'}) | "
        f"Device: {device} | Params: {n_params:,}"
    )
    print(
        f" Transformer: {'GTrXL-Gated' if gated else 'Pre-LN'} L={args.n_layers}, d_model={args.d_model}, "
        f"heads={args.n_heads}, ctx_len={args.ctx_len} | Token dim={model.token_dim} ([o_t:{obs_dim}, a_prev:{act_dim}, r_prev:1])"
    )
    print(
        f" PPO: iters={args.iterations} | rollout={args.rollout_steps}x{args.num_envs}={steps_per_iter} steps/iter "
        f"({chunks_per_iter} chunks) | epochs={args.ppo_epochs} | mb_chunks={args.minibatch_chunks} | "
        f"lr={args.lr:.1e} ({'anneal' if not args.no_lr_anneal else 'const'}) | target_kl={args.target_kl}"
    )
    print(
        f" POMDP Split: True state = MuJoCo qpos(13)+qvel(12)+map | "
        f"Observation = {args.n_rays} rays (+/-60 deg) + goal (dist, sin, cos) [NO vel/yaw_rate/steer]"
    )
    print(f" Checkpoints -> {save_dir.resolve()} | Plots -> {plot_dir.resolve()}")
    print("=" * 102)
    print(
        f"{'Iter':>9} | {'Steps':>9} | {'FPS':>5} | {'Return':>8} | "
        f"{'Succ%':>6} | {'Crash%':>6} | {'EpLen':>6} | {'TTG':>6} | "
        f"{'PLoss':>7} | {'VLoss':>7} | {'Ent':>5} | {'KL':>7} | {'ETA':>7}"
    )
    print("-" * 102)

    # Buffers & rolling episode trackers
    ctx_buf = ContextWindowBuffer(
        num_envs=args.num_envs,
        ctx_len=args.ctx_len,
        obs_dim=obs_dim,
        act_dim=act_dim,
    )
    rollout_buf = SequenceRolloutBuffer(
        rollout_steps=args.rollout_steps,
        num_envs=args.num_envs,
        token_dim=model.token_dim,
        act_dim=act_dim,
    )

    obs, _ = envs.reset(seed=args.seed)
    prev_action = np.zeros((args.num_envs, act_dim), dtype=np.float32)
    prev_reward = np.zeros(args.num_envs, dtype=np.float32)

    # Per-env live episode accumulators
    ep_returns_running = np.zeros(args.num_envs, dtype=np.float64)
    ep_lengths_running = np.zeros(args.num_envs, dtype=np.int64)

    # Rolling window of recent completed episodes for clean progress reporting
    recent_returns: Deque[float] = deque(maxlen=args.stat_window)
    recent_success: Deque[float] = deque(maxlen=args.stat_window)
    recent_crash: Deque[float] = deque(maxlen=args.stat_window)
    recent_ep_lens: Deque[int] = deque(maxlen=args.stat_window)
    recent_ttg_steps: Deque[int] = deque(maxlen=args.stat_window)

    train_start_time = time.perf_counter()
    last_metrics: Dict[str, Any] = {}
    current_iter = start_iter - 1

    try:
        for iteration in range(start_iter, args.iterations + 1):
            current_iter = iteration
            iter_start = time.perf_counter()
            rollout_buf.reset()
            model.eval()

            # --------------------------------------------------------------
            # 1. Headless Rollout Collection (T steps x N parallel envs)
            # --------------------------------------------------------------
            for _step in range(args.rollout_steps):
                # Push [o_t, a_{t-1}, r_{t-1}] into each env's rolling window
                step_tokens = ctx_buf.push_token(obs, prev_action, prev_reward)
                tokens_t, dones_t = ctx_buf.get_tensors(device)

                # Sample action from the last token z[:, -1, :]
                act_t, logp_t, val_t, _ = model.act(tokens_t, dones_t, deterministic=False)

                raw_actions = act_t.cpu().numpy().astype(np.float32)
                clipped_actions = np.clip(raw_actions, -1.0, 1.0)
                log_probs_np = logp_t.cpu().numpy().astype(np.float32)
                values_np = val_t.cpu().numpy().astype(np.float32)

                # Step all parallel headless MuJoCo simulations
                next_obs, rewards, terminateds, truncateds, infos = envs.step(clipped_actions)
                rewards_np = np.asarray(rewards, dtype=np.float32)
                term_np = np.asarray(terminateds, dtype=bool)
                trunc_np = np.asarray(truncateds, dtype=bool)
                done_np = term_np | trunc_np

                # Compute truncation bootstrap values using final_obs BEFORE marking done
                trunc_bootstrap = np.zeros(args.num_envs, dtype=np.float32)
                if np.any(trunc_np & ~term_np) and "final_obs" in infos:
                    final_obs_arr = infos["final_obs"]
                    for e in range(args.num_envs):
                        if trunc_np[e] and not term_np[e] and final_obs_arr[e] is not None:
                            trunc_bootstrap[e] = _compute_truncated_final_value(
                                model=model,
                                ctx_buf=ctx_buf,
                                env_idx=e,
                                final_obs=np.asarray(final_obs_arr[e], dtype=np.float32),
                                action_clipped=clipped_actions[e],
                                reward=float(rewards_np[e]),
                                device=device,
                            )

                # Record episode boundary in rolling window for next step's mask
                ctx_buf.mark_step_done(done_np)

                # Store raw sampled actions (exact log_prob match during PPO update)
                rollout_buf.add(
                    tokens=step_tokens,
                    actions=raw_actions,
                    log_probs=log_probs_np,
                    values=values_np,
                    rewards=rewards_np,
                    dones=done_np,
                    terminateds=term_np,
                    trunc_bootstrap_values=trunc_bootstrap,
                )

                # Track completed episode statistics
                ep_returns_running += rewards_np
                ep_lengths_running += 1
                if np.any(done_np):
                    final_infos = infos.get("final_info", None)
                    has_final = infos.get("_final_info", None)
                    for e in range(args.num_envs):
                        if not done_np[e]:
                            continue
                        recent_returns.append(float(ep_returns_running[e]))
                        recent_ep_lens.append(int(ep_lengths_running[e]))

                        reached = False
                        crashed = False
                        if final_infos is not None and has_final is not None and has_final[e]:
                            # Gymnasium VectorEnv stores per-env info dicts or vectorized dicts
                            if isinstance(final_infos, dict):
                                if "reached_goal" in final_infos:
                                    reached = bool(final_infos["reached_goal"][e])
                                if "crashed" in final_infos:
                                    crashed = bool(final_infos["crashed"][e])
                            else:
                                reached = bool(final_infos[e].get("reached_goal", False))
                                crashed = bool(final_infos[e].get("crashed", False))

                        recent_success.append(1.0 if reached else 0.0)
                        recent_crash.append(1.0 if crashed else 0.0)
                        if reached:
                            recent_ttg_steps.append(int(ep_lengths_running[e]))

                        ep_returns_running[e] = 0.0
                        ep_lengths_running[e] = 0

                # Prepare next token's (a_{t-1}, r_{t-1}), zeroing immediately after done == 1
                prev_action = clipped_actions.copy()
                prev_reward = rewards_np.copy()
                if np.any(done_np):
                    prev_action[done_np] = 0.0
                    prev_reward[done_np] = 0.0

                obs = next_obs
                total_steps += args.num_envs

            # --------------------------------------------------------------
            # 2. Compute GAE Advantages & Returns
            # --------------------------------------------------------------
            last_values = _compute_bootstrap_values(
                model=model,
                ctx_buf=ctx_buf,
                next_obs=obs,
                prev_action=prev_action,
                prev_reward=prev_reward,
                device=device,
            )
            rollout_buf.compute_gae(
                last_values=last_values,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
            )

            # --------------------------------------------------------------
            # 3. PPO Optimization over Contiguous Length-K Chunks
            # --------------------------------------------------------------
            # Optional linear learning-rate & entropy-bonus annealing
            frac = 1.0 - (iteration - 1) / max(1, args.iterations - 1)
            if not args.no_lr_anneal and args.iterations > 1:
                curr_lr = args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * frac)
                for pg in optimizer.param_groups:
                    pg["lr"] = curr_lr * pg.get("lr_scale", 1.0)

            curr_ent_coef = args.ent_coef if args.no_ent_anneal else (args.ent_coef * frac)

            model.train()
            pg_losses: List[float] = []
            vf_losses: List[float] = []
            entropies: List[float] = []
            approx_kls: List[float] = []

            kl_early_stopped = False
            for _epoch in range(args.ppo_epochs):
                epoch_kls: List[float] = []
                for mb in rollout_buf.iter_minibatches(
                    ctx_len=args.ctx_len,
                    minibatch_chunks=args.minibatch_chunks,
                    device=device,
                ):
                    new_logp, entropy, new_values = model.evaluate_sequences(
                        tokens=mb.tokens,
                        dones=mb.dones,
                        actions=mb.actions,
                    )

                    # Normalize advantages per mini-batch (plan.md Section 6)
                    adv = mb.advantages
                    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

                    # Importance sampling ratio & clipped PPO surrogate objective
                    log_ratio = new_logp - mb.log_probs
                    ratio = torch.exp(log_ratio)

                    with torch.no_grad():
                        # Unbiased Schulman k3 KL approximation >= 0
                        kl = float(((ratio - 1.0) - log_ratio).mean().item())

                    # Skip destructive mini-batch updates once at least one update
                    # has run this iteration (avoids skipping epoch 0 on chunk-edge KL).
                    if (
                        args.target_kl > 0.0
                        and (_epoch > 0 or len(pg_losses) > 0)
                        and kl > 1.5 * args.target_kl
                    ):
                        approx_kls.append(kl)
                        epoch_kls.append(kl)
                        entropies.append(float(entropy.mean().item()))
                        kl_early_stopped = True
                        break

                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                    policy_loss = -torch.min(surr1, surr2).mean()

                    # Huber (Smooth L1) value loss prevents rare +/-100 crash/goal
                    # returns from sending massive quadratic gradient spikes through
                    # the shared Transformer backbone (which destabilizes actor KL).
                    value_loss = F.smooth_l1_loss(new_values, mb.returns, beta=5.0)

                    # Entropy bonus (- ent_coef * H): lowering/annealing ent_coef
                    # toward 0 lets log_std shrink as the policy becomes confident.
                    entropy_mean = entropy.mean()

                    loss = (
                        policy_loss
                        + args.vf_coef * value_loss
                        - curr_ent_coef * entropy_mean
                    )

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()

                    pg_losses.append(float(policy_loss.item()))
                    vf_losses.append(float(value_loss.item()))
                    entropies.append(float(entropy_mean.item()))
                    approx_kls.append(kl)
                    epoch_kls.append(kl)

                if kl_early_stopped or (
                    args.target_kl > 0.0 and epoch_kls and float(np.mean(epoch_kls)) > args.target_kl
                ):
                    break

            # --------------------------------------------------------------
            # 4. Aggregate Metrics, Log Progress, Checkpoint & Update Plots
            # --------------------------------------------------------------
            iter_time = max(1e-6, time.perf_counter() - iter_start)
            fps = steps_per_iter / iter_time
            elapsed = time.perf_counter() - train_start_time
            done_iters = iteration - start_iter + 1
            remaining_iters = args.iterations - iteration
            eta_sec = (elapsed / done_iters) * remaining_iters

            mean_ret: Optional[float] = (
                float(np.mean(recent_returns)) if len(recent_returns) > 0 else None
            )
            succ_rate: Optional[float] = (
                float(np.mean(recent_success)) if len(recent_success) > 0 else None
            )
            crash_rate: Optional[float] = (
                float(np.mean(recent_crash)) if len(recent_crash) > 0 else None
            )
            mean_ep_len: Optional[float] = (
                float(np.mean(recent_ep_lens)) if len(recent_ep_lens) > 0 else None
            )
            mean_ttg: Optional[float] = (
                float(np.mean(recent_ttg_steps)) if len(recent_ttg_steps) > 0 else None
            )

            last_metrics = {
                "iteration": iteration,
                "total_steps": total_steps,
                "fps": round(fps, 1),
                "mean_return": None if mean_ret is None else round(mean_ret, 3),
                "success_rate": None if succ_rate is None else round(succ_rate, 4),
                "crash_rate": None if crash_rate is None else round(crash_rate, 4),
                "mean_ep_len": None if mean_ep_len is None else round(mean_ep_len, 2),
                "mean_ttg_steps": None if mean_ttg is None else round(mean_ttg, 2),
                "policy_loss": round(float(np.mean(pg_losses)) if pg_losses else 0.0, 5),
                "value_loss": round(float(np.mean(vf_losses)) if vf_losses else 0.0, 4),
                "entropy": round(float(np.mean(entropies)) if entropies else 0.0, 4),
                "approx_kl": round(float(np.mean(approx_kls)) if approx_kls else 0.0, 5),
                "episodes_logged": len(recent_returns),
            }
            history.append(last_metrics)

            # Save best model once we have a meaningful sample of completed episodes
            saved_best = False
            if mean_ret is not None and len(recent_returns) >= min(8, args.num_envs) and mean_ret > best_mean_return:
                best_mean_return = mean_ret
                save_checkpoint(
                    save_dir / "best_model.pt",
                    model,
                    optimizer,
                    iteration,
                    total_steps,
                    config,
                    last_metrics,
                )
                saved_best = True

            # Periodic checkpointing & plot refresh
            if iteration % args.save_interval == 0 or iteration == args.iterations:
                save_checkpoint(
                    save_dir / "latest_model.pt",
                    model,
                    optimizer,
                    iteration,
                    total_steps,
                    config,
                    last_metrics,
                )
                save_checkpoint(
                    save_dir / f"iter_{iteration:04d}.pt",
                    model,
                    optimizer,
                    iteration,
                    total_steps,
                    config,
                    last_metrics,
                )
                (save_dir / "training_history.json").write_text(
                    json.dumps(history, indent=2)
                )

            if iteration % args.plot_interval == 0 or iteration == args.iterations:
                save_training_plots(history, plot_dir)

            # Live terminal progress row
            if iteration % args.log_interval == 0 or iteration == args.iterations or saved_best:
                ret_s = f"{mean_ret:+8.2f}" if mean_ret is not None else f"{'n/a':>8}"
                succ_s = f"{100.0 * succ_rate:5.1f}%" if succ_rate is not None else f"{'n/a':>6}"
                crash_s = f"{100.0 * crash_rate:5.1f}%" if crash_rate is not None else f"{'n/a':>6}"
                len_s = f"{mean_ep_len:6.1f}" if mean_ep_len is not None else f"{'n/a':>6}"
                ttg_s = f"{mean_ttg:6.1f}" if mean_ttg is not None else f"{'n/a':>6}"
                star = " *BEST" if saved_best else ""

                print(
                    f"{iteration:4d}/{args.iterations:<4d} | "
                    f"{total_steps:9,d} | "
                    f"{fps:5.0f} | "
                    f"{ret_s} | "
                    f"{succ_s} | "
                    f"{crash_s} | "
                    f"{len_s} | "
                    f"{ttg_s} | "
                    f"{last_metrics['policy_loss']:+7.4f} | "
                    f"{last_metrics['value_loss']:7.2f} | "
                    f"{last_metrics['entropy']:5.2f} | "
                    f"{last_metrics['approx_kl']:7.4f} | "
                    f"{_format_duration(eta_sec):>7}{star}",
                    flush=True,
                )

    except KeyboardInterrupt:
        print("\n[Interrupted] Saving latest checkpoint, history, and reward plot...")
    finally:
        # Always persist latest weights, history, and plots cleanly on exit
        if current_iter >= start_iter:
            save_checkpoint(
                save_dir / "latest_model.pt",
                model,
                optimizer,
                current_iter,
                total_steps,
                config,
                last_metrics,
            )
            (save_dir / "training_history.json").write_text(json.dumps(history, indent=2))
            save_training_plots(history, plot_dir)
            print("=" * 102)
            print(f" Training finished at iteration {current_iter} ({total_steps:,} env steps).")
            print(f" Latest weights : {(save_dir / 'latest_model.pt').resolve()}")
            if (save_dir / "best_model.pt").exists():
                print(
                    f" Best weights   : {(save_dir / 'best_model.pt').resolve()} "
                    f"(return {best_mean_return:+.2f})"
                )
            print(f" Reward plot    : {(plot_dir / 'reward_vs_iterations.png').resolve()}")
            print(f" Full dashboard : {(plot_dir / 'training_curves.png').resolve()}")
            print("=" * 102)
        envs.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Headless Causal Transformer-PPO trainer for MuJoCo POMDP Car Navigation."
    )
    # Environment & POMDP settings
    parser.add_argument("--arena", type=str, default="default", choices=["default", "chicane", "open"])
    parser.add_argument("--num-envs", type=int, default=8, help="Number of parallel headless envs.")
    parser.add_argument("--async-envs", action="store_true", help="Use AsyncVectorEnv instead of SyncVectorEnv.")
    parser.add_argument("--n-rays", type=int, default=15, help="Number of +/-60 deg rangefinder rays.")
    parser.add_argument("--sensor-noise", action="store_true", help="Enable sigma=0.02 Gaussian noise on rays.")
    parser.add_argument(
        "--start-mode",
        type=str,
        default="mixed",
        choices=["mixed", "demo", "near_wall", "random", "fixed"],
        help="Start-pose distribution: mixed (random + near-wall), demo (forward-facing), near_wall, random, or fixed.",
    )
    parser.add_argument(
        "--near-wall-prob",
        type=float,
        default=0.40,
        help="Fraction of episodes initialized close to a wall/obstacle when --start-mode=mixed.",
    )
    parser.add_argument("--fixed-start", action="store_true", help="Shorthand for --start-mode fixed.")
    parser.add_argument("--max-steps", type=int, default=600, help="Max policy steps per episode (20 Hz).")
    parser.add_argument("--min-speed", type=float, default=0.35, help="Forward speed threshold (m/s) below which stall penalty applies.")
    parser.add_argument("--stall-penalty", type=float, default=0.10, help="Extra per-step penalty when forward_speed < min_speed (after step 5).")
    parser.add_argument("--timeout-penalty", type=float, default=20.0, help="Penalty applied on episode timeout (truncation without reaching goal).")
    parser.add_argument("--crash-penalty", type=float, default=35.0, help="Terminal penalty on chassis collision with a wall/obstacle.")

    # Transformer architecture
    parser.add_argument("--ctx-len", type=int, default=16, help="Causal Transformer context length K (16 or 32).")
    parser.add_argument("--d-model", type=int, default=64, help="Transformer latent width (64 or 128).")
    parser.add_argument("--n-layers", type=int, default=2, help="Number of Pre-LN Transformer layers.")
    parser.add_argument("--n-heads", type=int, default=4, help="Number of attention heads.")
    parser.add_argument("--no-gated", action="store_true", help="Use standard additive residuals instead of GTrXL GRU gating.")

    # PPO & GAE hyperparameters (matching plan.md Section 6)
    parser.add_argument("--iterations", type=int, default=300, help="Total PPO iterations.")
    parser.add_argument("--rollout-steps", type=int, default=256, help="Steps collected per env per iteration.")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="PPO epochs per iteration.")
    parser.add_argument("--minibatch-chunks", type=int, default=32, help="Length-K chunks per mini-batch.")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor.")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda.")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="PPO clipping epsilon.")
    parser.add_argument("--vf-coef", type=float, default=0.5, help="Value loss coefficient.")
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0.001,
        help="Initial entropy bonus coefficient (-ent_coef * H; lower lets entropy drop faster).",
    )
    parser.add_argument(
        "--no-ent-anneal",
        action="store_true",
        help="Keep ent_coef constant instead of linearly decaying it to 0.",
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial Adam learning rate.")
    parser.add_argument("--no-lr-anneal", action="store_true", help="Keep learning rate constant instead of linear decay.")
    parser.add_argument("--min-lr-ratio", type=float, default=0.2, help="Final LR fraction when annealing is active.")
    parser.add_argument(
        "--target-kl",
        type=float,
        default=0.015,
        help="Early-stop PPO epochs when approx KL exceeds this threshold (0 to disable).",
    )
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="Gradient clipping norm.")

    # Logging, checkpointing, plotting, runtime
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "auto", "mps", "cuda"])
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--plot-dir", type=str, default="plots")
    parser.add_argument("--log-interval", type=int, default=1, help="Print terminal progress every N iterations.")
    parser.add_argument("--save-interval", type=int, default=25, help="Save periodic checkpoints every N iterations.")
    parser.add_argument("--plot-interval", type=int, default=10, help="Refresh reward plots every N iterations.")
    parser.add_argument("--stat-window", type=int, default=50, help="Rolling episode window for return/rate stats.")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training.")
    parser.add_argument(
        "--plot-only",
        type=str,
        default=None,
        help="Regenerate plots from a saved training_history.json and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.plot_only:
        hist = json.loads(Path(args.plot_only).read_text())
        save_training_plots(hist, Path(args.plot_dir))
        print(f"Regenerated plots from {args.plot_only} -> {Path(args.plot_dir).resolve()}")
        return
    train(args)


if __name__ == "__main__":
    main()
