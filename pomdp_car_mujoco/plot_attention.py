"""Visualize Causal Transformer attention weights over the K-step POMDP context window.

Usage (after training a checkpoint):
    source .venv/bin/activate
    python -m pomdp_car_mujoco.plot_attention --checkpoint checkpoints/best_model.pt

Or test the visualization pipeline immediately on an untrained model:
    python -m pomdp_car_mujoco.plot_attention --untrained

Outputs ``plots/attention_analysis.png`` showing:
    1. Top-down 2D arena map with obstacles, goal, full car trajectory colored
       by true hidden speed, and the highlighted K-step attention window.
    2. Causal self-attention weight heatmaps for each Transformer layer (averaged
       across heads AND individual heads for the final layer), visually confirming
       causal masking (strictly zero above the diagonal).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from .buffer import ContextWindowBuffer  # noqa: E402
from .env import MuJoCoCarPOMDP  # noqa: E402
from .model import TransformerActorCritic  # noqa: E402


def run_and_plot_attention(args: argparse.Namespace) -> Path:
    device = torch.device("cpu")

    if args.untrained:
        cfg: Dict[str, Any] = {
            "arena": args.arena,
            "n_rays": 15,
            "obs_dim": 18,
            "act_dim": 2,
            "ctx_len": args.ctx_len,
            "d_model": 64,
            "n_layers": 2,
            "n_heads": 4,
            "sensor_noise": False,
        }
        model = TransformerActorCritic(
            obs_dim=cfg["obs_dim"],
            act_dim=cfg["act_dim"],
            ctx_len=cfg["ctx_len"],
            d_model=cfg["d_model"],
            n_layers=cfg["n_layers"],
            n_heads=cfg["n_heads"],
        ).to(device)
        title_suffix = "Untrained Model (Structure Demo)"
    else:
        if not args.checkpoint:
            raise ValueError("Provide --checkpoint <path.pt> or pass --untrained.")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        model = TransformerActorCritic(
            obs_dim=int(cfg["obs_dim"]),
            act_dim=int(cfg["act_dim"]),
            ctx_len=int(cfg["ctx_len"]),
            d_model=int(cfg["d_model"]),
            n_layers=int(cfg["n_layers"]),
            n_heads=int(cfg["n_heads"]),
            gated=bool(cfg.get("gated", False)),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        title_suffix = f"Checkpoint: {Path(args.checkpoint).name}"

    model.eval()
    ctx_len = int(cfg["ctx_len"])

    env = MuJoCoCarPOMDP(
        arena=str(cfg.get("arena", args.arena)),
        n_rays=int(cfg.get("n_rays", 15)),
        sensor_noise=bool(cfg.get("sensor_noise", False)),
    )
    ctx_buf = ContextWindowBuffer(
        num_envs=1, ctx_len=ctx_len, obs_dim=env.obs_dim, act_dim=env.act_dim
    )

    obs, info = env.reset(seed=args.seed)
    prev_action = np.zeros((1, env.act_dim), dtype=np.float32)
    prev_reward = np.zeros((1,), dtype=np.float32)

    traj_x: List[float] = [info["true_state"]["x"]]
    traj_y: List[float] = [info["true_state"]["y"]]
    traj_speed: List[float] = [info["true_state"]["planar_speed"]]
    min_rays: List[float] = []
    attn_history: List[List[np.ndarray]] = []  # step -> [layer -> (n_heads, K, K)]

    for _step in range(env.max_steps):
        ctx_buf.push_token(obs[None, :], prev_action, prev_reward)
        tokens_t, dones_t = ctx_buf.get_tensors(device)
        act_t, _, _, attn_list = model.act(
            tokens_t, dones_t, deterministic=True, return_attn=True
        )
        assert attn_list is not None
        attn_history.append([a[0].cpu().numpy() for a in attn_list])
        min_rays.append(float(np.min(obs[: env.n_rays]) * env.ray_cutoff))

        action = np.clip(act_t[0].cpu().numpy().astype(np.float32), -1.0, 1.0)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        traj_x.append(info["true_state"]["x"])
        traj_y.append(info["true_state"]["y"])
        traj_speed.append(info["true_state"]["planar_speed"])

        ctx_buf.mark_step_done(np.array([done], dtype=np.float32))
        prev_action[0] = action
        prev_reward[0] = reward
        if done:
            break

    n_steps = len(attn_history)
    if args.step is not None:
        snap_idx = max(0, min(n_steps - 1, args.step))
    else:
        # Automatically pick the step with closest obstacle proximity once window is full
        start_search = min(ctx_len, max(0, n_steps - 1))
        sub_rays = min_rays[start_search:]
        snap_idx = start_search + int(np.argmin(sub_rays))

    snap_attn_layers = attn_history[snap_idx]  # list of [n_heads, K, K]
    n_layers = len(snap_attn_layers)
    n_heads = snap_attn_layers[0].shape[0]

    # ------------------------------------------------------------------
    # Build Figure: Top Row = Arena Trajectory + Mean Layer Attention
    #               Bottom Row = Per-Head Attention (Final Layer)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(14, 9), dpi=140)
    gs = fig.add_gridspec(2, max(n_heads, 3), height_ratios=[1.15, 1.0])

    # Panel (0, 0:2): Bird's-eye Arena Trajectory
    ax_map = fig.add_subplot(gs[0, :2])
    arena = env.arena_config
    ax_map.set_xlim(-arena.half_width - 0.5, arena.half_width + 0.5)
    ax_map.set_ylim(-arena.half_height - 0.5, arena.half_height + 0.5)
    ax_map.set_aspect("equal")

    # Outer border
    ax_map.add_patch(
        patches.Rectangle(
            (-arena.half_width, -arena.half_height),
            2 * arena.half_width,
            2 * arena.half_height,
            fill=False,
            edgecolor="#374151",
            linewidth=2.2,
        )
    )
    # Obstacles
    for obs_spec in arena.obstacles:
        ax_map.add_patch(
            patches.Rectangle(
                (obs_spec.x - obs_spec.half_x, obs_spec.y - obs_spec.half_y),
                2 * obs_spec.half_x,
                2 * obs_spec.half_y,
                facecolor="#C84B31",
                edgecolor="#7F1D1D",
                alpha=0.85,
            )
        )
    # Goal circle
    ax_map.add_patch(
        patches.Circle(
            arena.goal_pos,
            arena.goal_radius,
            facecolor="#22C55E",
            edgecolor="#15803D",
            alpha=0.4,
            linewidth=1.5,
        )
    )

    sc = ax_map.scatter(
        traj_x, traj_y, c=traj_speed, cmap="viridis", s=14, zorder=4, label="Car path (color=true speed)"
    )
    fig.colorbar(sc, ax=ax_map, fraction=0.046, pad=0.04, label="True Speed (m/s)")

    # Highlight the K-step context window leading up to snap_idx
    win_start = max(0, snap_idx - ctx_len + 1)
    ax_map.plot(
        traj_x[win_start : snap_idx + 1],
        traj_y[win_start : snap_idx + 1],
        color="#F59E0B",
        linewidth=3.0,
        zorder=5,
        label=f"{ctx_len}-step window (step {snap_idx})",
    )
    ax_map.scatter([traj_x[snap_idx]], [traj_y[snap_idx]], color="#EF4444", s=70, zorder=6, marker="X")
    ax_map.set_title(f"Episode Trajectory & Snapshot Step {snap_idx} ({n_steps} total steps)")
    ax_map.set_xlabel("X (m)")
    ax_map.set_ylabel("Y (m)")
    ax_map.legend(loc="lower right", fontsize=8)
    ax_map.grid(True, linestyle=":", alpha=0.4)

    # Panel (0, 2:): Final-query attention profile across layers
    ax_prof = fig.add_subplot(gs[0, 2:])
    rel_offsets = np.arange(-(ctx_len - 1), 1)  # [-K+1, ..., 0] where 0 = current token
    for layer_idx, layer_attn in enumerate(snap_attn_layers):
        # Last query row (-1) averaged over heads
        last_query_weights = layer_attn[:, -1, :].mean(axis=0)
        ax_prof.plot(
            rel_offsets,
            last_query_weights,
            marker="o",
            linewidth=2.0,
            label=f"Layer {layer_idx + 1} (mean over {n_heads} heads)",
        )
    ax_prof.set_title(f"Current-Step Attention Distribution over Past {ctx_len} Tokens")
    ax_prof.set_xlabel("Relative Step Offset (0 = current step t)")
    ax_prof.set_ylabel("Attention Weight")
    ax_prof.grid(True, linestyle=":", alpha=0.45)
    ax_prof.legend(loc="upper left", fontsize=9)

    # Bottom row: Per-head full [K, K] causal attention matrices for the last layer
    last_layer_attn = snap_attn_layers[-1]  # [n_heads, K, K]
    for h in range(n_heads):
        ax_h = fig.add_subplot(gs[1, h])
        im = ax_h.imshow(
            last_layer_attn[h],
            vmin=0.0,
            vmax=max(0.25, float(np.max(last_layer_attn[h]))),
            cmap="magma",
            aspect="equal",
        )
        ax_h.set_title(f"Layer {n_layers} — Head {h + 1}")
        ax_h.set_xlabel("Key Position (Past)")
        if h == 0:
            ax_h.set_ylabel("Query Position (Present)")
        fig.colorbar(im, ax=ax_h, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Causal Transformer Attention Analysis — {title_suffix}",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved attention visualization -> {out_path.resolve()}")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize Causal Transformer attention weights.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained .pt checkpoint.")
    parser.add_argument("--untrained", action="store_true", help="Run with fresh untrained model for testing.")
    parser.add_argument("--arena", type=str, default="default", choices=["default", "chicane", "open"])
    parser.add_argument("--ctx-len", type=int, default=16)
    parser.add_argument("--step", type=int, default=None, help="Specific episode step to visualize.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=str, default="plots/attention_analysis.png")
    return parser.parse_args()


def main() -> None:
    run_and_plot_attention(parse_args())


if __name__ == "__main__":
    main()
