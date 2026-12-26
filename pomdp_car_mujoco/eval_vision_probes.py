"""Task 5: Vision POMDP Diagnostic Probes (ViT Attention Overlays + Temporal Linear Probes).

Loads a trained vision checkpoint (``--obs-mode vision``) and runs two diagnostics:

1. **ViT Attention Map Overlay** (``vit_attention_grid.png`` & ``vit_attention_rollout.gif``):
   Extracts the ``[CLS]``-to-patch attention weights from the **last ViT layer**,
   upsamples the ``8x8`` spatial map onto the raw ``64x64`` / ``84x84`` egocentric
   camera frame, and overlays it as an inferno heatmap so you can directly see
   whether the ViT attends to track curbs, lane lines, corners, and rival cars.

2. **Single-Frame vs. Temporal Linear Probes** (``linear_probes.png`` & ``probe_metrics.json``):
   Collects ~2,000 rollout steps and fits standardized Ridge regressions predicting:
     - **True forward speed** (m/s)
     - **Nearest-wall distance** (m)
   comparing single-frame ViT embeddings ``e_t`` against temporal GTrXL beliefs ``z_t``
   on a strict chronological 80/20 train/test split (zero adjacent-frame leakage).

Usage:
    source .venv/bin/activate
    python -m pomdp_car_mujoco.eval_vision_probes \
        --checkpoint checkpoints_race_grand_prix_2cars_vision_auxray/latest_race_model.pt \
        --out-dir plots_vision_probes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from .buffer import ContextWindowBuffer  # noqa: E402
from .eval_view import _load_policy  # noqa: E402
from .race_env import MuJoCoRacePOMDP  # noqa: E402
from .train_ppo import resolve_device  # noqa: E402


def _ridge_probe_r2(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 1.0,
    train_frac: float = 0.8,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Fit closed-form standardized Ridge Regression on a chronological train/test split.

    Using a chronological block split (first 80% train, last 20% test) prevents
    consecutive frames from leaking across splits so test R^2 measures genuine
    representation quality.
    """
    n = len(y)
    split = max(10, int(n * train_frac))
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    X_tr_n = (X_tr - mu) / sd
    X_te_n = (X_te - mu) / sd

    # Append bias column (unpenalized)
    ones_tr = np.ones((X_tr_n.shape[0], 1), dtype=np.float64)
    ones_te = np.ones((X_te_n.shape[0], 1), dtype=np.float64)
    A_tr = np.hstack([X_tr_n.astype(np.float64), ones_tr])
    A_te = np.hstack([X_te_n.astype(np.float64), ones_te])

    d = A_tr.shape[1]
    reg = np.eye(d, dtype=np.float64) * float(alpha)
    reg[-1, -1] = 0.0  # Do not regularize intercept

    w = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_tr.astype(np.float64))
    y_pred = A_te @ w

    ss_res = float(np.sum((y_te - y_pred) ** 2))
    ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-9)
    return float(r2), y_te.astype(np.float32), y_pred.astype(np.float32)


def _blend_attention_overlay(
    frame_chw: np.ndarray,
    attn_hw: np.ndarray,
    out_size: int = 224,
    alpha: float = 0.48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Upsample [CLS]-to-patch attention map and overlay an inferno heatmap on the RGB frame.

    Supports both square ``(H, H)`` and rectangular panoramic ``(H, 2*H)`` frames,
    scaling width proportionally to preserve the exact aspect ratio.
    """
    _, in_h, in_w = frame_chw.shape
    out_h = int(out_size)
    out_w = max(1, int(round(out_h * (in_w / max(in_h, 1)))))

    rgb_hwc = np.clip(np.transpose(frame_chw, (1, 2, 0)), 0.0, 1.0)
    raw_u8 = (rgb_hwc * 255.0).astype(np.uint8)
    raw_up = np.asarray(
        Image.fromarray(raw_u8).resize((out_w, out_h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    # Upsample (grid_h, grid_w) attention smoothly via PyTorch bilinear interpolation
    a_t = torch.from_numpy(attn_hw).float().unsqueeze(0).unsqueeze(0)
    a_up = F.interpolate(a_t, size=(out_h, out_w), mode="bilinear", align_corners=False)[0, 0].numpy()
    a_min, a_max = float(a_up.min()), float(a_up.max())
    a_norm = (a_up - a_min) / max(a_max - a_min, 1e-8)

    heat_rgb = cm.inferno(a_norm)[..., :3].astype(np.float32)
    blended = np.clip((1.0 - alpha) * raw_up + alpha * heat_rgb, 0.0, 1.0)
    return (raw_up * 255.0).astype(np.uint8), (blended * 255.0).astype(np.uint8)


def run_probes(args: argparse.Namespace) -> Dict[str, float]:
    device = resolve_device(args.device)
    ckpt_path = Path(args.checkpoint)
    model, cfg = _load_policy(ckpt_path, device)
    if str(cfg.get("obs_mode", "raycast")) != "vision":
        raise ValueError(
            f"Checkpoint {ckpt_path} has obs_mode='{cfg.get('obs_mode', 'raycast')}'; "
            "eval_vision_probes.py requires a vision-mode checkpoint."
        )

    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent / "vision_probes"
    out_dir.mkdir(parents=True, exist_ok=True)

    track = args.track if args.track else str(cfg.get("track", "grand_prix"))
    num_cars = int(cfg.get("num_cars", 2))
    image_size = int(cfg.get("image_size", 64))
    vision_pano = bool(cfg.get("vision_pano", False))
    action_repeat = int(cfg.get("action_repeat", 2))
    ctx_len = int(cfg["ctx_len"])
    reward_scale = float(cfg.get("reward_scale", 1.0))

    env = MuJoCoRacePOMDP(
        track=track,
        num_cars=num_cars,
        n_rays=int(cfg.get("n_rays", 15)),
        ray_cutoff=float(cfg.get("ray_cutoff", 8.0)),
        side_ray_cutoff=float(cfg.get("side_ray_cutoff", 4.0)),
        torque_control=bool(cfg.get("torque_control", True)),
        speed_mean=float(cfg.get("speed_mean", 5.5)),
        speed_std=float(cfg.get("speed_std", 0.75)),
        obs_mode="vision",
        image_size=image_size,
        vision_pano=vision_pano,
        action_repeat=action_repeat,
        start_mode="rolling",
        sensor_noise=True,
        continue_on_crash=True,
        max_steps=800 // action_repeat,
    )

    ctx_buf = ContextWindowBuffer(num_cars, ctx_len, model.obs_dim, model.act_dim)
    obs, info = env.reset(seed=args.seed)
    prev_act = np.zeros((num_cars, 2), dtype=np.float32)
    prev_rew = np.zeros((num_cars,), dtype=np.float32)

    e_samples: List[np.ndarray] = []
    z_samples: List[np.ndarray] = []
    speed_samples: List[float] = []
    wall_samples: List[float] = []

    clip_raw: List[np.ndarray] = []
    clip_attn: List[np.ndarray] = []
    clip_meta: List[Tuple[int, float, float]] = []

    grid_h, grid_w = model.vision_encoder.grid_h, model.vision_encoder.grid_w
    total_collected = 0
    step_idx = 0

    try:
        while total_collected < args.probe_steps:
            step_idx += 1
            frames_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                want_clip = len(clip_raw) < args.clip_steps
                e_t, vit_attn = model.encode_vision(frames_t, return_attn=want_clip)
                e_np = e_t.cpu().numpy().astype(np.float32)
                obs_feat = (
                    np.concatenate([e_np, env.get_side_rays()], axis=-1)
                    if model.vision_side_dim > 0
                    else e_np
                )
                ctx_buf.push_token(obs_feat, prev_act, prev_rew)
                toks_t, dones_t = ctx_buf.get_tensors(device)
                z_seq, _ = model.encode(toks_t, dones=dones_t, return_attn=False)
                z_last = z_seq[:, -1, :]  # [N, d_model]
                dist, _ = model._dist_and_value_from_latent(z_last)
                act_t = dist.mean if args.deterministic else dist.sample()
                z_np = z_last.cpu().numpy().astype(np.float32)

            # Record car 0 clip frames + last-layer [CLS]-to-patch attention heatmap
            if want_clip and env.alive[0] and vit_attn is not None:
                # vit_attn: [N, heads, 1+G*G, 1+G*G] -> car 0, mean across heads, CLS -> patches
                cls_to_patches = vit_attn[0, :, 0, 1:].mean(dim=0).cpu().numpy()
                attn_map = cls_to_patches.reshape(grid_h, grid_w)
                clip_raw.append(obs[0].copy())
                clip_attn.append(attn_map)
                c0_spd = float(info["true_state"]["cars"][0]["forward_speed"])
                c0_wall = float(info["min_wall_dist"][0])
                clip_meta.append((step_idx, c0_spd, c0_wall))

            # Record probe dataset across all ALIVE cars
            for i in range(num_cars):
                if env.alive[i]:
                    e_samples.append(e_np[i])
                    z_samples.append(z_np[i])
                    speed_samples.append(float(info["true_state"]["cars"][i]["forward_speed"]))
                    wall_samples.append(float(info["min_wall_dist"][i]))
                    total_collected += 1

            acts = np.clip(act_t.cpu().numpy().astype(np.float32), -1.0, 1.0)
            if args.steer_deadzone > 0.0:
                acts[:, 1] = np.where(np.abs(acts[:, 1]) < args.steer_deadzone, 0.0, acts[:, 1])
            obs, rews, term, trunc, info = env.step(acts)
            done = term | trunc
            ctx_buf.mark_step_done((done | (~env.alive)).astype(np.float32))
            prev_act = np.where((done | (~env.alive))[:, None], 0.0, acts)
            prev_rew = np.where(done | (~env.alive), 0.0, rews * reward_scale)

            if info.get("race_over", False):
                obs, info = env.reset()
                ctx_buf.reset_all()
                prev_act.fill(0.0)
                prev_rew.fill(0.0)
    finally:
        env.close()

    # 1. Save ViT Attention Grid PNG & Rollout GIF
    if clip_raw:
        n_show = min(8, len(clip_raw))
        pick_idx = np.linspace(0, len(clip_raw) - 1, n_show, dtype=int)
        fig, axes = plt.subplots(2, n_show, figsize=(2.4 * n_show, 5.2), dpi=140)
        if n_show == 1:
            axes = axes[:, None]
        for col, ci in enumerate(pick_idx):
            raw_u8, ov_u8 = _blend_attention_overlay(clip_raw[ci], clip_attn[ci], out_size=192)
            st_i, spd_i, w_i = clip_meta[ci]
            axes[0, col].imshow(raw_u8)
            axes[0, col].set_title(f"t={st_i}\nv={spd_i:.1f}m/s, w={w_i:.1f}m", fontsize=8)
            axes[0, col].axis("off")
            axes[1, col].imshow(ov_u8)
            axes[1, col].axis("off")
        axes[0, 0].set_ylabel("Raw Ego RGB", fontsize=10, fontweight="bold")
        axes[1, 0].set_ylabel("ViT [CLS] Attn", fontsize=10, fontweight="bold")
        fig.suptitle(
            f"Last-Layer ViT [CLS]-to-Patch Attention Overlay ({ckpt_path.parent.name})",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(out_dir / "vit_attention_grid.png")
        plt.close(fig)

        # Animated GIF (side-by-side for square; stacked Top/Bottom for wide pano)
        gif_imgs: List[Image.Image] = []
        for ci in range(len(clip_raw)):
            raw_u8, ov_u8 = _blend_attention_overlay(clip_raw[ci], clip_attn[ci], out_size=192)
            ph, pw = raw_u8.shape[:2]
            st_i, spd_i, w_i = clip_meta[ci]
            if pw > ph:
                canvas = Image.new("RGB", (pw + 8, 2 * ph + 52), (15, 23, 42))
                canvas.paste(Image.fromarray(raw_u8), (4, 24))
                canvas.paste(Image.fromarray(ov_u8), (4, 24 + ph + 24))
                draw = ImageDraw.Draw(canvas)
                draw.text((8, 6), f"Raw Pano [L|F|R] ({env.image_height}x{env.image_width})  t={st_i}", fill=(240, 244, 248))
                draw.text((8, 24 + ph + 6), f"ViT Attn | v={spd_i:.1f}m/s w={w_i:.1f}m", fill=(253, 186, 116))
            else:
                canvas = Image.new("RGB", (2 * pw + 12, ph + 32), (15, 23, 42))
                canvas.paste(Image.fromarray(raw_u8), (4, 28))
                canvas.paste(Image.fromarray(ov_u8), (pw + 8, 28))
                draw = ImageDraw.Draw(canvas)
                draw.text((8, 6), f"Raw Ego ({image_size}x{image_size})  t={st_i}", fill=(240, 244, 248))
                draw.text((pw + 10, 6), f"ViT Attn | v={spd_i:.1f}m/s w={w_i:.1f}m", fill=(253, 186, 116))
            gif_imgs.append(canvas.quantize(colors=128))
        gif_imgs[0].save(
            str(out_dir / "vit_attention_rollout.gif"),
            save_all=True,
            append_images=gif_imgs[1:],
            duration=100,
            loop=0,
            optimize=True,
        )

    # 2. Fit Linear Probes: e_t (ViT only) vs. z_t (ViT + GTrXL)
    E = np.asarray(e_samples[: args.probe_steps], dtype=np.float32)
    Z = np.asarray(z_samples[: args.probe_steps], dtype=np.float32)
    y_spd = np.asarray(speed_samples[: args.probe_steps], dtype=np.float32)
    y_wall = np.asarray(wall_samples[: args.probe_steps], dtype=np.float32)

    r2_spd_e, yt_s, yp_se = _ridge_probe_r2(E, y_spd, alpha=args.ridge_alpha)
    r2_spd_z, _, yp_sz = _ridge_probe_r2(Z, y_spd, alpha=args.ridge_alpha)
    r2_wall_e, yt_w, yp_we = _ridge_probe_r2(E, y_wall, alpha=args.ridge_alpha)
    r2_wall_z, _, yp_wz = _ridge_probe_r2(Z, y_wall, alpha=args.ridge_alpha)

    # Save 2x2 Linear Probe Diagnostic Scatter Plot
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2), dpi=140)
    panels = [
        (axes[0, 0], yt_s, yp_se, f"True Speed from e_t (ViT only) — R² = {r2_spd_e:.3f}", "Speed (m/s)", "#3B82F6"),
        (axes[0, 1], yt_s, yp_sz, f"True Speed from z_t (ViT + GTrXL) — R² = {r2_spd_z:.3f}", "Speed (m/s)", "#10B981"),
        (axes[1, 0], yt_w, yp_we, f"Nearest Wall from e_t (ViT only) — R² = {r2_wall_e:.3f}", "Wall Dist (m)", "#F59E0B"),
        (axes[1, 1], yt_w, yp_wz, f"Nearest Wall from z_t (ViT + GTrXL) — R² = {r2_wall_z:.3f}", "Wall Dist (m)", "#8B5CF6"),
    ]
    for ax, yt, yp, title, unit, col in panels:
        ax.scatter(yt, yp, s=10, alpha=0.45, color=col)
        lo, hi = float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.1, alpha=0.7)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel(f"True {unit}")
        ax.set_ylabel(f"Predicted {unit}")
        ax.grid(True, ls=":", alpha=0.45)
    fig.suptitle(
        f"Linear Probe R² — Single-Frame ViT (e_t) vs. Temporal GTrXL (z_t) [{len(y_spd)} steps]",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "linear_probes.png")
    plt.close(fig)

    metrics = {
        "checkpoint": str(ckpt_path),
        "n_samples": int(len(y_spd)),
        "r2_speed_vit_e": round(r2_spd_e, 4),
        "r2_speed_gtrxl_z": round(r2_spd_z, 4),
        "delta_r2_speed": round(r2_spd_z - r2_spd_e, 4),
        "r2_wall_vit_e": round(r2_wall_e, 4),
        "r2_wall_gtrxl_z": round(r2_wall_z, 4),
        "delta_r2_wall": round(r2_wall_z - r2_wall_e, 4),
    }
    (out_dir / "probe_metrics.json").write_text(json.dumps(metrics, indent=2))

    print("=" * 84)
    print(f" Vision Probe Report: {ckpt_path} ({len(y_spd)} active steps, 80/20 chrono split)")
    print("=" * 84)
    print(f"{'Target Quantity':<26} | {'e_t (ViT only)':>15} | {'z_t (ViT+GTrXL)':>16} | {'Temporal Gain':>14}")
    print("-" * 84)
    print(
        f"{'True Car Speed (m/s)':<26} | {r2_spd_e:>15.4f} | {r2_spd_z:>16.4f} | {r2_spd_z - r2_spd_e:>+14.4f}"
    )
    print(
        f"{'Nearest Wall Dist (m)':<26} | {r2_wall_e:>15.4f} | {r2_wall_z:>16.4f} | {r2_wall_z - r2_wall_e:>+14.4f}"
    )
    print("=" * 84)
    print(f" Attention grid : {(out_dir / 'vit_attention_grid.png').resolve()}")
    print(f" Attention GIF  : {(out_dir / 'vit_attention_rollout.gif').resolve()}")
    print(f" Probe scatter  : {(out_dir / 'linear_probes.png').resolve()}")
    return metrics


def record_full_race_attention_gif(
    checkpoint: Path,
    out_gif: Path,
    seed: int = 12,
    car_idx: int = 0,
    track: str | None = None,
    device_str: str = "auto",
    panel_size: int = 256,
    deterministic: bool = True,
    steer_deadzone: float = 0.0,
) -> Dict[str, object]:
    """Record an ENTIRE race from a single car's egocentric camera as a split GIF.

    Left half:  Raw egocentric RGB camera feed (without attention overlay).
    Right half: Exact same frame with last-layer ViT ``[CLS]``-to-patch attention
                heatmap overlaid in inferno colormap.
    """
    device = resolve_device(device_str)
    model, cfg = _load_policy(checkpoint, device)
    if str(cfg.get("obs_mode", "raycast")) != "vision":
        raise ValueError("record_full_race_attention_gif requires a vision-mode checkpoint.")

    use_track = track if track else str(cfg.get("track", "grand_prix"))
    num_cars = int(cfg.get("num_cars", 2))
    image_size = int(cfg.get("image_size", 64))
    vision_pano = bool(cfg.get("vision_pano", False))
    action_repeat = int(cfg.get("action_repeat", 2))
    ctx_len = int(cfg["ctx_len"])
    reward_scale = float(cfg.get("reward_scale", 1.0))

    env = MuJoCoRacePOMDP(
        track=use_track,
        num_cars=num_cars,
        n_rays=int(cfg.get("n_rays", 15)),
        ray_cutoff=float(cfg.get("ray_cutoff", 8.0)),
        side_ray_cutoff=float(cfg.get("side_ray_cutoff", 4.0)),
        torque_control=bool(cfg.get("torque_control", True)),
        speed_mean=float(cfg.get("speed_mean", 5.5)),
        speed_std=float(cfg.get("speed_std", 0.75)),
        obs_mode="vision",
        image_size=image_size,
        vision_pano=vision_pano,
        action_repeat=action_repeat,
        start_mode="demo",
        sensor_noise=True,
        continue_on_crash=True,
        max_steps=800 // action_repeat,
    )

    ctx_buf = ContextWindowBuffer(num_cars, ctx_len, model.obs_dim, model.act_dim)
    obs, info = env.reset(seed=seed)
    prev_act = np.zeros((num_cars, 2), dtype=np.float32)
    prev_rew = np.zeros((num_cars,), dtype=np.float32)
    grid_h, grid_w = model.vision_encoder.grid_h, model.vision_encoder.grid_w

    pil_frames: List[Image.Image] = []
    car_name = env.car_names[car_idx]
    pad = 8
    header_h = 34
    footer_h = 30
    panel_h = 200 if vision_pano else panel_size
    panel_w = (2 * panel_h) if vision_pano else panel_size
    if vision_pano:
        total_w = panel_w + 2 * pad
        total_h = header_h + panel_h + header_h + panel_h + footer_h
    else:
        total_w = 2 * panel_w + 3 * pad
        total_h = header_h + panel_h + footer_h

    try:
        for step in range(1, env.max_steps + 1):
            frames_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                e_t, vit_attn = model.encode_vision(frames_t, return_attn=True)
                e_np = e_t.cpu().numpy().astype(np.float32)
                obs_feat = (
                    np.concatenate([e_np, env.get_side_rays()], axis=-1)
                    if model.vision_side_dim > 0
                    else e_np
                )
                ctx_buf.push_token(obs_feat, prev_act, prev_rew)
                toks_t, dones_t = ctx_buf.get_tensors(device)
                act_t, _, _, _ = model.act(toks_t, dones_t, deterministic=deterministic)

            acts = np.clip(act_t.cpu().numpy().astype(np.float32), -1.0, 1.0)
            if steer_deadzone > 0.0:
                acts[:, 1] = np.where(np.abs(acts[:, 1]) < steer_deadzone, 0.0, acts[:, 1])
            cls_to_patches = vit_attn[car_idx, :, 0, 1:].mean(dim=0).cpu().numpy()
            attn_map = cls_to_patches.reshape(grid_h, grid_w)

            # Render crisp frame (Side-by-side for square; Top Raw / Bottom Attn for wide pano)
            raw_u8, ov_u8 = _blend_attention_overlay(obs[car_idx], attn_map, out_size=panel_h, alpha=0.48)
            c_state = info["true_state"]["cars"][car_idx]
            spd = float(c_state["forward_speed"])
            w_dist = float(info["min_wall_dist"][car_idx])
            progs = np.array([float(c["progress_m"]) for c in info["true_state"]["cars"]], dtype=np.float32)
            rank = 1 + int(np.sum(progs > progs[car_idx]))
            pct = min(100.0, 100.0 * float(c_state["progress_m"]) / env.target_race_dist)

            obs, rews, term, trunc, info = env.step(acts)
            done = term | trunc
            ctx_buf.mark_step_done((done | (~env.alive)).astype(np.float32))
            prev_act = np.where((done | (~env.alive))[:, None], 0.0, acts)
            prev_rew = np.where(done | (~env.alive), 0.0, rews * reward_scale)

            race_over = bool(info.get("race_over", False))
            if race_over:
                pct = min(100.0, 100.0 * float(info["progress_m"][car_idx]) / env.target_race_dist)

            canvas = Image.new("RGB", (total_w, total_h), (15, 23, 42))
            draw = ImageDraw.Draw(canvas)
            if vision_pano:
                canvas.paste(Image.fromarray(raw_u8), (pad, header_h))
                canvas.paste(Image.fromarray(ov_u8), (pad, header_h + panel_h + header_h))
                # Draw subtle seam dividers at Left|Front (1/4) and Front|Right (3/4)
                for y0 in (header_h, header_h + panel_h + header_h):
                    for x_div in (pad + panel_w // 4, pad + 3 * panel_w // 4):
                        draw.line([(x_div, y0), (x_div, y0 + panel_h)], fill=(203, 213, 225), width=1)
                draw.text(
                    (pad + 4, 10),
                    f"{car_name} (P{rank}) Raw Pano [LEFT | FRONT | RIGHT] ({env.image_height}x{env.image_width})  t={step * env.dt:4.1f}s",
                    fill=(241, 245, 249),
                )
                draw.text(
                    (pad + 4, header_h + panel_h + 10),
                    f"ViT [CLS] Attention Overlay ({grid_h}x{grid_w})   Lap: {pct:5.1f}%",
                    fill=(253, 186, 116),
                )
                footer_y = header_h + panel_h + header_h + panel_h + 8
                banner_cy = header_h + panel_h + header_h // 2
            else:
                canvas.paste(Image.fromarray(raw_u8), (pad, header_h))
                canvas.paste(Image.fromarray(ov_u8), (2 * pad + panel_w, header_h))
                draw.text(
                    (pad + 4, 10),
                    f"{car_name} (P{rank}) Raw Ego Cam ({image_size}x{image_size})  t={step * env.dt:4.1f}s",
                    fill=(241, 245, 249),
                )
                draw.text(
                    (2 * pad + panel_w + 4, 10),
                    f"ViT [CLS] Attention Overlay   Lap: {pct:5.1f}%",
                    fill=(253, 186, 116),
                )
                footer_y = header_h + panel_h + 8
                banner_cy = header_h + panel_h // 2
            draw.text(
                (pad + 4, footer_y),
                f"Speed: {spd:+4.1f} m/s  |  Wall: {w_dist:3.1f} m  |  Throttle: {acts[car_idx,0]:+.2f}  Steer: {acts[car_idx,1]:+.2f}",
                fill=(186, 230, 253),
            )
            if race_over and info.get("winner") is not None:
                draw.rectangle([(total_w // 2 - 145, banner_cy - 20), (total_w // 2 + 145, banner_cy + 20)], fill=(16, 185, 129))
                draw.text(
                    (total_w // 2 - 120, banner_cy - 6),
                    f"FINISH! 1ST PLACE: {info['winner']} ({step * env.dt:.1f}s)",
                    fill=(255, 255, 255),
                )

            q_frame = canvas.quantize(colors=128)
            pil_frames.append(q_frame)
            if race_over or not env.alive[car_idx]:
                for _ in range(15):
                    pil_frames.append(q_frame)
                break
    finally:
        env.close()

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    # 10 fps matches real-time action_repeat=2 (dt = 0.10 s/frame -> 100 ms duration)
    pil_frames[0].save(
        str(out_gif),
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(round(env.dt * 1000)),
        loop=0,
        optimize=True,
    )
    size_mb = out_gif.stat().st_size / (1024 * 1024)
    print(
        f"Saved full-race split camera+attention GIF ({len(pil_frames)} frames, "
        f"{size_mb:.2f} MB) -> {out_gif.resolve()}"
    )
    return {
        "frames": len(pil_frames),
        "size_mb": round(size_mb, 2),
        "winner": info.get("winner"),
        "steps": step,
        "time_s": round(step * env.dt, 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 5: ViT Attention & Temporal Linear Probes.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to vision checkpoint .pt")
    parser.add_argument("--track", type=str, default=None, help="Optional track override.")
    parser.add_argument("--probe-steps", type=int, default=2000, help="Active car steps for linear probes.")
    parser.add_argument("--clip-steps", type=int, default=80, help="Frames for attention overlay grid & GIF.")
    parser.add_argument("--ridge-alpha", type=float, default=1.0, help="Ridge L2 regularization.")
    parser.add_argument("--deterministic", action="store_true", help="Use deterministic policy actions.")
    parser.add_argument("--device", type=str, default="auto", choices=["cpu", "auto", "mps", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--full-race-gif", type=str, default=None, help="Optional output path for full-race split raw vs attention GIF.")
    parser.add_argument("--car-idx", type=int, default=0, help="Which car's egocentric camera to record for --full-race-gif.")
    parser.add_argument(
        "--steer-deadzone",
        type=float,
        default=0.0,
        help="Optional inference steering deadzone in [0, 1): snaps |steer| < deadzone to 0.0 (default: 0.0 = off).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.full_race_gif:
        record_full_race_attention_gif(
            checkpoint=Path(cli_args.checkpoint),
            out_gif=Path(cli_args.full_race_gif),
            seed=cli_args.seed,
            car_idx=cli_args.car_idx,
            track=cli_args.track,
            device_str=cli_args.device,
            deterministic=cli_args.deterministic or True,
            steer_deadzone=cli_args.steer_deadzone,
        )
    else:
        run_probes(cli_args)
