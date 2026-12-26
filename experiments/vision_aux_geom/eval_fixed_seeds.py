"""Pure-Vision Fixed-Seed Evaluator, Sobel-Aware Probes & Wall-Color OOD Test.

- Loads checkpoints via ``load_aux_geom_policy`` so ``use_sobel`` preprocessing
  matches training 100% (zero train/eval mismatch).
- Drops ``aux_geom_head`` and uses ``PureVisionEvalRaceEnv`` (ZERO ``mj_ray``
  calls) for pure-vision fixed-seed evaluation on ``grand_prix`` & ``split_circuit``.
- ``--run-probes`` runs Sobel-aware linear probes comparing:
    1) Direct trained ``aux_geom_head(z_t)`` R^2 on ``v``, ``w``, ``nearest_wall``,
       and individual rays (``ray_front``, ``ray_left``, ``ray_right``, ``side_±90°``)
    2) Refitted chronological 80/20 Ridge probes on ``e_t`` vs ``z_t``
    3) 3-row visual grid (Raw RGB | Sobel Input | ViT [CLS] Attention) + scatter plots
- ``--wall-color-test`` evaluates zero-shot robustness when outer walls are painted
  identical to inner red/white curbs (``both_red_white``) or stripped to monochrome grey.

Usage:
    source .venv/bin/activate
    python -m experiments.vision_aux_geom.eval_fixed_seeds \
        --checkpoint experiments/vision_aux_geom/checkpoints/best_race_model.pt \
        --tracks grand_prix split_circuit --num-seeds 20 --run-probes --wall-color-test
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pomdp_car_mujoco.buffer import ContextWindowBuffer  # noqa: E402
from pomdp_car_mujoco.eval_vision_probes import (  # noqa: E402
    _blend_attention_overlay,
    _ridge_probe_r2,
)
from pomdp_car_mujoco.race_env import MuJoCoRacePOMDP  # noqa: E402
from pomdp_car_mujoco.train_ppo import resolve_device  # noqa: E402

from experiments.vision_aux_geom.model_aux_geom import (  # noqa: E402
    AuxGeomGTrXLActorCritic,
    load_aux_geom_policy,
)


class PureVisionEvalRaceEnv(MuJoCoRacePOMDP):
    """Eval-only vision env guaranteeing ZERO MuJoCo raycast calls."""

    def _get_mode_obs(self) -> np.ndarray:
        return self._render_vision_all()


def _apply_wall_scheme(env: MuJoCoRacePOMDP, scheme: str) -> None:
    if scheme == "original":
        return
    if scheme == "monochrome":
        for gid in range(env.model.ngeom):
            gn = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gn.startswith("wall_"):
                env.model.geom_rgba[gid] = [0.30, 0.32, 0.35, 1.0]
        for sid in range(env.model.nsite):
            sn = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_SITE, sid) or ""
            if sn.startswith("dash_") or sn == "finish_line":
                env.model.site_rgba[sid] = [0.30, 0.32, 0.35, 0.0]
    elif scheme == "both_red_white":
        in_even = env.model.geom_rgba[
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "wall_inner_0")
        ].copy()
        in_odd = env.model.geom_rgba[
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "wall_inner_1")
        ].copy()
        for gid in range(env.model.ngeom):
            gn = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gn.startswith("wall_outer_"):
                idx = int(gn.split("_")[-1])
                env.model.geom_rgba[gid] = in_even if (idx % 2 == 0) else in_odd


def eval_track_fixed_seeds(
    model: AuxGeomGTrXLActorCritic,
    cfg: Dict[str, Any],
    track: str,
    num_cars: int,
    num_seeds: int,
    start_mode: str,
    device: torch.device,
    wall_scheme: str = "original",
) -> Dict[str, Any]:
    image_size = int(cfg.get("image_size", 64))
    action_repeat = int(cfg.get("action_repeat", 2))
    ctx_len = int(cfg["ctx_len"])
    reward_scale = float(cfg.get("reward_scale", 0.05))
    max_steps = 1200 // action_repeat if track == "split_circuit" else 800 // action_repeat

    env = PureVisionEvalRaceEnv(
        track=track,
        num_cars=num_cars,
        target_laps=1,
        max_steps=max_steps,
        start_mode=start_mode,
        torque_control=True,
        speed_mean=float(cfg.get("speed_mean", 5.5)),
        speed_std=float(cfg.get("speed_std", 0.75)),
        continue_on_crash=True,
        obs_mode="vision",
        image_size=image_size,
        vision_pano=False,
        action_repeat=action_repeat,
    )
    _apply_wall_scheme(env, wall_scheme)
    ctx_buf = ContextWindowBuffer(num_cars, ctx_len, model.obs_dim, model.act_dim)

    finishes = 0
    dnf_fracs: List[float] = []
    mean_progs: List[float] = []
    max_progs: List[float] = []
    lap_secs: List[float] = []
    ep_returns: List[float] = []

    try:
        for seed in range(num_seeds):
            obs, _ = env.reset(seed=seed)
            ctx_buf.reset_all()
            prev_act = np.zeros((num_cars, 2), dtype=np.float32)
            prev_rew = np.zeros((num_cars,), dtype=np.float32)
            car_ret = np.zeros((num_cars,), dtype=np.float64)

            for _step in range(max_steps):
                with torch.no_grad():
                    f_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                    e_t, _ = model.encode_vision(f_t, return_attn=False)
                    obs_feat = e_t.cpu().numpy().astype(np.float32)
                ctx_buf.push_token(obs_feat, prev_act, prev_rew)
                toks_t, dones_t = ctx_buf.get_tensors(device)
                with torch.no_grad():
                    act_t, _, _, _ = model.act(toks_t, dones_t, deterministic=True)
                acts = np.clip(act_t.cpu().numpy().astype(np.float32), -1.0, 1.0)

                obs, rews, term, trunc, info = env.step(acts)
                active_m = info.get("active_mask", np.ones(num_cars, dtype=np.float32))
                car_ret += rews * active_m
                done = term | trunc
                ctx_buf.mark_step_done((done | (~env.alive)).astype(np.float32))
                prev_act = np.where((done | (~env.alive))[:, None], 0.0, acts)
                prev_rew = np.where(done | (~env.alive), 0.0, rews * reward_scale)
                if info["race_over"]:
                    break

            won = info["winner"] is not None
            if won:
                finishes += 1
                lap_secs.append(float(info["step_count"]) * env.dt)
            dnf_fracs.append(1.0 - float(info["alive_count"]) / num_cars)
            progs = 100.0 * np.asarray(info["progress_m"], dtype=np.float64) / env.target_race_dist
            mean_progs.append(float(np.mean(progs)))
            max_progs.append(float(np.max(progs)))
            ep_returns.append(float(np.mean(car_ret)))
    finally:
        env.close()

    return {
        "track": track,
        "wall_scheme": wall_scheme,
        "num_cars": num_cars,
        "num_seeds": num_seeds,
        "finish_rate_pct": round(100.0 * finishes / max(1, num_seeds), 1),
        "crash_rate_pct": round(100.0 * float(np.mean(dnf_fracs)), 1),
        "mean_progress_pct": round(float(np.mean(mean_progs)), 1),
        "max_progress_pct": round(float(np.mean(max_progs)), 1),
        "mean_win_lap_sec": round(float(np.mean(lap_secs)), 2) if lap_secs else None,
        "mean_return": round(float(np.mean(ep_returns)), 2),
    }


def _direct_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-9))


def run_aux_geom_probes(
    ckpt_path: Path,
    track: str,
    probe_steps: int,
    device: torch.device,
    out_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Sobel-aware linear probe & direct ``aux_geom_head`` diagnostic."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model, cfg = load_aux_geom_policy(ckpt_path, device, include_aux_head=True)
    has_aux = model.aux_geom_head is not None
    aux_dim = model.aux_geom_dim

    num_cars = int(cfg.get("num_cars", 2))
    image_size = int(cfg.get("image_size", 64))
    action_repeat = int(cfg.get("action_repeat", 2))
    ctx_len = int(cfg["ctx_len"])
    reward_scale = float(cfg.get("reward_scale", 0.05))
    v_max = float(cfg.get("geom_v_max", 8.0))
    w_max = float(cfg.get("geom_w_max", 4.0))

    env = MuJoCoRacePOMDP(
        track=track,
        num_cars=num_cars,
        n_rays=int(cfg.get("n_rays", 15)),
        ray_cutoff=float(cfg.get("ray_cutoff", 8.0)),
        side_ray_cutoff=float(cfg.get("side_ray_cutoff", 4.0)),
        torque_control=True,
        speed_mean=float(cfg.get("speed_mean", 5.5)),
        speed_std=float(cfg.get("speed_std", 0.75)),
        obs_mode="vision",
        image_size=image_size,
        action_repeat=action_repeat,
        start_mode="rolling",
        sensor_noise=True,
        continue_on_crash=True,
        max_steps=800 // action_repeat,
    )
    ctx_buf = ContextWindowBuffer(num_cars, ctx_len, model.obs_dim, model.act_dim)
    obs, info = env.reset(seed=seed)
    prev_act = np.zeros((num_cars, 2), dtype=np.float32)
    prev_rew = np.zeros((num_cars,), dtype=np.float32)
    n_rays = env.n_rays
    ray_cut = float(env.ray_cutoff)

    E_list, Z_list, P_list, G_list, MINW_list = [], [], [], [], []
    clip_raw, clip_sobel, clip_attn, clip_meta = [], [], [], []
    grid_h, grid_w = model.vision_encoder.grid_h, model.vision_encoder.grid_w
    step_idx = 0

    try:
        while len(G_list) < probe_steps:
            step_idx += 1
            gt_geom = np.zeros((num_cars, n_rays + 3), dtype=np.float32)
            for i in range(num_cars):
                if not env.alive[i]:
                    continue
                gt_geom[i, :n_rays] = np.clip(env.last_raw_rays[i] / env.ray_cutoffs, 0.0, 1.0)
                _, _, yaw = env._get_car_pose_2d(i)
                vadr = env.free_qvel_adrs[i]
                vx, vy, wz = float(env.data.qvel[vadr]), float(env.data.qvel[vadr + 1]), float(env.data.qvel[vadr + 5])
                fwd_v = vx * math.cos(yaw) + vy * math.sin(yaw)
                gt_geom[i, n_rays] = np.clip(fwd_v / v_max, -1.5, 1.5)
                gt_geom[i, n_rays + 1] = np.clip(wz / w_max, -2.0, 2.0)
                gt_geom[i, n_rays + 2] = np.clip(env.last_min_wall_dist[i] / ray_cut, 0.0, 1.0)

            want_clip = len(clip_raw) < 48
            with torch.no_grad():
                f_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                proc_t = model.preprocess_frames(f_t)
                e_t, vit_attn = model.encode_vision(f_t, return_attn=want_clip)
                e_np = e_t.cpu().numpy().astype(np.float32)
                ctx_buf.push_token(e_np, prev_act, prev_rew)
                toks_t, dones_t = ctx_buf.get_tensors(device)
                z_seq, _ = model.encode(toks_t, dones=dones_t, return_attn=False)
                z_last = z_seq[:, -1, :]
                pred_geom = (
                    model.predict_aux_geom(z_last).cpu().numpy().astype(np.float32)
                    if has_aux
                    else None
                )
                dist, _ = model._dist_and_value_from_latent(z_last)
                acts = np.clip(dist.mean.cpu().numpy().astype(np.float32), -1.0, 1.0)
                z_np = z_last.cpu().numpy().astype(np.float32)

            if want_clip and env.alive[0] and vit_attn is not None:
                cls_p = vit_attn[0, :, 0, 1:].mean(dim=0).cpu().numpy().reshape(grid_h, grid_w)
                clip_raw.append(obs[0].copy())
                clip_sobel.append(proc_t[0].cpu().numpy().copy())
                clip_attn.append(cls_p)
                clip_meta.append((step_idx, float(gt_geom[0, n_rays] * v_max), float(env.last_min_wall_dist[0])))

            for i in range(num_cars):
                if env.alive[i]:
                    E_list.append(e_np[i])
                    Z_list.append(z_np[i])
                    G_list.append(gt_geom[i])
                    MINW_list.append(float(env.last_min_wall_dist[i]))
                    if pred_geom is not None:
                        P_list.append(pred_geom[i])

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

    E = np.asarray(E_list[:probe_steps], np.float32)
    Z = np.asarray(Z_list[:probe_steps], np.float32)
    G = np.asarray(G_list[:probe_steps], np.float32)
    MINW = np.asarray(MINW_list[:probe_steps], np.float32)
    P: Optional[np.ndarray] = np.asarray(P_list[:probe_steps], np.float32) if P_list else None

    # Save 3-row visual grid: Raw RGB | Sobel Input | ViT [CLS] Attention
    if clip_raw:
        n_show = min(8, len(clip_raw))
        pick_idx = np.linspace(0, len(clip_raw) - 1, n_show, dtype=int)
        fig, axes = plt.subplots(3, n_show, figsize=(2.2 * n_show, 6.8), dpi=140)
        if n_show == 1:
            axes = axes[:, None]
        for col, ci in enumerate(pick_idx):
            raw_u8, _ = _blend_attention_overlay(clip_raw[ci], clip_attn[ci], out_size=160)
            sobel_vis = (
                np.clip(0.5 + 0.25 * clip_sobel[ci], 0.0, 1.0)
                if model.use_sobel
                else clip_sobel[ci]
            )
            sob_u8, ov_u8 = _blend_attention_overlay(sobel_vis, clip_attn[ci], out_size=160)
            st_i, spd_i, w_i = clip_meta[ci]
            axes[0, col].imshow(raw_u8)
            axes[0, col].set_title(f"t={st_i}\nv={spd_i:.1f} w={w_i:.1f}m", fontsize=8)
            axes[0, col].axis("off")
            axes[1, col].imshow(sob_u8)
            axes[1, col].axis("off")
            axes[2, col].imshow(ov_u8)
            axes[2, col].axis("off")
        axes[0, 0].set_ylabel("Raw RGB", fontsize=9, fontweight="bold")
        axes[1, 0].set_ylabel("Sobel Input" if model.use_sobel else "RGB Input", fontsize=9, fontweight="bold")
        axes[2, 0].set_ylabel("ViT [CLS] Attn", fontsize=9, fontweight="bold")
        fig.suptitle(f"Sobel + ViT [CLS] Attention ({ckpt_path.name}, use_sobel={model.use_sobel})", fontsize=11, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(out_dir / "vit_attention_grid.png")
        plt.close(fig)

    # Fit chronological 80/20 Ridge probes + evaluate direct aux_geom_head predictions
    r2_spd_e, yt_s, yp_se = _ridge_probe_r2(E, G[:, n_rays] * v_max, alpha=10.0)
    r2_spd_z, _, yp_sz = _ridge_probe_r2(Z, G[:, n_rays] * v_max, alpha=10.0)
    r2_wall_e, yt_w, yp_we = _ridge_probe_r2(E, MINW, alpha=10.0)
    r2_wall_z, _, yp_wz = _ridge_probe_r2(Z, MINW, alpha=10.0)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2), dpi=140)
    for ax, yt, yp, ttl, unit, col in [
        (axes[0, 0], yt_s, yp_se, f"Speed from e_t (ViT) — R² = {r2_spd_e:.3f}", "Speed (m/s)", "#3B82F6"),
        (axes[0, 1], yt_s, yp_sz, f"Speed from z_t (GTrXL) — R² = {r2_spd_z:.3f}", "Speed (m/s)", "#10B981"),
        (axes[1, 0], yt_w, yp_we, f"Nearest Wall from e_t (ViT) — R² = {r2_wall_e:.3f}", "Wall Dist (m)", "#F59E0B"),
        (axes[1, 1], yt_w, yp_wz, f"Nearest Wall from z_t (GTrXL) — R² = {r2_wall_z:.3f}", "Wall Dist (m)", "#8B5CF6"),
    ]:
        ax.scatter(yt, yp, s=10, alpha=0.45, color=col)
        lo, hi = float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.1, alpha=0.7)
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        ax.set_xlabel(f"True {unit}")
        ax.set_ylabel(f"Predicted {unit}")
        ax.grid(True, ls=":", alpha=0.45)
    fig.suptitle(f"Sobel={model.use_sobel} Linear Probe R² ({len(G)} active steps, 80/20 chrono)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "linear_probes.png")
    plt.close(fig)

    probe_rows = [
        ("v (linear speed)",  G[:, n_rays],     P[:, n_rays] if P is not None else None),
        ("w (yaw rate)",      G[:, n_rays + 1], P[:, n_rays + 1] if P is not None else None),
        ("nearest_wall",      G[:, n_rays + 2], P[:, n_rays + 2] if (P is not None and aux_dim >= n_rays + 3) else None),
        ("ray_front (0d)",    G[:, 7],          P[:, 7] if P is not None else None),
        ("ray_right (-60d)",  G[:, 0],          P[:, 0] if P is not None else None),
        ("ray_left (+60d)",   G[:, 14],         P[:, 14] if P is not None else None),
        ("side_right (-90d)", G[:, 16],         P[:, 16] if P is not None else None),
        ("side_left (+90d)",  G[:, 19],         P[:, 19] if P is not None else None),
    ]

    print("\n" + "=" * 94)
    print(f" SOBEL-AWARE PROBE & DIRECT aux_geom_head REPORT (use_sobel={model.use_sobel}, N={len(G)})")
    print(f" true_v: mean={G[:,n_rays].mean()*v_max:.2f}m/s std={G[:,n_rays].std()*v_max:.2f} | e_t std={E.std(0).mean():.3f} z_t std={Z.std(0).mean():.3f}")
    if P is not None:
        m_dim = min(P.shape[1], G.shape[1])
        print(f" Direct aux_geom_head MSE = {float(np.mean((P[:, :m_dim] - G[:, :m_dim]) ** 2)):.5f}")
    print("-" * 94)
    print(f"{'Target':<20} | {'Direct aux_geom R²':>18} | {'Refit z_t Probe R²':>18} | {'Refit e_t Probe R²':>18}")
    print("-" * 94)
    summary_targets: Dict[str, Dict[str, Optional[float]]] = {}
    for name, yt, yp in probe_rows:
        d_r2 = _direct_r2(yt, yp) if yp is not None else None
        z_r2 = _ridge_probe_r2(Z, yt, alpha=10.0)[0]
        e_r2 = _ridge_probe_r2(E, yt, alpha=10.0)[0]
        summary_targets[name] = {
            "direct_r2": round(d_r2, 4) if d_r2 is not None else None,
            "z_t_r2": round(z_r2, 4),
            "e_t_r2": round(e_r2, 4),
        }
        d_s = f"{d_r2:+18.4f}" if d_r2 is not None else f"{'n/a':>18}"
        print(f"{name:<20} | {d_s} | {z_r2:+18.4f} | {e_r2:+18.4f}")
    print("=" * 94)

    metrics = {
        "use_sobel": model.use_sobel,
        "n_samples": int(len(G)),
        "r2_speed_vit_e": round(r2_spd_e, 4),
        "r2_speed_gtrxl_z": round(r2_spd_z, 4),
        "r2_wall_vit_e": round(r2_wall_e, 4),
        "r2_wall_gtrxl_z": round(r2_wall_z, 4),
        "direct_mean_21_ray_r2": (
            round(float(np.mean([_direct_r2(G[:, k], P[:, k]) for k in range(n_rays)])), 4)
            if P is not None
            else None
        ),
        "targets": summary_targets,
    }
    (out_dir / "probe_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description="Pure-vision fixed-seed eval (zero raycasts) + Sobel-aware probes.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--tracks", nargs="+", default=["grand_prix", "split_circuit"])
    p.add_argument("--num-cars", type=int, default=2)
    p.add_argument("--num-seeds", type=int, default=20, help="Evaluates fixed seeds 0..N-1 (default 20).")
    p.add_argument("--start-mode", type=str, default="demo", choices=["demo", "grid", "rolling"])
    p.add_argument("--device", type=str, default="auto", choices=["cpu", "auto", "mps", "cuda"])
    p.add_argument("--run-probes", action="store_true", help="Run Sobel-aware linear probes + direct aux_geom_head check.")
    p.add_argument("--wall-color-test", action="store_true", help="Also test both_red_white & monochrome walls on grand_prix.")
    p.add_argument("--probe-steps", type=int, default=2000)
    p.add_argument("--out-dir", type=str, default=None)
    args = p.parse_args()

    device = resolve_device(args.device)
    ckpt_path = Path(args.checkpoint)
    model, cfg = load_aux_geom_policy(ckpt_path, device, include_aux_head=False)
    assert model.aux_geom_head is None

    out_dir = Path(args.out_dir) if args.out_dir else (ckpt_path.parent / "pure_vision_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 104)
    print(
        f" PURE-VISION FIXED-SEED EVAL (ZERO RAYCASTS) | Policy={ckpt_path.name} | "
        f"use_sobel={model.use_sobel} | Seeds=0..{args.num_seeds - 1}"
    )
    print("=" * 104)
    results: Dict[str, Any] = {"checkpoint": str(ckpt_path), "use_sobel": model.use_sobel, "tracks": {}}
    for trk in args.tracks:
        res = eval_track_fixed_seeds(
            model=model, cfg=cfg, track=trk, num_cars=args.num_cars,
            num_seeds=args.num_seeds, start_mode=args.start_mode, device=device,
        )
        results["tracks"][trk] = res
        lap_s = f"{res['mean_win_lap_sec']:.2f}s" if res["mean_win_lap_sec"] is not None else "n/a"
        print(
            f"  {trk:14s} [original      ] ({args.num_cars}c, {args.num_seeds} seeds) | "
            f"Fin={res['finish_rate_pct']:5.1f}% | Crash={res['crash_rate_pct']:5.1f}% | "
            f"MeanProg={res['mean_progress_pct']:5.1f}% | WinLap={lap_s:>6s} | Ret={res['mean_return']:+7.2f}"
        )

    if args.wall_color_test:
        results["wall_color_ood"] = {}
        for scheme in ("both_red_white", "monochrome"):
            res = eval_track_fixed_seeds(
                model=model, cfg=cfg, track="grand_prix", num_cars=args.num_cars,
                num_seeds=args.num_seeds, start_mode=args.start_mode, device=device,
                wall_scheme=scheme,
            )
            results["wall_color_ood"][scheme] = res
            lap_s = f"{res['mean_win_lap_sec']:.2f}s" if res["mean_win_lap_sec"] is not None else "n/a"
            print(
                f"  {'grand_prix':14s} [{scheme:14s}] ({args.num_cars}c, {args.num_seeds} seeds) | "
                f"Fin={res['finish_rate_pct']:5.1f}% | Crash={res['crash_rate_pct']:5.1f}% | "
                f"MeanProg={res['mean_progress_pct']:5.1f}% | WinLap={lap_s:>6s} | Ret={res['mean_return']:+7.2f}"
            )

    if args.run_probes:
        probe_metrics = run_aux_geom_probes(
            ckpt_path=ckpt_path,
            track=str(cfg.get("track", "grand_prix")),
            probe_steps=args.probe_steps,
            device=device,
            out_dir=out_dir / "vision_probes",
        )
        results["probes"] = probe_metrics
        print(
            f"  Baseline Comparison (z_t wall R²~0.547, speed R²~0.730):\n"
            f"    z_t wall-dist R² = {probe_metrics['r2_wall_gtrxl_z']:+.4f} (e_t={probe_metrics['r2_wall_vit_e']:+.4f})\n"
            f"    z_t speed     R² = {probe_metrics['r2_speed_gtrxl_z']:+.4f} (e_t={probe_metrics['r2_speed_vit_e']:+.4f})\n"
            f"    direct 21-ray R² = {probe_metrics['direct_mean_21_ray_r2']}"
        )

    (out_dir / "fixed_seed_eval.json").write_text(json.dumps(results, indent=2))
    print(f" Saved results -> {(out_dir / 'fixed_seed_eval.json').resolve()}")
    print("=" * 104)


if __name__ == "__main__":
    main()
