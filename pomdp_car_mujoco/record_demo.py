"""Offscreen MuJoCo HD Video & GIF Demo Recorder (Phase 1 + Phase 2 Racing).

Renders 3D MuJoCo frames headlessly via ``mujoco.Renderer``, injects live
rangefinder laser beams (magenta = rival car hit, red/yellow/green = wall
distance) directly into the 3D scene, overlays a clean broadcast HUD (live
leaderboard, speeds, overtake banners, lap progress), and writes an H.264 MP4
plus an optional lightweight GIF preview for ``README.md``.

Usage:
    source .venv/bin/activate

    # Record the full multi-clip showcase reel (Phase 1 + mega_circuit + split_circuit)
    python -m pomdp_car_mujoco.record_demo --showcase

    # Record a single custom multi-car race clip
    python -m pomdp_car_mujoco.record_demo \
        --checkpoint checkpoints_race_mega_v2_4cars/best_race_model.pt \
        --track mega_circuit --num-cars 4 --seed 105 \
        --out assets/custom_race.mp4
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .buffer import ContextWindowBuffer
from .env import MuJoCoCarPOMDP
from .eval_view import _load_policy
from .race_assets import RACE_TRACK_PRESETS
from .race_env import MuJoCoRacePOMDP


# RGB badge colors matching CAR_LIVERIES in race_assets.py
CAR_BADGE_RGB: Dict[str, Tuple[int, int, int]] = {
    "RED": (230, 50, 45),
    "BLUE": (40, 120, 240),
    "GREEN": (35, 195, 75),
    "YELLOW": (240, 195, 30),
    "PURPLE": (175, 65, 225),
    "ORANGE": (245, 125, 30),
    "CYAN": (30, 205, 220),
    "PINK": (240, 75, 160),
}


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load a crisp macOS/system TrueType font with safe fallback."""
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _make_title_card(
    width: int,
    height: int,
    heading: str,
    subtitle: str,
    bullets: List[str],
    accent_rgb: Tuple[int, int, int] = (59, 130, 246),
) -> np.ndarray:
    """Render a clean broadcast section title card as an RGB uint8 array."""
    img = Image.new("RGB", (width, height), (15, 20, 30))
    draw = ImageDraw.Draw(img)

    # Subtle top & left accent bars
    draw.rectangle([(0, 0), (width, 8)], fill=accent_rgb)
    draw.rectangle([(64, 150), (74, 480)], fill=accent_rgb)

    f_title = _load_font(44, bold=True)
    f_sub = _load_font(24, bold=False)
    f_bul = _load_font(22, bold=False)

    draw.text((100, 155), heading, fill=(248, 250, 252), font=f_title)
    draw.text((100, 220), subtitle, fill=(148, 163, 184), font=f_sub)

    y = 290
    for line in bullets:
        draw.text((112, y), f"•  {line}", fill=(226, 232, 240), font=f_bul)
        y += 42

    return np.asarray(img, dtype=np.uint8)


def _inject_phase1_rays(
    scene: mujoco.MjvScene, env: MuJoCoCarPOMDP, obs: np.ndarray, ray_site_ids: List[int]
) -> None:
    """Inject Phase 1 ±60° rangefinder beams directly into ``renderer.scene``."""
    rays_m = obs[: env.n_rays] * env.ray_cutoff
    eye3 = np.eye(3, dtype=np.float64).flatten()
    for idx, sid in enumerate(ray_site_ids):
        if scene.ngeom + 2 > scene.maxgeom:
            break
        origin = env.data.site_xpos[sid].astype(np.float64)
        direction = env.data.site_xmat[sid].reshape(3, 3)[:, 2].astype(np.float64)
        dist = float(rays_m[idx])
        endpoint = origin + direction * dist

        if dist < 2.0:
            rgba = np.array([1.0, 0.15, 0.15, 0.90], dtype=np.float32)
        elif dist < 5.0:
            rgba = np.array([1.0, 0.85, 0.10, 0.80], dtype=np.float32)
        elif dist < env.ray_cutoff - 0.1:
            rgba = np.array([0.15, 0.95, 0.35, 0.65], dtype=np.float32)
        else:
            rgba = np.array([0.65, 0.72, 0.82, 0.28], dtype=np.float32)

        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), eye3, rgba
        )
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.016, origin, endpoint)
        scene.ngeom += 1

        if dist < env.ray_cutoff - 0.1:
            dot = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                dot, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.055, 0, 0]), endpoint, eye3, rgba
            )
            scene.ngeom += 1


def _inject_race_rays(scene: mujoco.MjvScene, env: MuJoCoRacePOMDP) -> None:
    """Inject front + side laser rays for all alive cars into ``renderer.scene``."""
    eye3 = np.eye(3, dtype=np.float64).flatten()
    for car_idx in range(env.num_cars):
        if not env.alive[car_idx]:
            continue
        rays_m = env.last_raw_rays[car_idx]
        is_car = env.last_hit_is_car[car_idx]
        for k, sid in enumerate(env.ray_site_ids[car_idx]):
            if scene.ngeom + 2 > scene.maxgeom:
                break
            origin = env.data.site_xpos[sid].astype(np.float64)
            direction = env.data.site_xmat[sid].reshape(3, 3)[:, 2].astype(np.float64)
            dist = float(rays_m[k])
            cutoff_k = float(env.ray_cutoffs[k])
            endpoint = origin + direction * dist

            if is_car[k] > 0.5:
                rgba = np.array([1.0, 0.10, 0.92, 0.95], dtype=np.float32)
                width = 0.024
            elif dist < 1.5:
                rgba = np.array([1.0, 0.18, 0.15, 0.82], dtype=np.float32)
                width = 0.014
            elif dist < 3.5:
                rgba = np.array([1.0, 0.85, 0.12, 0.62], dtype=np.float32)
                width = 0.012
            elif dist < cutoff_k - 0.1:
                rgba = np.array([0.15, 0.95, 0.40, 0.42], dtype=np.float32)
                width = 0.010
            else:
                continue  # keep open-air beams clean in multi-car broadcast view

            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), eye3, rgba
            )
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width, origin, endpoint)
            scene.ngeom += 1

            if dist < cutoff_k - 0.1:
                dot = scene.geoms[scene.ngeom]
                rad = 0.085 if is_car[k] > 0.5 else 0.045
                mujoco.mjv_initGeom(
                    dot, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([rad, 0, 0]), endpoint, eye3, rgba
                )
                scene.ngeom += 1


def _overlay_phase1_hud(
    frame: np.ndarray,
    step: int,
    dt: float,
    true_state: Dict[str, Any],
    dist_to_goal: float,
    ep_return: float,
    banner: str = "",
) -> np.ndarray:
    """Draw a clean Phase 1 POMDP HUD overlay on top of an RGB frame."""
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    f_hdr = _load_font(20, bold=True)
    f_txt = _load_font(17, bold=False)
    f_big = _load_font(28, bold=True)

    # Top bar
    draw.rectangle([(0, 0), (w, 52)], fill=(15, 23, 42, 205))
    draw.text(
        (20, 14),
        "PHASE 1: Single-Car POMDP Obstacle Navigation (GTrXL Transformer-PPO)",
        fill=(248, 250, 252, 255),
        font=f_hdr,
    )
    draw.text(
        (w - 310, 15),
        f"t = {step * dt:4.1f}s  |  Return: {ep_return:+6.1f}",
        fill=(147, 197, 253, 255),
        font=f_txt,
    )

    # Bottom-left state card (showing hidden true speed vs partial rays)
    draw.rectangle([(18, h - 68), (560, h - 16)], fill=(15, 23, 42, 195))
    draw.text(
        (30, h - 56),
        f"Hidden Speed: {true_state['forward_speed']:+.2f} m/s  |  Goal Dist: {dist_to_goal:.2f} m  |  Obs: 15 noisy rays only",
        fill=(226, 232, 240, 255),
        font=f_txt,
    )

    if banner:
        draw.rectangle([(w // 2 - 260, h // 2 - 36), (w // 2 + 260, h // 2 + 36)], fill=(16, 185, 129, 225))
        draw.text((w // 2 - 210, h // 2 - 18), banner, fill=(255, 255, 255, 255), font=f_big)

    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


def _overlay_race_hud(
    frame: np.ndarray,
    title: str,
    step: int,
    dt: float,
    env: MuJoCoRacePOMDP,
    true_state: Dict[str, Any],
    clean_overtakes: int,
    event_banner: str = "",
    finish_banner: str = "",
) -> np.ndarray:
    """Draw a broadcast F1-style telemetry HUD overlay on top of a race frame."""
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    f_hdr = _load_font(20, bold=True)
    f_sub = _load_font(16, bold=False)
    f_row = _load_font(16, bold=True)
    f_evt = _load_font(22, bold=True)
    f_fin = _load_font(30, bold=True)

    # Top bar
    draw.rectangle([(0, 0), (w, 50)], fill=(15, 23, 42, 210))
    draw.text((20, 13), title, fill=(248, 250, 252, 255), font=f_hdr)
    right_info = f"t = {step * dt:4.1f}s   |   Clean Overtakes: {clean_overtakes}   |   Alive: {true_state['alive_count']}/{env.num_cars}"
    draw.text((w - 430, 15), right_info, fill=(186, 230, 253, 255), font=f_sub)

    # Top-left Leaderboard card
    cars_sorted = sorted(
        true_state["cars"],
        key=lambda c: (0 if c["alive"] else 1, -c["progress_m"]),
    )
    box_h = 34 + 28 * len(cars_sorted)
    draw.rectangle([(18, 64), (345, 64 + box_h)], fill=(15, 23, 42, 200))
    draw.text((30, 72), "POS  CAR        LAP%    SPEED  (MAX)", fill=(148, 163, 184, 255), font=f_sub)

    y = 98
    for pos, c in enumerate(cars_sorted, start=1):
        rgb = CAR_BADGE_RGB.get(c["name"], (200, 200, 200))
        draw.rectangle([(30, y + 3), (42, y + 17)], fill=(*rgb, 255))
        pct = min(100.0, 100.0 * c["progress_m"] / env.target_race_dist)
        if c["alive"]:
            line = f"P{pos}   {c['name']:<7s}  {pct:5.1f}%  {c['forward_speed']:4.1f}  ({c['max_speed']:.1f})"
            color = (248, 250, 252, 255)
        else:
            line = f"--   {c['name']:<7s}  {pct:5.1f}%   DNF  ({c['max_speed']:.1f})"
            color = (248, 113, 113, 230)
        draw.text((50, y), line, fill=color, font=f_row)
        y += 28

    # Bottom-left sensor legend
    draw.rectangle([(18, h - 44), (565, h - 14)], fill=(15, 23, 42, 190))
    draw.text(
        (28, h - 38),
        "Rays:  Magenta = Rival Spotted  |  Red/Yellow/Green = Wall Distance  (Shared GTrXL Policy)",
        fill=(226, 232, 240, 255),
        font=f_sub,
    )

    # Live overtake banner
    if event_banner and not finish_banner:
        bw = 460
        draw.rectangle([(w // 2 - bw // 2, 64), (w // 2 + bw // 2, 106)], fill=(217, 119, 6, 225))
        draw.text((w // 2 - bw // 2 + 22, 72), event_banner, fill=(255, 255, 255, 255), font=f_evt)

    # Checkered flag banner
    if finish_banner:
        bw = 620
        draw.rectangle([(w // 2 - bw // 2, h // 2 - 42), (w // 2 + bw // 2, h // 2 + 42)], fill=(16, 185, 129, 235))
        draw.text((w // 2 - bw // 2 + 34, h // 2 - 18), finish_banner, fill=(255, 255, 255, 255), font=f_fin)

    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


def record_phase1_clip(
    checkpoint: Path,
    width: int,
    height: int,
    seed: int = 7,
    stride: int = 1,
) -> List[np.ndarray]:
    """Record a clean Phase 1 single-car POMDP obstacle-navigation run."""
    device = torch.device("cpu")
    model, cfg = _load_policy(checkpoint, device)
    env = MuJoCoCarPOMDP(
        arena=str(cfg.get("arena", "default")),
        n_rays=int(cfg.get("n_rays", 15)),
        max_steps=400,
        start_mode="demo",
        sensor_noise=bool(cfg.get("sensor_noise", False)),
    )
    ctx_buf = ContextWindowBuffer(1, int(cfg["ctx_len"]), env.obs_dim, env.act_dim)
    obs, info = env.reset(seed=seed)
    prev_act = np.zeros((1, 2), dtype=np.float32)
    prev_rew = np.zeros((1,), dtype=np.float32)
    ep_ret = 0.0

    ray_site_ids = [
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, f"ray_site_{k}")
        for k in range(env.n_rays)
    ]
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.3]
    cam.distance = 27.0
    cam.elevation = -62.0
    cam.azimuth = 90.0

    frames: List[np.ndarray] = []
    for step in range(1, 350):
        ctx_buf.push_token(obs[None, :], prev_act, prev_rew)
        toks, dones = ctx_buf.get_tensors(device)
        act_t, _, _, _ = model.act(toks, dones, deterministic=True)
        act = np.clip(act_t.cpu().numpy()[0].astype(np.float32), -1.0, 1.0)
        obs, rew, term, trunc, info = env.step(act)
        ep_ret += float(rew)
        prev_act[0] = act
        prev_rew[0] = float(rew)

        done = bool(term or trunc)
        if step % stride == 0 or done:
            renderer.update_scene(env.data, camera=cam)
            _inject_phase1_rays(renderer.scene, env, obs, ray_site_ids)
            raw = renderer.render()
            banner = "GOAL REACHED! (100% POMDP)" if info.get("reached_goal") else ""
            dist_g = float(info.get("dist_to_goal", obs[env.n_rays] * 30.0))
            frame = _overlay_phase1_hud(raw, step, env.dt, info["true_state"], dist_g, ep_ret, banner=banner)
            frames.append(frame)
            if done:
                for _ in range(18):
                    frames.append(frame)
                break
    renderer.close()
    return frames


def record_race_clip(
    checkpoint: Path,
    track: str,
    num_cars: int,
    seed: int,
    width: int,
    height: int,
    title: str,
    max_steps: int = 1600,
    stride: int = 2,
    camera_mode: str = "follow_pack",
) -> List[np.ndarray]:
    """Record a multi-car race clip with live 3D rays, smooth camera, and broadcast HUD."""
    device = torch.device("cpu")
    model, cfg = _load_policy(checkpoint, device)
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
        max_steps=max_steps,
        start_mode="demo",
        sensor_noise=True,
        continue_on_crash=True,
    )
    ctx_buf = ContextWindowBuffer(num_cars, int(cfg["ctx_len"]), env.obs_dim, env.act_dim)
    obs, info = env.reset(seed=seed)
    prev_act = np.zeros((num_cars, 2), dtype=np.float32)
    prev_rew = np.zeros((num_cars,), dtype=np.float32)

    all_pts = np.vstack([env.track_geom.left_loop, env.track_geom.right_loop])
    span = float(max(np.ptp(all_pts[:, 0]), np.ptp(all_pts[:, 1])))

    ray_site_ids = [
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, f"ray_site_{k}")
        for k in range(env.n_rays)
    ]
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    # Initialize camera smoothly on the starting pack
    init_cars = info["true_state"]["cars"]
    cam_xy = np.array(
        [np.mean([c["x"] for c in init_cars]), np.mean([c["y"] for c in init_cars])],
        dtype=np.float64,
    )
    cam.azimuth = 90.0

    frames: List[np.ndarray] = []
    event_banner = ""
    event_ttl = 0

    for step in range(1, max_steps + 1):
        ctx_buf.push_token(obs, prev_act, prev_rew)
        toks, dones = ctx_buf.get_tensors(device)
        act_t, _, _, _ = model.act(toks, dones, deterministic=True)
        acts = np.clip(act_t.cpu().numpy().astype(np.float32), -1.0, 1.0)

        obs, rews, term, trunc, info = env.step(acts)
        done = term | trunc
        ctx_buf.mark_step_done((done | (~env.alive)).astype(np.float32))
        prev_act = np.where((done | (~env.alive))[:, None], 0.0, acts)
        prev_rew = np.where(done | (~env.alive), 0.0, rews * reward_scale)

        if info.get("overtakes"):
            p_i, p_j = info["overtakes"][-1]
            event_banner = f"OVERTAKE!  {env.car_names[p_i]} passed {env.car_names[p_j]}"
            event_ttl = 26
        elif event_ttl > 0:
            event_ttl -= 1
            if event_ttl == 0:
                event_banner = ""

        race_over = bool(info.get("race_over", False))
        if step % stride == 0 or race_over:
            alive_cars = [c for c in info["true_state"]["cars"] if c["alive"]]
            if camera_mode == "overview" or not alive_cars:
                cam.lookat[:] = [0.0, 0.0, 0.2]
                cam.distance = max(46.0, span * 1.12)
                cam.elevation = -64.0
            else:
                # Smooth broadcast camera tracking the lead pack (70% leader + 30% pack mean)
                alive_sorted = sorted(alive_cars, key=lambda c: -c["progress_m"])
                lead = alive_sorted[0]
                mean_xy = np.array(
                    [np.mean([c["x"] for c in alive_cars]), np.mean([c["y"] for c in alive_cars])],
                    dtype=np.float64,
                )
                target_xy = 0.65 * np.array([lead["x"], lead["y"]]) + 0.35 * mean_xy
                cam_xy = 0.84 * cam_xy + 0.16 * target_xy
                spread = max(
                    math.hypot(c["x"] - lead["x"], c["y"] - lead["y"]) for c in alive_cars
                )
                cam.lookat[:] = [cam_xy[0], cam_xy[1], 0.2]
                cam.distance = float(np.clip(22.0 + 0.75 * spread, 24.0, max(54.0, span * 0.75)))
                cam.elevation = -54.0

            renderer.update_scene(env.data, camera=cam)
            _inject_race_rays(renderer.scene, env)
            raw = renderer.render()

            finish_banner = ""
            if race_over:
                if info["winner"] is not None:
                    finish_banner = f"1ST PLACE: {info['winner']}!  ({info['alive_count']}/{num_cars} ALIVE)"
                else:
                    finish_banner = f"RACE OVER (LEADER: {info['true_state']['leader']})"

            frame = _overlay_race_hud(
                raw,
                title=title,
                step=step,
                dt=env.dt,
                env=env,
                true_state=info["true_state"],
                clean_overtakes=int(info.get("clean_overtakes", 0)),
                event_banner=event_banner,
                finish_banner=finish_banner,
            )
            frames.append(frame)
            if race_over:
                for _ in range(28):
                    frames.append(frame)
                break

    renderer.close()
    return frames


def _write_mp4_and_gif(
    frames: List[np.ndarray],
    out_mp4: Path,
    fps: int = 20,
    out_gif: Optional[Path] = None,
    gif_frames: Optional[List[np.ndarray]] = None,
) -> None:
    """Encode RGB frames to H.264 MP4 (and optional compact README preview GIF)."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(out_mp4),
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=16,
    ) as writer:
        for fr in frames:
            writer.append_data(fr)
    print(f"Saved HD MP4 video ({len(frames)} frames, {len(frames)/fps:.1f}s) -> {out_mp4.resolve()}")

    if out_gif is not None:
        src = gif_frames if gif_frames is not None else frames
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        # Compact 640x360 @ 10 fps preview GIF for crisp GitHub/Markdown auto-playback
        pil_frames = [
            Image.fromarray(fr).resize((640, 360), Image.Resampling.BILINEAR).quantize(colors=128)
            for fr in src[::2]
        ]
        pil_frames[0].save(
            str(out_gif),
            save_all=True,
            append_images=pil_frames[1:],
            duration=100,
            loop=0,
            optimize=True,
        )
        size_mb = out_gif.stat().st_size / (1024 * 1024)
        print(f"Saved preview GIF ({len(pil_frames)} frames, {size_mb:.2f} MB) -> {out_gif.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render HD MuJoCo MP4 & GIF demos.")
    parser.add_argument("--showcase", action="store_true", help="Record full multi-clip showcase reel.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint for single-race clip.")
    parser.add_argument("--track", type=str, default="mega_circuit", choices=list(RACE_TRACK_PRESETS.keys()))
    parser.add_argument("--num-cars", type=int, default=4)
    parser.add_argument("--seed", type=int, default=105)
    parser.add_argument("--split-seed", type=int, default=10, help="Seed for split_circuit clip in --showcase.")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--stride", type=int, default=2, help="Render every Nth env step (2 = crisp 2x broadcast speed at 20 fps).")
    parser.add_argument("--camera", type=str, default="follow_pack", choices=["follow_pack", "overview"])
    parser.add_argument("--out", type=str, default="assets/demo_race.mp4")
    parser.add_argument("--gif", type=str, default="assets/demo_preview.gif")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_frames: List[np.ndarray] = []
    gif_source: Optional[List[np.ndarray]] = None

    if args.showcase:
        # Clip 1: Phase 2 — 4-Car Competitive Race on mega_circuit (lead clip!)
        mega_ckpt = Path("checkpoints_race_mega_v2_4cars/best_race_model.pt")
        if mega_ckpt.exists():
            card = _make_title_card(
                args.width,
                args.height,
                heading="POMDP Autonomous Racing — GTrXL Transformer-PPO",
                subtitle="4-Car Shared-Policy Self-Play  |  Mega Circuit (200 m, 7.6 m wide)",
                bullets=[
                    "True POMDP: 15 front + 6 side noisy rays, NO velocity / yaw / global pose",
                    "Torque-based rear-wheel drive + randomized speeds ~ N(5.5, 0.75) m/s",
                    "All 4 cars share 1 GTrXL Causal Transformer (170k params, K=16 memory)",
                    "Magenta laser rays = rival car spotted  |  4/4 finish with 7 clean overtakes",
                ],
                accent_rgb=(59, 130, 246),
            )
            all_frames.extend([card] * (args.fps * 2))
            mega_frames = record_race_clip(
                checkpoint=mega_ckpt,
                track="mega_circuit",
                num_cars=4,
                seed=args.seed,
                width=args.width,
                height=args.height,
                title="PHASE 2: 4-Car Self-Play Racing — Mega Circuit (199.8 m, Torque Drive)",
                max_steps=1200,
                stride=args.stride,
                camera_mode=args.camera,
            )
            all_frames.extend(mega_frames)
            gif_source = mega_frames[:220]  # Crisp ~11s action highlight GIF of the 4-car race

        # Clip 2: Phase 2 — Multi-Branch Variable-Width split_circuit
        split_ckpt = Path("checkpoints_race_split_circuit_4cars/best_race_model.pt")
        if split_ckpt.exists():
            card2 = _make_title_card(
                args.width,
                args.height,
                heading="Multi-Branch Variable-Width Circuit (split_circuit)",
                subtitle="280.4 m Complex  |  Twin Equal-Difficulty Forks + 4.0 m Narrow Chicanes",
                bullets=[
                    "Roads vary smoothly from 8.8 m overtaking straights to 4.0 m braking chicanes",
                    "Two symmetric amber divider islands create equal-length branching forks",
                    "Branch-aware lookahead lets cars freely pick Left or Right lane to pass",
                ],
                accent_rgb=(245, 158, 11),
            )
            all_frames.extend([card2] * (args.fps * 2))
            split_frames = record_race_clip(
                checkpoint=split_ckpt,
                track="split_circuit",
                num_cars=4,
                seed=args.split_seed,
                width=args.width,
                height=args.height,
                title="PHASE 2: Multi-Branch Variable-Width — Split Circuit (280.4 m, 2 Twin Forks)",
                max_steps=1600,
                stride=max(2, args.stride),
                camera_mode=args.camera,
            )
            all_frames.extend(split_frames)

        # Clip 3: Phase 1 — Original Single-Car POMDP Obstacle Arena
        p1_ckpt = Path("checkpoints/best_model.pt")
        if p1_ckpt.exists():
            card3 = _make_title_card(
                args.width,
                args.height,
                heading="Phase 1 Foundation: Single-Car POMDP Obstacle Arena",
                subtitle="100% Goal Success  |  Pure PyTorch Pre-LN GTrXL Causal Transformer",
                bullets=[
                    "15 front rangefinders (+/-60 deg, 15 m range) + egocentric goal bearing",
                    "Learns obstacle avoidance, hidden speed inference, and smooth turning",
                ],
                accent_rgb=(16, 185, 129),
            )
            all_frames.extend([card3] * (args.fps * 2))
            p1_frames = record_phase1_clip(
                checkpoint=p1_ckpt,
                width=args.width,
                height=args.height,
                seed=7,
                stride=1,
            )
            all_frames.extend(p1_frames)
    else:
        if not args.checkpoint:
            raise ValueError("Pass --showcase or --checkpoint <path.pt>")
        race_frames = record_race_clip(
            checkpoint=Path(args.checkpoint),
            track=args.track,
            num_cars=args.num_cars,
            seed=args.seed,
            width=args.width,
            height=args.height,
            title=f"PHASE 2: {args.num_cars}-Car Racing — {args.track}",
            max_steps=2400 if args.track == "split_circuit" else 1600,
            stride=args.stride,
            camera_mode=args.camera,
        )
        all_frames.extend(race_frames)
        gif_source = race_frames[:220]

    out_gif = Path(args.gif) if args.gif else None
    _write_mp4_and_gif(
        all_frames,
        out_mp4=Path(args.out),
        fps=args.fps,
        out_gif=out_gif,
        gif_frames=gif_source,
    )


if __name__ == "__main__":
    main()
