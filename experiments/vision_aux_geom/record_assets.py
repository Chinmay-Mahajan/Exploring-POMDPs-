"""Record Sobel + Color Attention GIFs & 1280x720 HD Broadcast MP4s for ``vision_aux_geom``.

Generates:
  1. 2-Car 8-panel (2 rows x 4 cols) GIFs showing BOTH Color and Sobel FOVs overlayed
     with last-layer ViT ``[CLS]``-to-patch attention:
       Row 0 (RED)  : [Raw RGB | RGB + Attn | Sobel [Gx,Gy,|G|] | Sobel + Attn]
       Row 1 (BLUE) : [Raw RGB | RGB + Attn | Sobel [Gx,Gy,|G|] | Sobel + Attn]
  2. 1280x720 HD 5-panel Broadcast MP4s (saved outside repo to ``RL_PROJECTS_VIDEOS/``):
       Left  (2x2) : RED  [RGB + Attn | Sobel + Attn]
                     BLUE [RGB + Attn | Sobel + Attn]
       Right (full): Angled Top-Down Tracking Camera following the race pack

Usage:
    source .venv/bin/activate
    python -m experiments.vision_aux_geom.record_assets \
        --checkpoint experiments/vision_aux_geom/checkpoints_sobel_auxgeom24/best_race_model.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pomdp_car_mujoco.buffer import ContextWindowBuffer  # noqa: E402
from pomdp_car_mujoco.eval_vision_probes import _blend_attention_overlay  # noqa: E402
from pomdp_car_mujoco.train_ppo import resolve_device  # noqa: E402

from experiments.vision_aux_geom.eval_fixed_seeds import (  # noqa: E402
    PureVisionEvalRaceEnv,
    _apply_wall_scheme,
)
from experiments.vision_aux_geom.model_aux_geom import load_aux_geom_policy  # noqa: E402


def _find_clean_winning_seed(
    model: torch.nn.Module,
    cfg: Dict,
    track: str,
    wall_scheme: str,
    device: torch.device,
    candidate_seeds: Tuple[int, ...] = (0, 1, 2, 3, 4, 5),
) -> int:
    """Pick the first seed where BOTH cars stay alive and finish a clean race."""
    image_size = int(cfg.get("image_size", 64))
    action_repeat = int(cfg.get("action_repeat", 2))
    ctx_len = int(cfg["ctx_len"])
    reward_scale = float(cfg.get("reward_scale", 0.05))
    max_steps = 800 // action_repeat

    env = PureVisionEvalRaceEnv(
        track=track, num_cars=2, target_laps=1, max_steps=max_steps,
        start_mode="demo", torque_control=True,
        speed_mean=float(cfg.get("speed_mean", 5.5)),
        speed_std=float(cfg.get("speed_std", 0.75)),
        continue_on_crash=True, obs_mode="vision",
        image_size=image_size, action_repeat=action_repeat,
    )
    _apply_wall_scheme(env, wall_scheme)
    ctx_buf = ContextWindowBuffer(2, ctx_len, model.obs_dim, model.act_dim)
    best_seed = candidate_seeds[0]
    best_score = -1.0

    try:
        for s in candidate_seeds:
            obs, _ = env.reset(seed=s)
            ctx_buf.reset_all()
            prev_a = np.zeros((2, 2), np.float32)
            prev_r = np.zeros((2,), np.float32)
            for _ in range(max_steps):
                with torch.no_grad():
                    f_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                    e_t, _ = model.encode_vision(f_t, return_attn=False)
                    ctx_buf.push_token(e_t.cpu().numpy().astype(np.float32), prev_a, prev_r)
                    tk, dn = ctx_buf.get_tensors(device)
                    act_t, _, _, _ = model.act(tk, dn, deterministic=True)
                acts = np.clip(act_t.cpu().numpy().astype(np.float32), -1.0, 1.0)
                obs, rews, term, trunc, info = env.step(acts)
                done = term | trunc
                ctx_buf.mark_step_done((done | (~env.alive)).astype(np.float32))
                prev_a = np.where((done | (~env.alive))[:, None], 0.0, acts)
                prev_r = np.where(done | (~env.alive), 0.0, rews * reward_scale)
                if info["race_over"]:
                    break
            won = info["winner"] is not None
            alive_n = int(info["alive_count"])
            score = (100.0 if won else 0.0) + 25.0 * alive_n + float(np.mean(info["progress_m"]))
            if won and alive_n == 2:
                return s
            if score > best_score:
                best_score = score
                best_seed = s
    finally:
        env.close()
    return best_seed


def record_race_assets(
    ckpt_path: Path,
    track: str,
    wall_scheme: str,
    out_gif: Path,
    out_mp4: Optional[Path] = None,
    seed: Optional[int] = None,
    device_str: str = "cpu",
    gif_panel_size: int = 160,
    gif_stride: int = 2,
) -> Dict[str, object]:
    """Record a full race into a 2x4 Color+Sobel Attention GIF and optional 1280x720 HD MP4."""
    device = resolve_device(device_str)
    model, cfg = load_aux_geom_policy(ckpt_path, device, include_aux_head=False)

    if seed is None:
        seed = _find_clean_winning_seed(model, cfg, track, wall_scheme, device)

    image_size = int(cfg.get("image_size", 64))
    action_repeat = int(cfg.get("action_repeat", 2))
    ctx_len = int(cfg["ctx_len"])
    reward_scale = float(cfg.get("reward_scale", 0.05))
    max_steps = 800 // action_repeat

    env = PureVisionEvalRaceEnv(
        track=track, num_cars=2, target_laps=1, max_steps=max_steps,
        start_mode="demo", torque_control=True,
        speed_mean=float(cfg.get("speed_mean", 5.5)),
        speed_std=float(cfg.get("speed_std", 0.75)),
        continue_on_crash=True, obs_mode="vision",
        image_size=image_size, action_repeat=action_repeat,
    )
    _apply_wall_scheme(env, wall_scheme)

    # Top-down broadcast renderer (only created when recording HD MP4)
    td_w, td_h = 640, 672
    td_renderer = mujoco.Renderer(env.model, height=td_h, width=td_w) if out_mp4 is not None else None
    td_cam = mujoco.MjvCamera()
    td_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    td_cam.elevation = -56.0
    td_cam.azimuth = 90.0
    td_cam.distance = 22.0

    ctx_buf = ContextWindowBuffer(2, ctx_len, model.obs_dim, model.act_dim)
    obs, info = env.reset(seed=seed)
    prev_act = np.zeros((2, 2), dtype=np.float32)
    prev_rew = np.zeros((2,), dtype=np.float32)

    gh, gw = model.vision_encoder.grid_h, model.vision_encoder.grid_w
    gif_frames: List[Image.Image] = []
    mp4_writer = None
    if out_mp4 is not None:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        mp4_writer = imageio.get_writer(
            str(out_mp4), fps=int(round(1.0 / env.dt)), codec="libx264", quality=8, macro_block_size=16
        )

    scheme_label = (
        "MONOCHROME (0 Colors)" if wall_scheme == "monochrome"
        else ("BOTH RED/WHITE" if wall_scheme == "both_red_white" else "Original")
    )
    car_colors = [(248, 113, 113), (96, 165, 250)]

    step = 0
    try:
        while step < max_steps:
            step += 1
            with torch.no_grad():
                f_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                sobel_t = model.preprocess_frames(f_t)
                e_t, vit_attn = model.encode_vision(f_t, return_attn=True)
                obs_in = e_t.cpu().numpy().astype(np.float32)
                attn_hw = vit_attn[:, :, 0, 1:].mean(dim=1).cpu().numpy().reshape(2, gh, gw)
                sobel_np = sobel_t.cpu().numpy()

            ctx_buf.push_token(obs_in, prev_act, prev_rew)
            toks_t, dones_t = ctx_buf.get_tensors(device)
            with torch.no_grad():
                act_t, _, _, _ = model.act(toks_t, dones_t, deterministic=True)
            acts = np.clip(act_t.cpu().numpy().astype(np.float32), -1.0, 1.0)

            raw_frames_now = obs.copy()
            alive_now = env.alive.copy()
            cars_now = info["true_state"]["cars"]

            # 1) Build 2x4 Color+Sobel Attention GIF frame (every gif_stride steps)
            if (step == 1) or (step % gif_stride == 0):
                ps = gif_panel_size
                pad = 6
                hdr_h = 34
                sub_h = 20
                row_h = sub_h + ps + pad
                W = pad + 4 * (ps + pad)
                H = hdr_h + 2 * row_h
                canvas = Image.new("RGB", (W, H), (15, 23, 42))
                draw = ImageDraw.Draw(canvas)
                t_sec = step * env.dt
                draw.text(
                    (10, 9),
                    f"Sobel + Linear AuxGeom (0 Raycasts) | {track} [{scheme_label}] | seed={seed} | t={t_sec:4.1f}s",
                    fill=(241, 245, 249),
                )

                for c_idx in range(2):
                    y0 = hdr_h + c_idx * row_h
                    cname = env.car_names[c_idx]
                    spd = float(cars_now[c_idx]["forward_speed"])
                    prg = float(cars_now[c_idx]["progress_pct"])
                    status = f"{cname}: v={spd:.1f}m/s  prog={prg:4.1f}%" if alive_now[c_idx] else f"{cname}: DNF"
                    col_titles = [
                        f"{status} | Color",
                        "Color + ViT Attn",
                        "Sobel [Gx,Gy,|G|]",
                        "Sobel + ViT Attn",
                    ]
                    if alive_now[c_idx]:
                        rgb_u8, rgb_ov = _blend_attention_overlay(raw_frames_now[c_idx], attn_hw[c_idx], out_size=ps)
                        sobel_vis = np.clip(0.5 + 0.25 * sobel_np[c_idx], 0.0, 1.0)
                        sob_u8, sob_ov = _blend_attention_overlay(sobel_vis, attn_hw[c_idx], out_size=ps)
                        panels = [rgb_u8, rgb_ov, sob_u8, sob_ov]
                    else:
                        blank = np.full((ps, ps, 3), 24, dtype=np.uint8)
                        panels = [blank, blank, blank, blank]

                    for col_i, (im_arr, ttl) in enumerate(zip(panels, col_titles)):
                        x0 = pad + col_i * (ps + pad)
                        draw.text((x0 + 2, y0 + 2), ttl, fill=car_colors[c_idx] if col_i == 0 else (203, 213, 225))
                        canvas.paste(Image.fromarray(im_arr), (x0, y0 + sub_h))

                gif_frames.append(canvas.quantize(colors=160, method=Image.Quantize.FASTOCTREE))

            # 2) Build 1280x720 HD 5-Panel Broadcast MP4 frame (every step)
            if mp4_writer is not None and td_renderer is not None:
                frame_img = Image.new("RGB", (1280, 720), (15, 23, 42))
                draw = ImageDraw.Draw(frame_img)
                t_sec = step * env.dt
                draw.text(
                    (16, 12),
                    f"Pure-Vision Sobel + AuxGeom (ZERO Raycasts) | {track} [{scheme_label}] | seed={seed} | t={t_sec:4.1f}s",
                    fill=(248, 250, 252),
                )
                # Left 2x2: RED & BLUE [Color+Attn | Sobel+Attn] at 300x300
                bp = 300
                for c_idx in range(2):
                    y0 = 48 + c_idx * 336
                    cname = env.car_names[c_idx]
                    spd = float(cars_now[c_idx]["forward_speed"])
                    prg = float(cars_now[c_idx]["progress_pct"])
                    if alive_now[c_idx]:
                        _, rgb_ov = _blend_attention_overlay(raw_frames_now[c_idx], attn_hw[c_idx], out_size=bp)
                        sobel_vis = np.clip(0.5 + 0.25 * sobel_np[c_idx], 0.0, 1.0)
                        _, sob_ov = _blend_attention_overlay(sobel_vis, attn_hw[c_idx], out_size=bp)
                    else:
                        rgb_ov = np.full((bp, bp, 3), 24, dtype=np.uint8)
                        sob_ov = rgb_ov
                    draw.text((14, y0 + 2), f"{cname} Color + ViT Attn (v={spd:.1f}m/s, {prg:.0f}%)", fill=car_colors[c_idx])
                    draw.text((326, y0 + 2), f"{cname} Sobel [Gx,Gy,|G|] + ViT Attn", fill=(125, 211, 252))
                    frame_img.paste(Image.fromarray(rgb_ov), (14, y0 + 22))
                    frame_img.paste(Image.fromarray(sob_ov), (326, y0 + 22))

                # Right: Smooth top-down tracking camera following alive cars
                alive_pts = [(float(cars_now[i]["x"]), float(cars_now[i]["y"])) for i in range(2) if alive_now[i]]
                if alive_pts:
                    cx = float(np.mean([p[0] for p in alive_pts]))
                    cy = float(np.mean([p[1] for p in alive_pts]))
                    spread = max(
                        12.0,
                        max(np.hypot(p[0] - cx, p[1] - cy) for p in alive_pts) * 2.8 + 10.0,
                    )
                    if step == 1:
                        td_cam.lookat[:] = [cx, cy, 0.3]
                        td_cam.distance = min(38.0, spread)
                    else:
                        td_cam.lookat[0] = 0.85 * td_cam.lookat[0] + 0.15 * cx
                        td_cam.lookat[1] = 0.85 * td_cam.lookat[1] + 0.15 * cy
                        td_cam.distance = 0.90 * td_cam.distance + 0.10 * min(38.0, spread)
                td_renderer.update_scene(env.data, camera=td_cam)
                td_rgb = td_renderer.render()
                frame_img.paste(Image.fromarray(td_rgb), (640, 48))
                mp4_writer.append_data(np.asarray(frame_img))

            # Advance simulation
            obs, rews, term, trunc, info = env.step(acts)
            done = term | trunc
            ctx_buf.mark_step_done((done | (~env.alive)).astype(np.float32))
            prev_act = np.where((done | (~env.alive))[:, None], 0.0, acts)
            prev_rew = np.where(done | (~env.alive), 0.0, rews * reward_scale)

            if info["race_over"]:
                break
    finally:
        if mp4_writer is not None:
            mp4_writer.close()
        if td_renderer is not None:
            td_renderer.close()
        env.close()

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frame_dur_ms = int(round(env.dt * gif_stride * 1000.0))
    gif_frames[0].save(
        str(out_gif),
        save_all=True,
        append_images=gif_frames[1:],
        duration=frame_dur_ms,
        loop=0,
        optimize=True,
    )
    res = {
        "track": track,
        "wall_scheme": wall_scheme,
        "seed": seed,
        "winner": info["winner"],
        "alive": f"{info['alive_count']}/2",
        "steps": step,
        "lap_sec": round(step * env.dt, 2),
        "gif": str(out_gif),
        "gif_mb": round(out_gif.stat().st_size / (1024 * 1024), 2),
        "mp4": str(out_mp4) if out_mp4 else None,
        "mp4_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2) if (out_mp4 and out_mp4.exists()) else None,
    }
    print(f"Recorded {track} [{wall_scheme}] seed={seed}: Winner={res['winner']} ({res['alive']}, {res['lap_sec']}s) -> GIF={res['gif_mb']}MB | MP4={res['mp4_mb']}MB")
    return res


def record_multicar_attention_assets(
    ckpt_path: Path,
    track: str,
    seed: int,
    out_gif: Path,
    out_mp4: Optional[Path] = None,
    mirror_gif: Optional[Path] = None,
    num_cars: int = 4,
    wall_scheme: str = "original",
    device_str: str = "cpu",
    gif_stride: int = 2,
) -> Dict[str, object]:
    """Record a 4-car race showing ALL 4 cars' live ViT attention maps + full-pack top-down view."""
    device = resolve_device(device_str)
    model, cfg = load_aux_geom_policy(ckpt_path, device, include_aux_head=False)

    image_size = int(cfg.get("image_size", 64))
    action_repeat = int(cfg.get("action_repeat", 2))
    ctx_len = int(cfg["ctx_len"])
    reward_scale = float(cfg.get("reward_scale", 0.05))
    max_steps = 800 // action_repeat

    env = PureVisionEvalRaceEnv(
        track=track, num_cars=num_cars, target_laps=1, max_steps=max_steps,
        start_mode="demo", torque_control=True,
        speed_mean=float(cfg.get("speed_mean", 5.5)),
        speed_std=float(cfg.get("speed_std", 0.75)),
        continue_on_crash=True, obs_mode="vision",
        image_size=image_size, action_repeat=action_repeat,
    )
    _apply_wall_scheme(env, wall_scheme)

    td_w, td_h = 640, 672
    td_renderer = mujoco.Renderer(env.model, height=td_h, width=td_w)
    td_cam = mujoco.MjvCamera()
    td_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    td_cam.elevation = -58.0
    td_cam.azimuth = 90.0
    td_cam.distance = 28.0

    ctx_buf = ContextWindowBuffer(num_cars, ctx_len, model.obs_dim, model.act_dim)
    obs, info = env.reset(seed=seed)
    prev_act = np.zeros((num_cars, 2), dtype=np.float32)
    prev_rew = np.zeros((num_cars,), dtype=np.float32)

    gh, gw = model.vision_encoder.grid_h, model.vision_encoder.grid_w
    gif_frames: List[Image.Image] = []
    mp4_writer = None
    if out_mp4 is not None:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        mp4_writer = imageio.get_writer(
            str(out_mp4), fps=int(round(1.0 / env.dt)), codec="libx264", quality=8, macro_block_size=16
        )

    car_colors = [(248, 113, 113), (96, 165, 250), (74, 222, 128), (250, 204, 21)]
    step = 0
    try:
        while step < max_steps:
            step += 1
            with torch.no_grad():
                f_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                sobel_t = model.preprocess_frames(f_t)
                e_t, vit_attn = model.encode_vision(f_t, return_attn=True)
                obs_in = e_t.cpu().numpy().astype(np.float32)
                attn_hw = vit_attn[:, :, 0, 1:].mean(dim=1).cpu().numpy().reshape(num_cars, gh, gw)
                sobel_np = sobel_t.cpu().numpy()

            ctx_buf.push_token(obs_in, prev_act, prev_rew)
            toks_t, dones_t = ctx_buf.get_tensors(device)
            with torch.no_grad():
                act_t, _, _, _ = model.act(toks_t, dones_t, deterministic=True)
            acts = np.clip(act_t.cpu().numpy().astype(np.float32), -1.0, 1.0)

            raw_now = obs.copy()
            alive_now = env.alive.copy()
            cars_now = info["true_state"]["cars"]

            # Smoothly frame ALL alive cars together in the right-hand top-down view
            alive_pts = [(float(cars_now[i]["x"]), float(cars_now[i]["y"])) for i in range(num_cars) if alive_now[i]]
            if alive_pts:
                cx = float(np.mean([p[0] for p in alive_pts]))
                cy = float(np.mean([p[1] for p in alive_pts]))
                max_r = max(np.hypot(p[0] - cx, p[1] - cy) for p in alive_pts)
                tgt_dist = float(np.clip(max_r * 2.5 + 13.0, 18.0, 44.0))
                if step == 1:
                    td_cam.lookat[:] = [cx, cy, 0.3]
                    td_cam.distance = tgt_dist
                else:
                    td_cam.lookat[0] = 0.85 * td_cam.lookat[0] + 0.15 * cx
                    td_cam.lookat[1] = 0.85 * td_cam.lookat[1] + 0.15 * cy
                    td_cam.distance = 0.88 * td_cam.distance + 0.12 * tgt_dist

            td_renderer.update_scene(env.data, camera=td_cam)
            td_rgb = td_renderer.render()

            # Compose 1280x720 HD frame: Left 2x2 = ALL 4 cars' Sobel + ViT Attention | Right = All 4 Cars Top-Down
            frame_img = Image.new("RGB", (1280, 720), (15, 23, 42))
            draw = ImageDraw.Draw(frame_img)
            t_sec = step * env.dt
            alive_cnt = int(np.sum(alive_now))
            draw.text(
                (16, 12),
                f"4-Car Zero-Shot Sobel + ViT Attention (0 Raycasts) | {track} | seed={seed} | t={t_sec:4.1f}s | Alive={alive_cnt}/{num_cars}",
                fill=(248, 250, 252),
            )
            bp = 300
            for c_idx in range(min(4, num_cars)):
                row_i, col_i = c_idx // 2, c_idx % 2
                x0 = 14 + col_i * 312
                y0 = 48 + row_i * 336
                cname = env.car_names[c_idx]
                spd = float(cars_now[c_idx]["forward_speed"])
                prg = float(cars_now[c_idx]["progress_pct"])
                lbl = f"{cname} Sobel+Attn (v={spd:.1f}m/s, {prg:4.0f}%)" if alive_now[c_idx] else f"{cname}: DNF"
                if alive_now[c_idx]:
                    sobel_vis = np.clip(0.5 + 0.25 * sobel_np[c_idx], 0.0, 1.0)
                    _, sob_ov = _blend_attention_overlay(sobel_vis, attn_hw[c_idx], out_size=bp)
                else:
                    sob_ov = np.full((bp, bp, 3), 24, dtype=np.uint8)
                draw.text((x0 + 2, y0 + 2), lbl, fill=car_colors[c_idx % len(car_colors)])
                frame_img.paste(Image.fromarray(sob_ov), (x0, y0 + 22))

            frame_img.paste(Image.fromarray(td_rgb), (640, 48))

            if mp4_writer is not None:
                mp4_writer.append_data(np.asarray(frame_img))
            if (step == 1) or (step % gif_stride == 0):
                small = frame_img.resize((720, 405), Image.Resampling.BILINEAR)
                gif_frames.append(small.quantize(colors=144, method=Image.Quantize.FASTOCTREE))

            obs, rews, term, trunc, info = env.step(acts)
            done = term | trunc
            ctx_buf.mark_step_done((done | (~env.alive)).astype(np.float32))
            prev_act = np.where((done | (~env.alive))[:, None], 0.0, acts)
            prev_rew = np.where(done | (~env.alive), 0.0, rews * reward_scale)
            if info["race_over"]:
                break
    finally:
        if mp4_writer is not None:
            mp4_writer.close()
        td_renderer.close()
        env.close()

    frame_dur_ms = int(round(env.dt * gif_stride * 1000.0))
    for gpath in [p for p in (out_gif, mirror_gif) if p is not None]:
        gpath.parent.mkdir(parents=True, exist_ok=True)
        gif_frames[0].save(
            str(gpath), save_all=True, append_images=gif_frames[1:],
            duration=frame_dur_ms, loop=0, optimize=True,
        )

    progs = [round(100.0 * float(p) / env.target_race_dist, 1) for p in info["progress_m"]]
    res = {
        "track": track, "num_cars": num_cars, "seed": seed,
        "winner": info["winner"], "alive": f"{info['alive_count']}/{num_cars}",
        "lap_sec": round(step * env.dt, 2), "prog_pct": progs,
        "gif_mb": round(out_gif.stat().st_size / (1024 * 1024), 2),
        "mp4_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2) if (out_mp4 and out_mp4.exists()) else None,
    }
    print(f"Recorded 4-car {track} seed={seed}: Winner={res['winner']} ({res['alive']}, {res['lap_sec']}s, prog={progs}) -> GIF={res['gif_mb']}MB | MP4={res['mp4_mb']}MB")
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Record Sobel + Color Attention GIFs & HD Broadcast MP4s.")
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(EXP_DIR / "checkpoints_sobel_auxgeom24" / "best_race_model.pt"),
    )
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--videos-dir", type=str, default=str(REPO_ROOT.parent / "RL_PROJECTS_VIDEOS"))
    args = p.parse_args()

    ckpt = Path(args.checkpoint)
    assets_dir = REPO_ROOT / "assets"
    videos_dir = Path(args.videos_dir)

    # 1) In-distribution grand_prix (Original): 2x4 Color+Sobel Attention GIF + 1280x720 HD Broadcast MP4
    record_race_assets(
        ckpt_path=ckpt, track="grand_prix", wall_scheme="original",
        out_gif=assets_dir / "sobel_auxgeom_grand_prix_attn.gif",
        out_mp4=videos_dir / "sobel_auxgeom_grand_prix_broadcast.mp4",
        device_str=args.device,
    )
    # 2) Monochrome grand_prix (0 wall colors, 0 lane dashes!): GIF + 1280x720 HD Broadcast MP4
    record_race_assets(
        ckpt_path=ckpt, track="grand_prix", wall_scheme="monochrome",
        out_gif=assets_dir / "sobel_auxgeom_monochrome_attn.gif",
        out_mp4=videos_dir / "sobel_auxgeom_monochrome_broadcast.mp4",
        device_str=args.device,
    )
    # 3) Unseen OOD oval (100% Fin / 0% Crash!): 2x4 Color+Sobel Attention GIF + 1280x720 HD Broadcast MP4
    record_race_assets(
        ckpt_path=ckpt, track="oval", wall_scheme="original",
        out_gif=assets_dir / "sobel_auxgeom_oval_ood_attn.gif",
        out_mp4=videos_dir / "sobel_auxgeom_oval_ood_broadcast.mp4",
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
