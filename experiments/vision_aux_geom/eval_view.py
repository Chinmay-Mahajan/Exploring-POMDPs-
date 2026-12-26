"""Interactive 3D ``mjpython`` Race Viewer for Pure-Vision Sobel + ``aux_geom`` Models.

Uses ``load_aux_geom_policy(..., include_aux_head=False)`` and ``PureVisionEvalRaceEnv``
so:
  - Exact zero-centered Sobel ``[Gx, Gy, |G|]`` preprocessing matches training 100%.
  - ``aux_geom_head`` is dropped and ZERO MuJoCo raycasts are queried at eval time.
  - Supports ``--show-attention`` (live ViT [CLS] attention HUD inside ego cam),
    ``--allow-pause``, ``--human-car``, ``--steer-deadzone``, any track
    (``grand_prix``, ``split_circuit``, ``oval``, ``mega_circuit``), and
    ``--wall-scheme`` (``original``, ``both_red_white``, ``monochrome``).

Usage:
    .venv/bin/mjpython -m experiments.vision_aux_geom.eval_view \
        --checkpoint experiments/vision_aux_geom/checkpoints_sobel_auxgeom24/best_race_model.pt \
        --track grand_prix --show-attention --allow-pause --episodes 5
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import mujoco
import mujoco.viewer
import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pomdp_car_mujoco.buffer import ContextWindowBuffer  # noqa: E402
from pomdp_car_mujoco.eval_race_view import (  # noqa: E402
    _HumanCarController,
    _render_vit_attention_hud,
)

from experiments.vision_aux_geom.eval_fixed_seeds import (  # noqa: E402
    PureVisionEvalRaceEnv,
    _apply_wall_scheme,
)
from experiments.vision_aux_geom.model_aux_geom import load_aux_geom_policy  # noqa: E402


def run_viewer(args: argparse.Namespace) -> None:
    ckpt_path = Path(args.checkpoint)
    device = torch.device("cpu")
    model, cfg = load_aux_geom_policy(ckpt_path, device, include_aux_head=False)

    track = args.track if args.track else str(cfg.get("track", "grand_prix"))
    num_cars = int(args.num_cars) if args.num_cars is not None else int(cfg.get("num_cars", 2))
    image_size = int(cfg.get("image_size", 64))
    action_repeat = int(cfg.get("action_repeat", 2))
    ctx_len = int(cfg["ctx_len"])
    reward_scale = float(cfg.get("reward_scale", 0.05))
    max_steps = args.max_steps if args.max_steps is not None else (
        1200 // action_repeat if track in ("split_circuit", "mega_circuit") else 800 // action_repeat
    )

    env = PureVisionEvalRaceEnv(
        track=track,
        num_cars=num_cars,
        target_laps=args.laps,
        max_steps=max_steps,
        start_mode=args.start_mode,
        torque_control=True,
        speed_mean=float(cfg.get("speed_mean", 5.5)),
        speed_std=float(cfg.get("speed_std", 0.75)),
        continue_on_crash=True,
        obs_mode="vision",
        image_size=image_size,
        vision_pano=False,
        action_repeat=action_repeat,
    )
    _apply_wall_scheme(env, args.wall_scheme)
    ctx_buf = ContextWindowBuffer(num_cars, ctx_len, model.obs_dim, model.act_dim)

    show_attention = bool(args.show_attention)
    attention_car = int(np.clip(args.attention_car, 0, num_cars - 1))
    ego_cam_ids = [
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        for name in env.ego_cam_names
    ]

    pause_enabled = bool(args.allow_pause or args.start_paused)
    human_car = args.human_car
    human_ctrl = _HumanCarController() if human_car is not None else None
    reset_req = threading.Event()
    paused = threading.Event()
    if args.start_paused:
        paused.set()
    step_once = threading.Event()

    def _on_key(keycode: int) -> None:
        if keycode in (259, ord("R"), ord("r")):
            reset_req.set()
            return
        if pause_enabled and keycode in (32, ord("P"), ord("p")):
            if paused.is_set():
                paused.clear()
                print("  [RESUMED]")
            else:
                paused.set()
                print("  [PAUSED — Space/P resume, '.' or N step 1 frame]")
            return
        if pause_enabled and paused.is_set() and keycode in (ord("."), ord("N"), ord("n")):
            step_once.set()
            return
        if human_ctrl is not None:
            human_ctrl.on_key(keycode)

    print("=" * 110)
    print(
        f" SOBEL PURE-VISION VIEWER | Track={track} [{args.wall_scheme}] | {num_cars} Cars | "
        f"use_sobel={model.use_sobel} | ZERO raycasts | Policy={ckpt_path.name}"
    )
    if show_attention:
        print(f" ViT Attention HUD=ON (starts on {env.car_names[attention_car]} ego cam; press '['/']' to cycle cams)")
    if human_car is not None:
        print(f" Human Control: {env.car_names[human_car]} (Arrows: ↑ Gas, ↓ Brake/Rev, ←/→ Steer, X Coast)")
    print("=" * 110)

    def _loop(viewer: Optional[Any]) -> None:
        lock_ctx = viewer.lock if viewer is not None else contextlib.nullcontext
        ep = 0
        last_attn_maps: Optional[np.ndarray] = None

        while args.episodes == 0 or ep < args.episodes:
            if viewer is not None and not viewer.is_running():
                break
            ep += 1
            reset_req.clear()
            last_attn_maps = None
            ep_seed = None if args.seed is None else (args.seed + ep - 1)

            with lock_ctx():
                obs, info = env.reset(seed=ep_seed)
                if viewer is not None and ep == 1:
                    if show_attention and ego_cam_ids[attention_car] >= 0:
                        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                        viewer.cam.fixedcamid = ego_cam_ids[attention_car]
                    else:
                        all_pts = np.vstack([env.track_geom.left_loop, env.track_geom.right_loop])
                        span = float(max(np.ptp(all_pts[:, 0]), np.ptp(all_pts[:, 1])))
                        viewer.cam.lookat[:] = [0.0, 0.0, 0.2]
                        viewer.cam.distance = max(34.0, span * 1.15)
                        viewer.cam.elevation = -62.0
                        viewer.cam.azimuth = 90.0
                    viewer.sync()

            ctx_buf.reset_all()
            if human_ctrl is not None:
                human_ctrl.reset()
            prev_act = np.zeros((num_cars, 2), dtype=np.float32)
            prev_rew = np.zeros((num_cars,), dtype=np.float32)
            step = 0
            print(f"\n--- Race {ep} (seed={ep_seed}) ---")

            while step < max_steps:
                if viewer is not None and not viewer.is_running():
                    break
                if pause_enabled and paused.is_set() and not step_once.is_set():
                    while paused.is_set() and not step_once.is_set():
                        if viewer is not None and not viewer.is_running():
                            break
                        if reset_req.is_set():
                            break
                        if viewer is not None:
                            with lock_ctx():
                                viewer.user_scn.ngeom = 0
                                if show_attention:
                                    _render_vit_attention_hud(viewer, env, last_attn_maps, ego_cam_ids, attention_car)
                                viewer.sync()
                        time.sleep(0.025)
                if step_once.is_set():
                    step_once.clear()
                if reset_req.is_set():
                    break

                step += 1
                t0 = time.perf_counter()
                with torch.no_grad():
                    f_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                    e_t, vit_attn = model.encode_vision(f_t, return_attn=show_attention)
                    obs_in = e_t.cpu().numpy().astype(np.float32)
                    if show_attention and vit_attn is not None and model.vision_encoder is not None:
                        gh, gw = model.vision_encoder.grid_h, model.vision_encoder.grid_w
                        cls_p = vit_attn[:, :, 0, 1:].mean(dim=1).cpu().numpy()
                        last_attn_maps = cls_p.reshape(num_cars, gh, gw)

                ctx_buf.push_token(obs_in, prev_act, prev_rew)
                toks_t, dones_t = ctx_buf.get_tensors(device)
                with torch.no_grad():
                    act_t, _, _, _ = model.act(toks_t, dones_t, deterministic=True)
                acts = np.clip(act_t.cpu().numpy().astype(np.float32), -1.0, 1.0)
                if args.steer_deadzone > 0.0:
                    acts[:, 1] = np.where(np.abs(acts[:, 1]) < args.steer_deadzone, 0.0, acts[:, 1])
                if human_car is not None and human_ctrl is not None:
                    acts[human_car] = human_ctrl.get_action()

                with lock_ctx():
                    obs, rews, term, trunc, info = env.step(acts)
                    if viewer is not None:
                        viewer.user_scn.ngeom = 0
                        if show_attention:
                            _render_vit_attention_hud(viewer, env, last_attn_maps, ego_cam_ids, attention_car)
                        viewer.sync()

                done = term | trunc
                ctx_buf.mark_step_done((done | (~env.alive)).astype(np.float32))
                prev_act = np.where((done | (~env.alive))[:, None], 0.0, acts)
                prev_rew = np.where(done | (~env.alive), 0.0, rews * reward_scale)

                if viewer is not None:
                    slp = env.dt * args.slowmo - (time.perf_counter() - t0)
                    if slp > 0:
                        time.sleep(slp)

                if info["race_over"]:
                    progs = [round(100.0 * float(p) / env.target_race_dist, 1) for p in info["progress_m"]]
                    print(
                        f"==> Result: Winner={info['winner']} | Alive={info['alive_count']}/{num_cars} | "
                        f"Time={step * env.dt:.1f}s | Prog%={progs}"
                    )
                    if viewer is not None:
                        time.sleep(0.8)
                    break

    if args.headless:
        _loop(None)
    else:
        with mujoco.viewer.launch_passive(env.model, env.data, key_callback=_on_key) as viewer:
            _loop(viewer)
    env.close()


def parse_args() -> argparse.Namespace:
    default_ckpt = EXP_DIR / "checkpoints_sobel_auxgeom24" / "best_race_model.pt"
    p = argparse.ArgumentParser(description="Interactive 3D viewer for Pure-Vision Sobel + aux_geom checkpoints.")
    p.add_argument("--checkpoint", type=str, default=str(default_ckpt))
    p.add_argument("--track", type=str, default=None, help="grand_prix | split_circuit | oval | mega_circuit")
    p.add_argument("--wall-scheme", type=str, default="original", choices=["original", "both_red_white", "monochrome"])
    p.add_argument("--num-cars", type=int, default=None)
    p.add_argument("--laps", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--start-mode", type=str, default="demo", choices=["demo", "grid", "rolling"])
    p.add_argument("--steer-deadzone", type=float, default=0.0)
    p.add_argument("--show-attention", action="store_true")
    p.add_argument("--attention-car", type=int, default=0)
    p.add_argument("--allow-pause", action="store_true")
    p.add_argument("--start-paused", action="store_true")
    p.add_argument("--human-car", type=int, default=None)
    p.add_argument("--slowmo", type=float, default=1.0)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    run_viewer(parse_args())
