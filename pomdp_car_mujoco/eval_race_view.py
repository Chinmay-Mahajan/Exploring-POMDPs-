"""Phase 2 Interactive macOS ``mjpython`` Race Viewer (Red vs. Blue).

Usage:
    source .venv/bin/activate

    # Physics & Track Smoke Test (both cars drive forward around Turn 1)
    mjpython -m pomdp_car_mujoco.eval_race_view --smoke-test

    # Watch trained shared policy race Red vs. Blue
    mjpython -m pomdp_car_mujoco.eval_race_view --checkpoint checkpoints_race/best_race_model.pt --episodes 0

    # Pit two different checkpoints against each other (Red vs. Blue)
    mjpython -m pomdp_car_mujoco.eval_race_view \\
        --checkpoint checkpoints_race/best_race_model.pt \\
        --blue-checkpoint checkpoints_race/iter_0100.pt

Click Reset in the MuJoCo sidebar (or press Backspace / R) anytime for a fresh race start.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.cm as cm
import mujoco
import mujoco.viewer
import numpy as np
import torch

from .buffer import ContextWindowBuffer
from .eval_view import _load_policy
from .model import TransformerActorCritic
from .race_env import CAR_NAMES, MuJoCoRacePOMDP


def _render_race_rays(
    viewer: Any,
    env: MuJoCoRacePOMDP,
    obs: np.ndarray,
    show_mode: str = "all",
) -> None:
    """Render front + side rangefinder laser rays for selected cars.

    Color code:
        - Bright Magenta: ray hit a RIVAL car (``is_car == 1.0``)!
        - Red / Yellow / Green: wall distance (< 1.5m / 1.5-3.5m / > 3.5m)
    """
    scn = viewer.user_scn
    scn.ngeom = 0
    if show_mode == "none":
        return

    if show_mode in ("all", "both"):
        cars_to_draw = tuple(range(env.num_cars))
    elif show_mode == "red":
        cars_to_draw = (0,)
    else:
        cars_to_draw = (1,) if env.num_cars > 1 else (0,)
    eye3 = np.eye(3, dtype=np.float64).flatten()
    n = env.n_rays

    for car_idx in cars_to_draw:
        if not env.alive[car_idx]:
            continue
        rays_m = env.last_raw_rays[car_idx]
        is_car = env.last_hit_is_car[car_idx]
        for k, sid in enumerate(env.ray_site_ids[car_idx]):
            if scn.ngeom + 2 > scn.maxgeom:
                break
            dist = float(rays_m[k])
            cutoff_k = float(env.ray_cutoffs[k])
            origin = env.data.site_xpos[sid].astype(np.float64)
            direction = env.data.site_xmat[sid].reshape(3, 3)[:, 2].astype(np.float64)
            end = origin + direction * dist

            if is_car[k] > 0.5:
                rgba = np.array([1.0, 0.15, 0.90, 0.95], dtype=np.float32)  # Rival car detected!
            elif dist < 1.5:
                rgba = np.array([1.0, 0.20, 0.15, 0.85], dtype=np.float32)
            elif dist < 3.5:
                rgba = np.array([1.0, 0.82, 0.15, 0.70], dtype=np.float32)
            elif dist < cutoff_k - 0.08:
                rgba = np.array([0.18, 0.90, 0.45, 0.45], dtype=np.float32)
            else:
                rgba = np.array([0.65, 0.70, 0.75, 0.22], dtype=np.float32)

            g_line = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g_line, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), eye3, rgba
            )
            mujoco.mjv_connector(g_line, mujoco.mjtGeom.mjGEOM_LINE, 2.5, origin, end)
            scn.ngeom += 1

            if dist < cutoff_k - 0.08:
                g_dot = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    g_dot,
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.array([0.055, 0.055, 0.055], dtype=np.float64),
                    end,
                    eye3,
                    rgba,
                )
                scn.ngeom += 1


def _render_vit_attention_hud(
    viewer: Any,
    env: MuJoCoRacePOMDP,
    attn_maps: Optional[np.ndarray],
    cam_ids: List[int],
    default_car_idx: int = 0,
    alpha_scale: float = 0.52,
) -> None:
    """Project live ViT ``[CLS]``-to-patch attention inside the active render camera.

    Renders a translucent ``grid_h x grid_w`` self-lit AR heatmap plane floating
    ``0.35 m`` in front of the car's ``ego_cam`` (matching its exact ``fovy`` and
    aspect ratio). Does NOT affect the policy's own offscreen camera input.

    Auto-follows whichever car's fixed onboard camera the user switches to via
    ``[`` / ``]``; in Free overview mode, projects onto ``default_car_idx``.
    """
    if attn_maps is None:
        return

    # Auto-detect if user is looking through a specific car's onboard ego camera
    active_car = int(np.clip(default_car_idx, 0, env.num_cars - 1))
    if viewer.cam.type == mujoco.mjtCamera.mjCAMERA_FIXED:
        for idx, cid in enumerate(cam_ids):
            if int(viewer.cam.fixedcamid) == cid:
                active_car = idx
                break

    if not env.alive[active_car]:
        return

    cam_id = cam_ids[active_car]
    if cam_id < 0:
        return

    scn = viewer.user_scn
    attn_hw = attn_maps[active_car]  # [grid_h, grid_w]
    grid_h, grid_w = attn_hw.shape
    a_min, a_max = float(attn_hw.min()), float(attn_hw.max())
    a_norm = (attn_hw - a_min) / max(a_max - a_min, 1e-8)

    cam_pos = env.data.cam_xpos[cam_id].astype(np.float64)
    cam_mat = env.data.cam_xmat[cam_id].reshape(3, 3).astype(np.float64)
    cam_mat_flat = cam_mat.flatten()
    x_cam = cam_mat[:, 0]   # right
    y_cam = cam_mat[:, 1]   # up
    z_cam = cam_mat[:, 2]   # backward (-z_cam is camera forward)

    # Distance safely beyond znear (~0.05-0.12 m) and closer than track walls (>0.5 m)
    d = 0.35
    fovy_deg = float(env.model.cam_fovy[cam_id])
    half_h = d * math.tan(math.radians(0.5 * fovy_deg))
    half_w = half_h * (float(env.image_width) / max(float(env.image_height), 1.0))

    tile_hx = half_w / float(grid_w)
    tile_hy = half_h / float(grid_h)
    tile_size = np.array([tile_hx * 0.98, tile_hy * 0.98, 0.0006], dtype=np.float64)
    plane_center = cam_pos - d * z_cam

    for r in range(grid_h):
        v = (0.5 - (r + 0.5) / float(grid_h)) * 2.0 * half_h
        for c in range(grid_w):
            if scn.ngeom + 1 >= scn.maxgeom:
                break
            val = float(a_norm[r, c])
            rgb = cm.inferno(val)[:3]
            alpha = 0.04 + alpha_scale * (val ** 1.15)
            rgba = np.array([rgb[0], rgb[1], rgb[2], alpha], dtype=np.float32)

            u = ((c + 0.5) / float(grid_w) - 0.5) * 2.0 * half_w
            pos = plane_center + u * x_cam + v * y_cam

            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g, mujoco.mjtGeom.mjGEOM_BOX, tile_size, pos, cam_mat_flat, rgba
            )
            g.emission = 0.85
            scn.ngeom += 1

    # Crisp 4-edge border around the exact ViT square/pano field of view
    if scn.ngeom + 4 < scn.maxgeom:
        corners = [
            plane_center - half_w * x_cam + half_h * y_cam,  # top-left
            plane_center + half_w * x_cam + half_h * y_cam,  # top-right
            plane_center + half_w * x_cam - half_h * y_cam,  # bottom-right
            plane_center - half_w * x_cam - half_h * y_cam,  # bottom-left
        ]
        border_rgba = np.array([0.99, 0.73, 0.45, 0.80], dtype=np.float32)
        eye3 = np.eye(3, dtype=np.float64).flatten()
        for k in range(4):
            g_b = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g_b, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), eye3, border_rgba
            )
            mujoco.mjv_connector(g_b, mujoco.mjtGeom.mjGEOM_LINE, 2.0, corners[k], corners[(k + 1) % 4])
            g_b.emission = 0.90
            scn.ngeom += 1


class _HumanCarController:
    """Thread-safe Arrow-key manual car controller for ``mujoco.viewer.launch_passive``.

    Uses zero-conflict GLFW Arrow keys (avoiding MuJoCo's built-in ``W`` wireframe,
    ``I`` inertia, ``J`` joints shortcuts) with smooth hold-and-decay tailored to
    macOS key-repeat latency (~0.40 s initial repeat delay):
        - Up Arrow    (265): Throttle forward (+0.95)
        - Down Arrow  (264): Brake / Reverse (-0.85)
        - Left Arrow  (263): Steer left (+0.85)
        - Right Arrow (262): Steer right (-0.85)
        - X key            : Instant coast & center steering
    """

    def __init__(self, throttle_hold_s: float = 0.48, steer_hold_s: float = 0.36) -> None:
        self._lock = threading.Lock()
        self._throttle_hold_s = float(throttle_hold_s)
        self._steer_hold_s = float(steer_hold_s)
        self._last_up = -1e9
        self._last_down = -1e9
        self._last_left = -1e9
        self._last_right = -1e9
        self._throttle = 0.0
        self._steer = 0.0

    def reset(self) -> None:
        with self._lock:
            self._last_up = self._last_down = self._last_left = self._last_right = -1e9
            self._throttle = 0.0
            self._steer = 0.0

    def on_key(self, keycode: int) -> bool:
        now = time.perf_counter()
        with self._lock:
            if keycode == 265:  # GLFW_KEY_UP
                self._last_up = now
                self._last_down = -1e9
                return True
            if keycode == 264:  # GLFW_KEY_DOWN
                self._last_down = now
                self._last_up = -1e9
                return True
            if keycode == 263:  # GLFW_KEY_LEFT
                self._last_left = now
                self._last_right = -1e9
                return True
            if keycode == 262:  # GLFW_KEY_RIGHT
                self._last_right = now
                self._last_left = -1e9
                return True
            if keycode in (ord("X"), ord("x")):
                self._last_up = self._last_down = self._last_left = self._last_right = -1e9
                self._throttle = 0.0
                self._steer = 0.0
                return True
        return False

    def get_action(self) -> np.ndarray:
        now = time.perf_counter()
        with self._lock:
            up_active = (now - self._last_up) < self._throttle_hold_s
            down_active = (now - self._last_down) < self._throttle_hold_s
            left_active = (now - self._last_left) < self._steer_hold_s
            right_active = (now - self._last_right) < self._steer_hold_s

            if up_active:
                self._throttle = min(0.95, max(0.55, self._throttle + 0.25))
            elif down_active:
                self._throttle = max(-0.85, min(-0.55, self._throttle - 0.25))
            else:
                self._throttle *= 0.72
                if abs(self._throttle) < 0.04:
                    self._throttle = 0.0

            if left_active:
                self._steer = min(0.90, max(0.35, self._steer + 0.30))
            elif right_active:
                self._steer = max(-0.90, min(-0.35, self._steer - 0.30))
            else:
                self._steer *= 0.45
                if abs(self._steer) < 0.05:
                    self._steer = 0.0

            return np.array([self._throttle, self._steer], dtype=np.float32)


def _format_race_telemetry(
    step: int,
    true_state: Dict[str, Any],
    obs: np.ndarray,
    env: MuJoCoRacePOMDP,
    actions: np.ndarray,
    ep_returns: np.ndarray,
) -> str:
    """Compact race HUD showing all N cars ordered by live track position."""
    parts = []
    n = env.n_rays
    order = true_state.get("order", list(range(env.num_cars)))
    for rank, i in enumerate(order, start=1):
        c = true_state["cars"][i]
        min_r = float(np.min(env.last_raw_rays[i]))
        sees_opp = int(np.sum(env.last_hit_is_car[i] > 0.5))
        if env.num_cars <= 2:
            parts.append(
                f"{env.car_names[i]}[prog={c['progress_pct']:5.1f}% spd={c['forward_speed']:+4.2f}m/s "
                f"min_r={min_r:4.1f}m opp={sees_opp:2d} act=[{actions[i,0]:+.2f},{actions[i,1]:+.2f}] "
                f"ret={ep_returns[i]:+6.1f}]"
            )
        else:
            status = "DNF" if not c.get("alive", True) else f"{c['forward_speed']:+4.1f}m/s"
            parts.append(
                f"P{rank}:{env.car_names[i]}({c['progress_pct']:4.1f}% {status} "
                f"opp={sees_opp} ret={ep_returns[i]:+5.0f})"
            )
    return f"step={step:3d} | LEAD={true_state['leader']:6s} | " + " | ".join(parts)


def run_race_eval(args: argparse.Namespace) -> None:
    device = torch.device("cpu")
    red_model: Optional[TransformerActorCritic] = None
    blue_model: Optional[TransformerActorCritic] = None
    ctx_len = 16
    track = args.track
    n_rays = args.n_rays
    laps = args.laps

    # Convenient --pursuit preset: tests zero-shot generalization on mega_circuit
    # with faster RED (6.8 m/s) chasing slower BLUE (4.6 m/s) from 22 m behind!
    if args.pursuit:
        args.track = "mega_circuit"
        args.track_override = True
        if args.red_max_speed is None:
            args.red_max_speed = 6.8
        if args.blue_max_speed is None:
            args.blue_max_speed = 4.6
        if args.head_start == 0.0:
            args.head_start = 22.0
        if args.max_steps is None:
            args.max_steps = 1400

    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else (1400 if (args.track == "mega_circuit" and args.track_override) else 800)
    )
    if args.smoke_test:
        side_angles = None
        num_cars = args.num_cars if args.num_cars is not None else 4
        torque_control = not args.velocity_control
        ray_cutoff = args.ray_cutoff if args.ray_cutoff is not None else 8.0
        side_ray_cutoff = args.side_ray_cutoff if args.side_ray_cutoff is not None else 4.0
        default_speed = 5.5 if torque_control else 3.8
        reward_scale = 0.05
        blue_reward_scale = 0.05
        obs_mode = "raycast"
        image_size = 64
        vision_pano = False
        action_repeat = 1
        print("=" * 112)
        print(
            f" PHASE 2 {num_cars}-CAR RACE SMOKE TEST — Track={track} | "
            f"{'TORQUE' if torque_control else 'VELOCITY'} drive | "
            f"15 front ({ray_cutoff:.1f}m) + 6 side ({side_ray_cutoff:.1f}m) rays"
        )
        print("=" * 112)
    else:
        if not args.checkpoint:
            raise ValueError("Provide --checkpoint <path.pt> or run with --smoke-test.")
        red_model, cfg = _load_policy(Path(args.checkpoint), device)
        ctx_len = int(cfg["ctx_len"])
        track = args.track if args.track_override else str(cfg.get("track", "grand_prix"))
        num_cars = args.num_cars if args.num_cars is not None else int(cfg.get("num_cars", 2))
        n_rays = int(cfg.get("n_rays", 15))
        # Backward compatibility with older velocity-control & 15m-range checkpoints
        side_angles = () if int(cfg.get("n_side_rays", 0)) == 0 else None
        torque_control = (
            False if args.velocity_control else bool(cfg.get("torque_control", False))
        )
        ray_cutoff = (
            args.ray_cutoff
            if args.ray_cutoff is not None
            else float(cfg.get("ray_cutoff", 15.0))
        )
        side_ray_cutoff = (
            args.side_ray_cutoff
            if args.side_ray_cutoff is not None
            else float(cfg.get("side_ray_cutoff", ray_cutoff))
        )
        default_speed = float(cfg.get("max_speed", 5.5 if torque_control else 3.8))
        reward_scale = float(cfg.get("reward_scale", 1.0))
        obs_mode = str(cfg.get("obs_mode", "raycast"))
        image_size = int(cfg.get("image_size", 64))
        vision_pano = bool(cfg.get("vision_pano", False))
        vision_side_dim = int(cfg.get("vision_side_dim", 0))
        action_repeat = int(cfg.get("action_repeat", 1))
        laps = args.laps if args.laps_override else int(cfg.get("laps", 1))
        if args.blue_checkpoint:
            blue_model, blue_cfg = _load_policy(Path(args.blue_checkpoint), device)
            blue_reward_scale = float(blue_cfg.get("reward_scale", 1.0))
        else:
            blue_model = red_model
            blue_reward_scale = reward_scale
        obs_desc = (
            f"Obs=VISION {'PANO ' + str(image_size) + 'x' + str(2 * image_size) + ' [L|F|R]' if vision_pano else str(image_size) + 'x' + str(image_size)}"
            f"{f'+{vision_side_dim}SideRays' if vision_side_dim > 0 else ''}"
            if obs_mode == "vision"
            else f"Sensors: front={ray_cutoff:.1f}m, side={side_ray_cutoff:.1f}m"
        )
        print("=" * 112)
        print(
            f" PHASE 2 {num_cars}-CAR RACE DEMO | Track={track} ({laps} lap) | "
            f"Drive={'TORQUE' if torque_control else 'VELOCITY'} | "
            f"{obs_desc} | "
            f"Policy={Path(args.checkpoint).name}"
            f"{' vs ' + Path(args.blue_checkpoint).name if args.blue_checkpoint else ' (shared)'}"
        )
        print("=" * 112)

    if args.max_steps is None:
        if track == "split_circuit":
            max_steps = 2400
        elif track == "mega_circuit":
            max_steps = 1600
        else:
            max_steps = 800

    # If user explicitly specifies per-car speeds or --pursuit, fix speeds;
    # otherwise support randomized N(speed_mean, speed_std) speeds!
    explicit_speeds = (
        args.red_max_speed is not None
        or args.blue_max_speed is not None
        or args.max_speed is not None
        or args.pursuit
    )
    base_speed = args.max_speed if args.max_speed is not None else default_speed
    red_speed = args.red_max_speed if args.red_max_speed is not None else base_speed
    other_speed = args.blue_max_speed if args.blue_max_speed is not None else base_speed
    car_speeds = (
        (red_speed,) + tuple(other_speed for _ in range(num_cars - 1))
        if (explicit_speeds or args.speed_std <= 0.0)
        else None
    )

    env_kwargs: Dict[str, Any] = {
        "track": track,
        "num_cars": num_cars,
        "n_rays": n_rays,
        "ray_cutoff": ray_cutoff,
        "side_ray_cutoff": side_ray_cutoff,
        "target_laps": laps,
        "max_steps": max_steps,
        "start_mode": args.start_mode,
        "sensor_noise": not args.no_sensor_noise,
        "sensor_noise_std": args.sensor_noise_std,
        "torque_control": torque_control,
        "car_max_speeds": car_speeds,
        "speed_mean": base_speed,
        "speed_std": 0.0 if explicit_speeds else args.speed_std,
        "max_steer_rad": args.max_steer,
        "tire_grip_scale": args.grip,
        "motor_power_scale": args.motor_power,
        "head_start_m": args.head_start,
        "continue_on_crash": not args.stop_on_crash,
        "obs_mode": obs_mode,
        "image_size": image_size,
        "vision_pano": vision_pano,
        "action_repeat": action_repeat,
    }
    if side_angles is not None:
        env_kwargs["side_ray_angles_deg"] = side_angles
    env = MuJoCoRacePOMDP(**env_kwargs)
    lap_m = env.track_geom.total_length
    hs = args.head_start
    red_dist = env.target_race_dist - max(0.0, -hs)
    other_dist = env.target_race_dist - max(0.0, hs)
    w_min = 2.0 * float(np.min(env.track_geom.vertex_hw))
    w_max = 2.0 * float(np.max(env.track_geom.vertex_hw))
    w_str = f"{w_min:.1f}-{w_max:.1f} m" if (w_max - w_min) > 0.2 else f"{w_min:.1f} m"
    isl_str = f", {len(env.track_geom.island_infos)} split forks" if env.track_geom.island_infos else ""
    print(
        f" Track Length: {lap_m:.1f} m (width={w_str}{isl_str}, cars={num_cars}) | "
        f"Distance to Finish: RED={red_dist:.1f} m, Rivals={other_dist:.1f} m"
    )
    spd_desc = (
        f"RED={red_speed:.2f}, Rivals={other_speed:.2f} m/s"
        if car_speeds is not None
        else f"Random ~ N({base_speed:.2f}, {args.speed_std:.2f}) m/s per race"
    )
    print(
        f" Dynamics: {spd_desc} | max_steer={args.max_steer:.2f} rad | "
        f"grip={args.grip:.2f}x | motor={args.motor_power:.2f}x"
        f"{f' | steer_deadzone={args.steer_deadzone:.3f}' if args.steer_deadzone > 0.0 else ''}"
    )

    ctx_obs_dim = red_model.obs_dim if red_model is not None else env.obs_dim
    ctx_buf = ContextWindowBuffer(num_envs=num_cars, ctx_len=ctx_len, obs_dim=ctx_obs_dim, act_dim=env.act_dim)

    # Interactive features (all opt-in via CLI flags)
    show_attention = bool(args.show_attention)
    if show_attention and obs_mode != "vision":
        print("[Note] --show-attention requires a vision-mode checkpoint; disabling attention HUD.")
        show_attention = False
    attention_car = int(np.clip(args.attention_car, 0, num_cars - 1))
    pause_enabled = bool(args.allow_pause or args.start_paused)
    human_car: Optional[int] = None
    if args.human_car is not None:
        if not (0 <= args.human_car < num_cars):
            raise ValueError(f"--human-car ({args.human_car}) must be in [0, {num_cars - 1}]")
        human_car = int(args.human_car)

    ego_cam_ids = [
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        for name in env.ego_cam_names
    ]

    interactive_notes: List[str] = []
    if show_attention:
        interactive_notes.append(f"ViT Attention HUD=ON (default {env.car_names[attention_car]}, follows '['/']' cam)")
    if pause_enabled:
        interactive_notes.append("Pause=ON (Space/P to pause, '.' or N to step 1 frame)")
    if human_car is not None:
        interactive_notes.append(
            f"Human={env.car_names[human_car]} (Arrows: ↑ Gas, ↓ Brake/Rev, ←/→ Steer, X Coast)"
        )
    if interactive_notes:
        print(" Interactive: " + " | ".join(interactive_notes))

    reset_requested = threading.Event()
    paused_event = threading.Event()
    if args.start_paused:
        paused_event.set()
    single_step_requested = threading.Event()
    human_ctrl = _HumanCarController() if human_car is not None else None

    def _on_key(keycode: int) -> None:
        if keycode in (259, ord("R"), ord("r")):
            reset_requested.set()
            return
        if pause_enabled and keycode in (32, ord("P"), ord("p")):
            if paused_event.is_set():
                paused_event.clear()
                print("  [RESUMED]")
            else:
                paused_event.set()
                print("  [PAUSED — press Space/P to resume, '.' or N to step 1 frame]")
            return
        if pause_enabled and paused_event.is_set() and keycode in (ord("."), ord("N"), ord("n")):
            single_step_requested.set()
            return
        if human_ctrl is not None:
            human_ctrl.on_key(keycode)

    def _run_races(viewer: Optional[Any]) -> None:
        win_counts: Dict[str, int] = {name: 0 for name in env.car_names}
        crashes, total_finished = 0, 0
        lock_ctx = viewer.lock if viewer is not None else contextlib.nullcontext
        total_eps = args.episodes
        ep = 0
        last_attn_maps: Optional[np.ndarray] = None

        while total_eps == 0 or ep < total_eps:
            if viewer is not None and not viewer.is_running():
                break
            ep += 1
            reset_requested.clear()
            ep_seed = None if args.seed is None else (args.seed + ep)

            def _do_reset(seed_val: Optional[int], reason: str = "") -> Tuple[np.ndarray, Dict[str, Any]]:
                nonlocal last_attn_maps
                last_attn_maps = None
                if human_ctrl is not None:
                    human_ctrl.reset()
                with lock_ctx():
                    o, inf = env.reset(seed=seed_val)
                    if viewer is not None:
                        _render_race_rays(viewer, env, o, show_mode=args.rays)
                        viewer.sync()
                ctx_buf.reset_all()
                ep_label = f"{ep}" if total_eps == 0 else f"{ep}/{total_eps}"
                prefix = f"[{reason}] " if reason else ""
                grid_str = ", ".join(
                    f"{c['name']}{'[HUMAN]' if idx == human_car else ''}({c['max_speed']:.1f}m/s)"
                    for idx, c in enumerate(inf["true_state"]["cars"])
                )
                print(f"\n--- {prefix}Race {ep_label} ({args.start_mode}, {num_cars} cars) | {grid_str} ---")
                return o, inf

            if viewer is not None and ep == 1:
                all_pts = np.vstack([env.track_geom.left_loop, env.track_geom.right_loop])
                span = float(max(np.ptp(all_pts[:, 0]), np.ptp(all_pts[:, 1])))
                with viewer.lock():
                    if show_attention and ego_cam_ids[attention_car] >= 0:
                        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                        viewer.cam.fixedcamid = ego_cam_ids[attention_car]
                    else:
                        viewer.cam.lookat[:] = [0.0, 0.0, 0.2]
                        viewer.cam.distance = max(34.0, span * 1.15)
                        viewer.cam.elevation = -62.0
                        viewer.cam.azimuth = 90.0

            obs, info = _do_reset(ep_seed)
            prev_action = np.zeros((num_cars, 2), dtype=np.float32)
            prev_reward = np.zeros((num_cars,), dtype=np.float32)
            ep_returns = np.zeros((num_cars,), dtype=np.float64)
            prev_sim_time = float(env.data.time)
            step = 0

            while step < max_steps:
                if viewer is not None and not viewer.is_running():
                    break

                # Interactive pause loop (keeps camera orbit, '['/']' cam switch & attention HUD live!)
                if pause_enabled and paused_event.is_set() and not single_step_requested.is_set():
                    while paused_event.is_set() and not single_step_requested.is_set():
                        if viewer is not None and not viewer.is_running():
                            break
                        if reset_requested.is_set():
                            break
                        if viewer is not None:
                            with lock_ctx():
                                _render_race_rays(viewer, env, obs, show_mode=args.rays)
                                if show_attention:
                                    _render_vit_attention_hud(
                                        viewer, env, last_attn_maps, ego_cam_ids, attention_car
                                    )
                                viewer.sync()
                        time.sleep(0.025)
                    if viewer is not None and not viewer.is_running():
                        break
                if single_step_requested.is_set():
                    single_step_requested.clear()

                gui_reset = viewer is not None and float(env.data.time) < prev_sim_time - 1e-6
                if reset_requested.is_set() or gui_reset:
                    reset_requested.clear()
                    obs, info = _do_reset(None, reason="GUI Reset")
                    prev_action.fill(0.0)
                    prev_reward.fill(0.0)
                    ep_returns.fill(0.0)
                    prev_sim_time = float(env.data.time)
                    step = 0
                    continue

                step += 1
                step_t0 = time.perf_counter()

                if args.smoke_test:
                    actions = np.tile(np.array([[0.65, 0.05]], dtype=np.float32), (num_cars, 1))
                else:
                    assert red_model is not None and blue_model is not None
                    if obs_mode == "vision":
                        with torch.no_grad():
                            f_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                            e_t, vit_attn = red_model.encode_vision(f_t, return_attn=show_attention)
                            obs_in = e_t.cpu().numpy().astype(np.float32)
                            if show_attention and vit_attn is not None and red_model.vision_encoder is not None:
                                gh = red_model.vision_encoder.grid_h
                                gw = red_model.vision_encoder.grid_w
                                cls_p = vit_attn[:, :, 0, 1:].mean(dim=1).cpu().numpy()
                                last_attn_maps = cls_p.reshape(num_cars, gh, gw)
                        if red_model.vision_side_dim > 0:
                            obs_in = np.concatenate([obs_in, env.get_side_rays()], axis=-1)
                    else:
                        obs_in = obs
                    ctx_buf.push_token(obs_in, prev_action, prev_reward)
                    tokens_t, dones_t = ctx_buf.get_tensors(device)
                    if red_model is blue_model:
                        act_t, _, _, _ = red_model.act(
                            tokens_t, dones_t, deterministic=not args.stochastic
                        )
                        actions = np.clip(act_t.cpu().numpy().astype(np.float32), -1.0, 1.0)
                    else:
                        a0, _, _, _ = red_model.act(tokens_t[0:1], dones_t[0:1], deterministic=not args.stochastic)
                        a_rest, _, _, _ = blue_model.act(tokens_t[1:], dones_t[1:], deterministic=not args.stochastic)
                        actions = np.clip(
                            np.vstack([a0.cpu().numpy(), a_rest.cpu().numpy()]).astype(np.float32),
                            -1.0,
                            1.0,
                        )
                    if args.steer_deadzone > 0.0:
                        actions[:, 1] = np.where(
                            np.abs(actions[:, 1]) < args.steer_deadzone, 0.0, actions[:, 1]
                        )

                if human_car is not None and human_ctrl is not None:
                    actions[human_car] = human_ctrl.get_action()

                with lock_ctx():
                    if viewer is not None and float(env.data.time) < prev_sim_time - 1e-6:
                        reset_requested.set()
                        step -= 1
                        continue
                    obs, rewards, terminated, truncated, info = env.step(actions)
                    prev_sim_time = float(env.data.time)
                    if viewer is not None:
                        _render_race_rays(viewer, env, obs, show_mode=args.rays)
                        if show_attention:
                            _render_vit_attention_hud(
                                viewer, env, last_attn_maps, ego_cam_ids, attention_car
                            )
                        viewer.sync()

                done_arr = terminated | truncated
                race_over = bool(info.get("race_over", np.any(done_arr)))
                ep_returns += rewards * info.get("active_mask", np.ones(num_cars, dtype=np.float32))

                # Announce clean overtakes & individual DNF cars while surviving cars keep racing!
                for passer, passed in info.get("overtakes", []):
                    print(
                        f"  [step {step:3d}] OVERTAKE: {env.car_names[passer]} cleanly passed "
                        f"{env.car_names[passed]} (+{env.overtake_bonus:.0f})!"
                    )
                if not race_over:
                    for i in range(num_cars):
                        if info["wall_crashed"][i]:
                            print(f"  [step {step:3d}] {env.car_names[i]} DNF (wall crash) -> {info['alive_count']} cars still racing!")
                        elif info["car_collided"][i]:
                            print(f"  [step {step:3d}] {env.car_names[i]} DNF (car collision) -> {info['alive_count']} cars still racing!")

                if not args.smoke_test:
                    ctx_buf.mark_step_done((done_arr | (~env.alive)).astype(np.float32))
                    prev_action = np.where((done_arr | (~env.alive))[:, None], 0.0, actions)
                    # Scale prev_reward token identically to training (raw returns still logged above)
                    r_scales = np.full((num_cars,), blue_reward_scale, dtype=np.float32)
                    r_scales[0] = reward_scale
                    prev_reward = np.where(done_arr | (~env.alive), 0.0, rewards * r_scales)

                if step == 1 or step % args.print_every == 0 or race_over:
                    print(
                        _format_race_telemetry(
                            step, info["true_state"], obs, env, actions, ep_returns
                        )
                    )

                if viewer is not None:
                    sleep_time = env.dt * args.slowmo - (time.perf_counter() - step_t0)
                    if sleep_time > 0:
                        time.sleep(sleep_time)

                if race_over:
                    total_finished += 1
                    if info["winner"] is not None:
                        win_counts[info["winner"]] += 1
                        result_str = f"1ST PLACE: {info['winner']}! ({info['alive_count']}/{num_cars} finished alive)"
                    elif info.get("all_dnf", False):
                        crashes += 1
                        result_str = "ALL CARS DNF!"
                    elif info["car_collision"]:
                        crashes += 1
                        who = " & ".join(
                            env.car_names[i] for i in range(num_cars) if info["car_collided"][i]
                        )
                        result_str = f"CAR-TO-CAR COLLISION ({who})!"
                    elif any(info["wall_crashed"]):
                        crashes += 1
                        who = " & ".join(
                            env.car_names[i] for i in range(num_cars) if info["wall_crashed"][i]
                        )
                        result_str = f"WALL CRASH ({who})"
                    else:
                        result_str = f"TIMEOUT (Leader: {info['true_state']['leader']})"
                    rets_str = ", ".join(
                        f"{env.car_names[i]}={ep_returns[i]:+.0f}" for i in range(num_cars)
                    )
                    print(
                        f"==> Race {ep} Result: {result_str} | Time: {step * env.dt:.2f}s | Returns: {rets_str}"
                    )
                    if viewer is not None:
                        pause_end = time.perf_counter() + 1.0
                        while time.perf_counter() < pause_end and viewer.is_running():
                            if reset_requested.is_set() or float(env.data.time) < prev_sim_time - 1e-6:
                                reset_requested.clear()
                                break
                            time.sleep(0.05)
                    break

        if total_finished > 0:
            print("\n" + "=" * 72)
            print(f" Race Summary ({total_finished} races, {num_cars} cars)")
            print("=" * 72)
            for name, cnt in win_counts.items():
                print(f"  {name:8s} Wins : {cnt} ({100.0 * cnt / total_finished:.1f}%)")
            print(f"  Crashes       : {crashes} ({100.0 * crashes / total_finished:.1f}%)")
            print("=" * 72)

    if args.headless:
        _run_races(viewer=None)
    else:
        try:
            with mujoco.viewer.launch_passive(env.model, env.data, key_callback=_on_key) as viewer:
                _run_races(viewer=viewer)
        except RuntimeError as exc:
            if "mjpython" in str(exc).lower() or "main thread" in str(exc).lower():
                print(
                    "\n[macOS Viewer Tip] Launch the race viewer with `mjpython`:\n"
                    "    source .venv/bin/activate\n"
                    "    mjpython -m pomdp_car_mujoco.eval_race_view --smoke-test\n"
                )
            raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 Interactive 2-Car (Red & Blue) Race Viewer.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Shared policy (or Red car) checkpoint.")
    parser.add_argument("--blue-checkpoint", type=str, default=None, help="Optional separate checkpoint for Blue car.")
    parser.add_argument("--smoke-test", action="store_true", help="Drive both cars forward to test track & lasers.")
    parser.add_argument(
        "--track",
        type=str,
        default="mega_circuit",
        choices=["grand_prix", "oval", "mega_circuit", "split_circuit"],
    )
    parser.add_argument("--track-override", action="store_true")
    parser.add_argument("--num-cars", type=int, default=None, help="Number of racing cars (>= 2; defaults to checkpoint's num_cars or 4 on smoke-test).")
    parser.add_argument(
        "--pursuit",
        action="store_true",
        help="Generalization pursuit test: unseen mega_circuit, faster RED (6.8 m/s) chasing BLUE (4.6 m/s) from 22 m behind.",
    )
    parser.add_argument(
        "--head-start",
        type=float,
        default=0.0,
        help="Handicap head start in meters (>0: BLUE starts ahead so RED covers more distance; <0: RED starts ahead).",
    )
    parser.add_argument("--laps", type=int, default=1)
    parser.add_argument("--laps-override", action="store_true")
    parser.add_argument("--n-rays", type=int, default=15)
    parser.add_argument("--ray-cutoff", type=float, default=None, help="Override front sensor range (m).")
    parser.add_argument("--side-ray-cutoff", type=float, default=None, help="Override side sensor range (m).")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--start-mode", type=str, default="demo", choices=["demo", "grid", "rolling"])
    parser.add_argument("--no-sensor-noise", action="store_true")
    parser.add_argument("--sensor-noise-std", type=float, default=0.02)
    # Runtime car dynamics overrides (great for testing POMDP adaptation!)
    parser.add_argument("--velocity-control", action="store_true", help="Force velocity-servo mode instead of torque (<motor>) drive.")
    parser.add_argument("--max-speed", type=float, default=None, help="Fixed max speed (m/s) for all cars.")
    parser.add_argument("--speed-std", type=float, default=0.75, help="Random per-car speed std sigma in m/s (0 = equal speeds).")
    parser.add_argument("--stop-on-crash", action="store_true", help="End race when 1 car crashes instead of DNFing it.")
    parser.add_argument("--red-max-speed", type=float, default=None, help="Override max speed (m/s) for RED car only.")
    parser.add_argument("--blue-max-speed", type=float, default=None, help="Override max speed (m/s) for BLUE car only.")
    parser.add_argument("--max-steer", type=float, default=0.60, help="Max front steering angle in radians (<= 0.60).")
    parser.add_argument("--grip", type=float, default=1.0, help="Tire friction multiplier (e.g., 0.5 = slippery, 1.3 = slicks).")
    parser.add_argument("--motor-power", type=float, default=1.0, help="Drive motor torque multiplier (default: 1.0).")
    parser.add_argument(
        "--steer-deadzone",
        type=float,
        default=0.0,
        help="Optional inference steering deadzone in [0, 1): snaps |steer| < deadzone to 0.0 to prevent tiny jitters (default: 0.0 = off).",
    )

    parser.add_argument("--episodes", type=int, default=5, help="Number of races (0 = endless until viewer closes).")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--slowmo", type=float, default=1.0)
    parser.add_argument("--print-every", type=int, default=15)
    parser.add_argument("--rays", type=str, default="all", choices=["all", "both", "red", "blue", "none"])
    # Optional interactive viewer features
    parser.add_argument(
        "--show-attention",
        action="store_true",
        help="Project live ViT [CLS]-to-patch attention heatmap inside the car's render camera (vision checkpoints).",
    )
    parser.add_argument(
        "--attention-car",
        type=int,
        default=0,
        help="Default car index for --show-attention (0=RED, 1=BLUE, ...; auto-follows '['/']' onboard cams).",
    )
    parser.add_argument(
        "--allow-pause",
        action="store_true",
        help="Enable pausing/resuming simulation time with Space or P (and single-stepping with '.' or N).",
    )
    parser.add_argument(
        "--start-paused",
        action="store_true",
        help="Start the interactive viewer paused (implies --allow-pause).",
    )
    parser.add_argument(
        "--human-car",
        type=int,
        default=None,
        help="Manually drive car index (0=RED, 1=BLUE, ...) with Arrow keys (↑ Gas, ↓ Brake/Rev, ←/→ Steer, X Coast).",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    run_race_eval(parse_args())


if __name__ == "__main__":
    main()
