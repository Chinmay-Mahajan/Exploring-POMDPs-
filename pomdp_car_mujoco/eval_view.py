"""Interactive MuJoCo passive viewer & telemetry evaluator for POMDP Car Navigation.

macOS Note (plan.md Section 2)
------------------------------
On macOS, interactive viewing MUST be launched with ``mjpython`` instead of
plain ``python`` because MuJoCo's GLFW viewer needs the main OS thread:

    source .venv/bin/activate

    # Milestone 1: Physics & Raycast Smoke Test (fixed steering command [0.6, 0.25])
    mjpython -m pomdp_car_mujoco.eval_view --smoke-test

    # Milestone 3: Render trained checkpoint with live State vs Observation telemetry
    mjpython -m pomdp_car_mujoco.eval_view --checkpoint checkpoints/best_model.pt

For quick text-only evaluation without opening a GUI window, pass ``--headless``.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import mujoco.viewer
import numpy as np
import torch

from .buffer import ContextWindowBuffer
from .env import MuJoCoCarPOMDP
from .model import TransformerActorCritic


def _load_policy(
    checkpoint_path: Path, device: torch.device
) -> Tuple[TransformerActorCritic, Dict[str, Any]]:
    """Load saved TransformerActorCritic weights for inference/eval.

    Training-only auxiliary modules (``target_vit``, ``aux_next_latent_head``,
    ``aux_raycast_head``) are excluded during inference and evaluation.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    vision_pano = bool(cfg.get("vision_pano", False))
    vision_side_dim = int(cfg.get("vision_side_dim", 0))
    image_size = int(cfg.get("image_size", 64))
    image_width = int(cfg.get("image_width", 2 * image_size if vision_pano else image_size))
    raw_grid = cfg.get("vision_grid_size", (8, 16) if vision_pano else 8)
    vision_grid_size = tuple(raw_grid) if isinstance(raw_grid, (list, tuple)) else int(raw_grid)
    model = TransformerActorCritic(
        obs_dim=int(cfg["obs_dim"]),
        act_dim=int(cfg["act_dim"]),
        ctx_len=int(cfg["ctx_len"]),
        d_model=int(cfg["d_model"]),
        n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_heads"]),
        gated=bool(cfg.get("gated", False)),
        log_std_min=float(cfg.get("log_std_min", TransformerActorCritic.LOG_STD_MIN)),
        obs_mode=str(cfg.get("obs_mode", "raycast")),
        image_size=image_size,
        image_width=image_width,
        vision_embed_dim=int(cfg.get("vision_embed_dim", 64)),
        vision_side_dim=vision_side_dim,
        vision_grid_size=vision_grid_size,
        detach_critic=bool(cfg.get("detach_critic", False)),
        aux_raycast_dim=0,
        aux_next_latent=False,
    ).to(device)
    aux_prefixes = ("target_vit.", "aux_next_latent_head.", "aux_raycast_head.")
    filtered_sd = {
        k: v
        for k, v in ckpt["model_state_dict"].items()
        if not k.startswith(aux_prefixes)
    }
    model.load_state_dict(filtered_sd, strict=True)
    model.eval()
    return model, cfg


def _render_rangefinder_rays(
    viewer: Any,
    env: MuJoCoCarPOMDP,
    obs: np.ndarray,
    ray_site_ids: List[int],
) -> None:
    """Draw the exact +/-60 deg rangefinder laser beams & hit dots in ``viewer.user_scn``.

    Colors reflect proximity so obstacle sensing is immediately visible:
        - Red    (< 2.0 m): immediate hazard
        - Yellow (2.0-5.0 m): nearby obstacle / wall
        - Green  (5.0-14.9 m): distant wall hit
        - Gray   (>= 14.9 m): cutoff / no hit
    """
    scn = viewer.user_scn
    scn.ngeom = 0
    rays_m = obs[: env.n_rays] * env.ray_cutoff
    eye3 = np.eye(3, dtype=np.float64).flatten()

    for idx, sid in enumerate(ray_site_ids):
        if scn.ngeom + 2 > scn.maxgeom:
            break
        dist = float(rays_m[idx])
        origin = env.data.site_xpos[sid].astype(np.float64)
        direction = env.data.site_xmat[sid].reshape(3, 3)[:, 2].astype(np.float64)
        end = origin + direction * dist

        if dist < 2.0:
            rgba = np.array([1.0, 0.18, 0.15, 0.90], dtype=np.float32)
        elif dist < 5.0:
            rgba = np.array([1.0, 0.80, 0.12, 0.80], dtype=np.float32)
        elif dist < env.ray_cutoff - 0.1:
            rgba = np.array([0.15, 0.90, 0.45, 0.65], dtype=np.float32)
        else:
            rgba = np.array([0.65, 0.70, 0.75, 0.35], dtype=np.float32)

        # Laser beam line
        g_line = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g_line, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), eye3, rgba
        )
        mujoco.mjv_connector(g_line, mujoco.mjtGeom.mjGEOM_LINE, 3.0, origin, end)
        scn.ngeom += 1

        # Hit-point marker sphere (only when ray hits inside cutoff)
        if dist < env.ray_cutoff - 0.1:
            g_dot = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g_dot,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.06, 0.06, 0.06], dtype=np.float64),
                end,
                eye3,
                rgba,
            )
            scn.ngeom += 1


def _format_telemetry(
    step: int,
    true_state: Dict[str, Any],
    obs: np.ndarray,
    n_rays: int,
    ray_cutoff: float,
    action: np.ndarray,
    reward: float,
    ep_return: float,
) -> str:
    """Build a compact side-by-side readout of TRUE STATE vs AGENT OBSERVATION."""
    rays_m = obs[:n_rays] * ray_cutoff
    # 5-sector scan across [-60, -30, 0, +30, +60] deg (R60 -> L60)
    idx_5 = np.linspace(0, n_rays - 1, 5).round().astype(int)
    r_prof = "/".join(f"{rays_m[i]:4.1f}" for i in idx_5)
    obs_dist_m = float(obs[n_rays]) * 30.0
    obs_bearing_deg = math.degrees(math.atan2(float(obs[n_rays + 1]), float(obs[n_rays + 2])))

    steer_deg = math.degrees(0.5 * (true_state["fl_steer_rad"] + true_state["fr_steer_rad"]))
    yaw_deg = math.degrees(true_state["yaw_rad"])

    return (
        f"step={step:3d} | "
        f"STATE[pos=({true_state['x']:+5.2f},{true_state['y']:+5.2f}) "
        f"yaw={yaw_deg:+6.1f}deg spd={true_state['forward_speed']:+4.2f}m/s "
        f"yaw_r={true_state['yaw_rate']:+4.2f} steer={steer_deg:+5.1f}deg] | "
        f"OBS[rays(R->L)={r_prof}m g_dist={obs_dist_m:4.1f}m bear={obs_bearing_deg:+5.1f}deg] | "
        f"ACT=[{action[0]:+.2f},{action[1]:+.2f}] r={reward:+6.2f} ret={ep_return:+7.2f}"
    )


def run_evaluation(args: argparse.Namespace) -> None:
    """Run either smoke-test fixed action or a trained Transformer-PPO checkpoint."""
    device = torch.device("cpu")
    model: Optional[TransformerActorCritic] = None
    ctx_len = 16
    arena = args.arena
    n_rays = args.n_rays
    sensor_noise = args.sensor_noise

    if args.smoke_test:
        fixed_action = np.array(args.fixed_action, dtype=np.float32)
        print("=" * 105)
        print(f" MODE: Physics & Raycast Smoke Test | Fixed Action = [{fixed_action[0]:.2f}, {fixed_action[1]:.2f}]")
        print(" Verify: car accelerates forward, steers smoothly, rays hit walls/obstacles (NOT goal), crashes reset.")
        print("=" * 105)
    else:
        if not args.checkpoint:
            raise ValueError("Provide --checkpoint <path.pt> or run with --smoke-test.")
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}. Train first with `python -m pomdp_car_mujoco.train_ppo` "
                "or run `--smoke-test`."
            )
        model, cfg = _load_policy(ckpt_path, device)
        ctx_len = int(cfg["ctx_len"])
        arena = args.arena if args.arena_override else str(cfg.get("arena", "default"))
        n_rays = int(cfg.get("n_rays", 15))
        sensor_noise = args.sensor_noise or bool(cfg.get("sensor_noise", False))
        print("=" * 105)
        print(
            f" MODE: Trained Policy Evaluation | Checkpoint = {ckpt_path} | "
            f"Arena = {arena} | ctx_len = {ctx_len} | "
            f"{'Stochastic' if args.stochastic else 'Deterministic (mean)'}"
        )
        print("=" * 105)

    if args.fixed_start:
        start_mode = "fixed"
    elif args.start_mode is not None:
        start_mode = args.start_mode
    elif args.randomize_start:
        start_mode = "random"
    else:
        start_mode = "demo"

    env = MuJoCoCarPOMDP(
        arena=arena,
        n_rays=n_rays,
        sensor_noise=sensor_noise,
        start_mode=start_mode,
        near_wall_prob=args.near_wall_prob,
        max_steps=args.max_steps,
        max_speed=args.max_speed,
        max_steer_rad=args.max_steer,
        tire_grip_scale=args.grip,
        motor_power_scale=args.motor_power,
    )
    print(
        f" Dynamics: max_spd={args.max_speed:.2f} m/s | max_steer={args.max_steer:.2f} rad | "
        f"grip={args.grip:.2f}x | motor={args.motor_power:.2f}x"
    )

    ctx_buf = ContextWindowBuffer(
        num_envs=1,
        ctx_len=ctx_len,
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
    )
    ray_site_ids = [
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, f"ray_site_{i}")
        for i in range(env.n_rays)
    ]

    reset_requested = threading.Event()

    def _on_key(keycode: int) -> None:
        # Backspace (GLFW 259, MuJoCo's Reset shortcut) or 'R' (82) -> fresh random spawn
        if keycode in (259, ord("R"), ord("r")):
            reset_requested.set()

    def _run_episodes(viewer: Optional[Any]) -> None:
        ep_returns: List[float] = []
        ep_success: List[bool] = []
        ep_crashes: List[bool] = []
        ep_lengths: List[int] = []

        lock_ctx = viewer.lock if viewer is not None else contextlib.nullcontext
        total_eps = args.episodes  # 0 means loop continuously until viewer closes
        ep = 0

        while total_eps == 0 or ep < total_eps:
            if viewer is not None and not viewer.is_running():
                break

            ep += 1
            reset_requested.clear()
            ep_seed = None if args.seed is None else (args.seed + ep)

            def _do_fresh_reset(seed_val: Optional[int], reason: str = "") -> Tuple[np.ndarray, Dict[str, Any]]:
                with lock_ctx():
                    o, inf = env.reset(seed=seed_val)
                    if viewer is not None:
                        if not args.no_rays:
                            _render_rangefinder_rays(viewer, env, o, ray_site_ids)
                        viewer.sync()
                ctx_buf.reset_all()
                ts0 = inf["true_state"]
                spawn_tag = inf.get("spawn_type", start_mode)
                ep_label = f"{ep}" if total_eps == 0 else f"{ep}/{total_eps}"
                prefix = f"[{reason}] " if reason else ""
                print(
                    f"\n--- {prefix}Episode {ep_label} [{spawn_tag}] "
                    f"(start=({ts0['x']:+.2f},{ts0['y']:+.2f}), yaw={math.degrees(ts0['yaw_rad']):+.0f}deg "
                    f"-> goal {env.arena_config.goal_pos}) ---"
                )
                return o, inf

            if viewer is not None and ep == 1:
                with viewer.lock():
                    viewer.cam.lookat[:] = [0.0, 0.0, 0.2]
                    viewer.cam.distance = 20.0
                    viewer.cam.elevation = -55.0
                    viewer.cam.azimuth = 90.0

            obs, info = _do_fresh_reset(ep_seed)
            prev_action = np.zeros((1, env.act_dim), dtype=np.float32)
            prev_reward = np.zeros((1,), dtype=np.float32)
            ep_return = 0.0
            prev_sim_time = float(env.data.time)
            step = 0

            while step < args.max_steps:
                if viewer is not None and not viewer.is_running():
                    break

                # Detect GUI Reset button click (MuJoCo resets data.time -> 0.0)
                # or Backspace / 'R' keypress -> immediately sample a fresh start!
                gui_reset_clicked = (
                    viewer is not None and float(env.data.time) < prev_sim_time - 1e-6
                )
                if reset_requested.is_set() or gui_reset_clicked:
                    reset_requested.clear()
                    obs, info = _do_fresh_reset(None, reason="GUI Reset")
                    prev_action.fill(0.0)
                    prev_reward.fill(0.0)
                    ep_return = 0.0
                    prev_sim_time = float(env.data.time)
                    step = 0
                    continue

                step += 1
                step_t0 = time.perf_counter()

                if args.smoke_test:
                    action = np.array(args.fixed_action, dtype=np.float32)
                else:
                    assert model is not None
                    ctx_buf.push_token(obs[None, :], prev_action, prev_reward)
                    tokens_t, dones_t = ctx_buf.get_tensors(device)
                    act_t, _, _, _ = model.act(
                        tokens_t,
                        dones_t,
                        deterministic=not args.stochastic,
                    )
                    action = np.clip(act_t[0].cpu().numpy().astype(np.float32), -1.0, 1.0)
                    if args.steer_deadzone > 0.0 and abs(float(action[1])) < args.steer_deadzone:
                        action[1] = 0.0

                with lock_ctx():
                    # Re-check inside lock in case GUI Reset happened right before step
                    if viewer is not None and float(env.data.time) < prev_sim_time - 1e-6:
                        reset_requested.set()
                        step -= 1
                        continue
                    obs, reward, terminated, truncated, info = env.step(action)
                    prev_sim_time = float(env.data.time)
                    if viewer is not None:
                        if not args.no_rays:
                            _render_rangefinder_rays(viewer, env, obs, ray_site_ids)
                        viewer.sync()

                done = terminated or truncated
                ep_return += reward

                if not args.smoke_test:
                    ctx_buf.mark_step_done(np.array([done], dtype=np.float32))
                    prev_action[0] = 0.0 if done else action
                    prev_reward[0] = 0.0 if done else reward

                if step == 1 or step % args.print_every == 0 or done:
                    print(
                        _format_telemetry(
                            step=step,
                            true_state=info["true_state"],
                            obs=obs,
                            n_rays=env.n_rays,
                            ray_cutoff=env.ray_cutoff,
                            action=action,
                            reward=reward,
                            ep_return=ep_return,
                        )
                    )

                if viewer is not None:
                    target_dt = env.dt * args.slowmo
                    sleep_time = target_dt - (time.perf_counter() - step_t0)
                    if sleep_time > 0:
                        time.sleep(sleep_time)

                if done:
                    if info["reached_goal"]:
                        outcome = "REACHED GOAL"
                    elif info["crashed"]:
                        outcome = "CRASHED"
                    else:
                        outcome = "TIMEOUT"
                    ep_returns.append(ep_return)
                    ep_success.append(bool(info["reached_goal"]))
                    ep_crashes.append(bool(info["crashed"]))
                    ep_lengths.append(step)
                    print(
                        f"==> Episode {ep} Result: {outcome} | Steps: {step} "
                        f"({step * env.dt:.2f}s) | Return: {ep_return:+.2f} | "
                        f"Final Dist: {info['dist_to_goal']:.2f}m"
                    )
                    if viewer is not None:
                        # Pause briefly between episodes, waking immediately on Reset/close
                        pause_end = time.perf_counter() + 0.8
                        while time.perf_counter() < pause_end and viewer.is_running():
                            if reset_requested.is_set() or float(env.data.time) < prev_sim_time - 1e-6:
                                reset_requested.clear()
                                break
                            time.sleep(0.05)
                    break

        if ep_returns:
            print("\n" + "=" * 72)
            print(f" Evaluation Summary ({len(ep_returns)} episodes)")
            print("=" * 72)
            print(f"  Mean Return      : {np.mean(ep_returns):+.2f} (+/- {np.std(ep_returns):.2f})")
            print(f"  Success Rate     : {100.0 * np.mean(ep_success):.1f}%")
            print(f"  Crash Rate       : {100.0 * np.mean(ep_crashes):.1f}%")
            print(f"  Mean Episode Len : {np.mean(ep_lengths):.1f} steps ({np.mean(ep_lengths) * env.dt:.2f}s)")
            print("=" * 72)

    if args.headless:
        _run_episodes(viewer=None)
    else:
        try:
            with mujoco.viewer.launch_passive(
                env.model, env.data, key_callback=_on_key
            ) as viewer:
                _run_episodes(viewer=viewer)
        except RuntimeError as exc:
            msg = str(exc)
            if "mjpython" in msg.lower() or "main thread" in msg.lower():
                print(
                    "\n[macOS Viewer Tip] On macOS, MuJoCo's interactive viewer requires `mjpython`:\n"
                    "    source .venv/bin/activate\n"
                    f"    mjpython -m pomdp_car_mujoco.eval_view "
                    f"{'--smoke-test' if args.smoke_test else f'--checkpoint {args.checkpoint}'}\n"
                )
            raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render and evaluate POMDP Car Navigation in MuJoCo passive viewer."
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained .pt checkpoint.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run Milestone 1 physics & raycast smoke test with fixed action [0.6, 0.25].",
    )
    parser.add_argument(
        "--fixed-action",
        type=float,
        nargs=2,
        default=[0.6, 0.25],
        metavar=("THROTTLE", "STEER"),
        help="Fixed [throttle, steer] command used with --smoke-test.",
    )
    parser.add_argument("--arena", type=str, default="default", choices=["default", "chicane", "open"])
    parser.add_argument("--arena-override", action="store_true", help="Override checkpoint's saved arena preset.")
    parser.add_argument("--n-rays", type=int, default=15)
    parser.add_argument("--sensor-noise", action="store_true")
    parser.add_argument(
        "--start-mode",
        type=str,
        default=None,
        choices=["demo", "mixed", "near_wall", "random", "fixed"],
        help="Spawn mode: demo (default: random forward-facing toward goal), mixed, near_wall, random, or fixed.",
    )
    parser.add_argument("--near-wall-prob", type=float, default=0.40, help="Near-wall spawn probability in mixed mode.")
    parser.add_argument("--randomize-start", action="store_true", help="Enable random start during --smoke-test.")
    parser.add_argument("--fixed-start", action="store_true", help="Shorthand for --start-mode fixed.")
    parser.add_argument("--max-speed", type=float, default=3.5, help="Max car speed in m/s at demo time (default: 3.5).")
    parser.add_argument("--max-steer", type=float, default=0.60, help="Max steering angle in radians (<= 0.60).")
    parser.add_argument("--grip", type=float, default=1.0, help="Tire friction multiplier (e.g., 0.5 = slippery).")
    parser.add_argument("--motor-power", type=float, default=1.0, help="Drive motor torque multiplier (default: 1.0).")
    parser.add_argument(
        "--steer-deadzone",
        type=float,
        default=0.0,
        help="Optional inference steering deadzone in [0, 1): snaps |steer| < deadzone to 0.0 (default: 0.0 = off).",
    )
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of episodes to run (0 = continuous endless random episodes until viewer closes).",
    )
    parser.add_argument("--stochastic", action="store_true", help="Sample actions instead of using policy mean.")
    parser.add_argument("--slowmo", type=float, default=1.0, help="Playback slow-motion multiplier (1.0 = real time).")
    parser.add_argument("--print-every", type=int, default=10, help="Print telemetry line every N steps.")
    parser.add_argument("--no-rays", action="store_true", help="Hide live rangefinder laser overlay in viewer.")
    parser.add_argument("--headless", action="store_true", help="Evaluate without opening GUI viewer.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional fixed RNG seed for reproducible spawns (default: None = fresh random spawn every run).",
    )
    return parser.parse_args()


def main() -> None:
    run_evaluation(parse_args())


if __name__ == "__main__":
    main()
