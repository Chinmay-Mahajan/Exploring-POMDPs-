"""Pure-Vision Fixed-Seed Multi-Episode Evaluator & Probe Runner (ZERO raycasts at eval).

Evaluates a trained checkpoint across fixed seeds (default ``seed=0..19``) on
``grand_prix`` and ``split_circuit`` using **pure front-cam RGB vision only**:
- ``aux_geom_head`` is excluded at load time.
- ``PureVisionEvalRaceEnv`` overrides ``_get_mode_obs`` so MuJoCo ``mj_ray`` is
  NEVER called during evaluation.
- Optionally runs ``pomdp_car_mujoco.eval_vision_probes`` and compares ``z_t``
  linear probe R^2 directly against the baseline (wall-dist R^2 ~ 0.547, speed R^2 ~ 0.730).

Usage:
    source .venv/bin/activate
    python -m experiments.vision_aux_geom.eval_fixed_seeds \
        --checkpoint experiments/vision_aux_geom/checkpoints/best_race_model.pt \
        --tracks grand_prix split_circuit --num-seeds 20 --run-probes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pomdp_car_mujoco.buffer import ContextWindowBuffer  # noqa: E402
from pomdp_car_mujoco.eval_view import _load_policy  # noqa: E402
from pomdp_car_mujoco.eval_vision_probes import run_probes  # noqa: E402
from pomdp_car_mujoco.race_env import MuJoCoRacePOMDP  # noqa: E402
from pomdp_car_mujoco.train_ppo import resolve_device  # noqa: E402


class PureVisionEvalRaceEnv(MuJoCoRacePOMDP):
    """Eval-only vision env guaranteeing ZERO MuJoCo raycast calls."""

    def _get_mode_obs(self) -> np.ndarray:
        # Pure vision only — bypass _get_obs_all() / mj_ray completely!
        return self._render_vision_all()


def eval_track_fixed_seeds(
    model: torch.nn.Module,
    cfg: Dict[str, Any],
    track: str,
    num_cars: int,
    num_seeds: int,
    start_mode: str,
    device: torch.device,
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
        "num_cars": num_cars,
        "num_seeds": num_seeds,
        "finish_rate_pct": round(100.0 * finishes / max(1, num_seeds), 1),
        "crash_rate_pct": round(100.0 * float(np.mean(dnf_fracs)), 1),
        "mean_progress_pct": round(float(np.mean(mean_progs)), 1),
        "max_progress_pct": round(float(np.mean(max_progs)), 1),
        "mean_win_lap_sec": round(float(np.mean(lap_secs)), 2) if lap_secs else None,
        "mean_return": round(float(np.mean(ep_returns)), 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Pure-vision fixed-seed eval (zero raycasts) + optional linear probes.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--tracks", nargs="+", default=["grand_prix", "split_circuit"])
    p.add_argument("--num-cars", type=int, default=2)
    p.add_argument("--num-seeds", type=int, default=20, help="Evaluates fixed seeds 0..N-1 (default 20).")
    p.add_argument("--start-mode", type=str, default="demo", choices=["demo", "grid", "rolling"])
    p.add_argument("--device", type=str, default="auto", choices=["cpu", "auto", "mps", "cuda"])
    p.add_argument("--run-probes", action="store_true", help="Also run eval_vision_probes and compare against baseline R^2.")
    p.add_argument("--probe-steps", type=int, default=2000)
    p.add_argument("--out-dir", type=str, default=None)
    args = p.parse_args()

    device = resolve_device(args.device)
    ckpt_path = Path(args.checkpoint)
    model, cfg = _load_policy(ckpt_path, device)
    assert not hasattr(model, "aux_geom_head") or getattr(model, "aux_geom_head") is None

    out_dir = Path(args.out_dir) if args.out_dir else (ckpt_path.parent / "pure_vision_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 98)
    print(f" PURE-VISION FIXED-SEED EVAL (ZERO RAYCASTS) | Policy={ckpt_path.name} | Seeds=0..{args.num_seeds - 1}")
    print("=" * 98)
    results: Dict[str, Any] = {"checkpoint": str(ckpt_path), "tracks": {}}
    for trk in args.tracks:
        res = eval_track_fixed_seeds(
            model=model,
            cfg=cfg,
            track=trk,
            num_cars=args.num_cars,
            num_seeds=args.num_seeds,
            start_mode=args.start_mode,
            device=device,
        )
        results["tracks"][trk] = res
        lap_s = f"{res['mean_win_lap_sec']:.2f}s" if res["mean_win_lap_sec"] is not None else "n/a"
        print(
            f"  {trk:14s} ({args.num_cars}c, {args.num_seeds} seeds) | "
            f"Fin={res['finish_rate_pct']:5.1f}% | Crash={res['crash_rate_pct']:5.1f}% | "
            f"MeanProg={res['mean_progress_pct']:5.1f}% | MaxProg={res['max_progress_pct']:5.1f}% | "
            f"WinLap={lap_s:>6s} | Ret={res['mean_return']:+7.2f}"
        )

    if args.run_probes:
        probe_args = argparse.Namespace(
            checkpoint=str(ckpt_path),
            track=str(cfg.get("track", "grand_prix")),
            probe_steps=args.probe_steps,
            clip_steps=40,
            ridge_alpha=10.0,
            deterministic=True,
            steer_deadzone=0.0,
            seed=42,
            device=args.device,
            out_dir=str(out_dir / "vision_probes"),
        )
        probe_metrics = run_probes(probe_args)
        results["probes"] = probe_metrics
        print("-" * 98)
        print(
            f"  Linear Probe Comparison vs Baseline (z_t wall R^2~0.547, speed R^2~0.730):\n"
            f"    z_t wall-dist R^2 = {probe_metrics['r2_wall_gtrxl_z']:+.4f} (e_t={probe_metrics['r2_wall_vit_e']:+.4f})\n"
            f"    z_t speed     R^2 = {probe_metrics['r2_speed_gtrxl_z']:+.4f} (e_t={probe_metrics['r2_speed_vit_e']:+.4f})"
        )

    (out_dir / "fixed_seed_eval.json").write_text(json.dumps(results, indent=2))
    print(f" Saved results -> {(out_dir / 'fixed_seed_eval.json').resolve()}")
    print("=" * 98)


if __name__ == "__main__":
    main()
