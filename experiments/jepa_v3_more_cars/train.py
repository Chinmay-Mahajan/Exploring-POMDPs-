"""Pure-CV Front-Camera-Only Multi-Car JEPA-v3 Training Launcher.

Trains the exact ``jepa_v3`` pure-vision architecture (64x64 front RGB camera ONLY,
zero raycasts, HybridViT 8x8 -> GTrXL K=16, detached critic, JEPA EMA target_vit +
VICReg variance hinge, 3-group independent gradient clipping) with MORE cars
(default: 4 cars) and saves all checkpoints & plots separately under:

    experiments/jepa_v3_more_cars/
      ├── checkpoints/
      └── plots/

Works identically on macOS (Apple Silicon MPS / CPU) and Google Colab Linux GPU
(automatically configures ``MUJOCO_GL=egl`` + NVIDIA GLVND ICD on Linux CUDA).

Usage:
    # From scratch: 4 cars on grand_prix (front cam only, zero raycasts)
    .venv/bin/python experiments/jepa_v3_more_cars/train.py

    # 4 cars on mega_circuit or split_circuit
    .venv/bin/python experiments/jepa_v3_more_cars/train.py --track mega_circuit --num-cars 4

    # 6 cars on mega_circuit (Colab L4 GPU)
    python experiments/jepa_v3_more_cars/train.py --track mega_circuit --num-cars 6 --num-races 2 --device cuda

    # Warm-start from your 2-car pure-CV jepa_v3 checkpoint & fine-tune on 4 cars
    .venv/bin/python experiments/jepa_v3_more_cars/train.py --warmstart-2car --iterations 1200

    # Preview exact underlying command without running
    .venv/bin/python experiments/jepa_v3_more_cars/train.py --dry-run
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path


EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
DEFAULT_2CAR_CKPT = REPO_ROOT / "checkpoints_race_grand_prix_2cars_vision_jepa_v3" / "best_race_model.pt"


def _ensure_linux_nvidia_egl() -> None:
    """Configure GPU-accelerated headless EGL on Linux (prevents Colab llvmpipe fallback)."""
    if platform.system() != "Linux":
        return
    os.environ.setdefault("MUJOCO_GL", "egl")
    icd_path = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if not icd_path.exists():
        try:
            icd_path.parent.mkdir(parents=True, exist_ok=True)
            icd_path.write_text(
                '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}\n'
            )
            print(f"[EGL] Created NVIDIA GLVND ICD config -> {icd_path}")
        except PermissionError:
            pass


def build_command(args: argparse.Namespace) -> list[str]:
    run_tag = args.run_name if args.run_name else f"{args.track}_{args.num_cars}cars"
    save_dir = Path(args.save_dir) if args.save_dir else (EXP_DIR / "checkpoints" / run_tag)
    plot_dir = Path(args.plot_dir) if args.plot_dir else (EXP_DIR / "plots" / run_tag)

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "pomdp_car_mujoco.train_race_ppo",
        # Multi-car Pure-CV (front camera ONLY — no --vision-side-rays, no --vision-pano, no --aux-raycast)
        "--track", args.track,
        "--num-cars", str(args.num_cars),
        "--num-races", str(args.num_races),
        "--obs-mode", "vision",
        "--image-size", str(args.image_size),
        "--action-repeat", "2",
        "--vision-embed-dim", str(args.vision_embed_dim),
        # Exact jepa_v3 stability & JEPA EMA + VICReg recipe
        "--detach-critic",
        "--aux-next-latent",
        "--aux-coef", "0.15",
        "--ema-tau", "0.99",
        "--var-reg-coef", "0.10",
        "--var-target", "0.25",
        "--gate-bias", "0.5",
        "--reward-scale", "0.05",
        "--vf-coef", "0.25",
        "--vf-clip-eps", "0.5",
        "--log-std-min", "-2.5",
        "--target-kl", "0.015",
        "--lr", str(args.lr),
        "--iterations", str(args.iterations),
        "--rollout-steps", str(args.rollout_steps),
        "--minibatch-chunks", str(args.minibatch_chunks),
        "--ppo-epochs", str(args.ppo_epochs),
        "--seed", str(args.seed),
        "--device", args.device,
        "--save-dir", str(save_dir),
        "--plot-dir", str(plot_dir),
    ]

    latest_ckpt = save_dir / "latest_race_model.pt"
    if args.resume:
        cmd.extend(["--resume", str(args.resume)])
        if args.reset_optimizer:
            cmd.append("--reset-optimizer")
    elif args.auto_resume and latest_ckpt.exists():
        print(f"[Auto-Resume] Continuing from {latest_ckpt}")
        cmd.extend(["--resume", str(latest_ckpt)])
    elif args.warmstart_2car:
        if not DEFAULT_2CAR_CKPT.exists():
            raise FileNotFoundError(f"2-car jepa_v3 checkpoint not found: {DEFAULT_2CAR_CKPT}")
        print(f"[Warm-Start] Loading 2-car pure-CV jepa_v3 weights from {DEFAULT_2CAR_CKPT}")
        cmd.extend(["--resume", str(DEFAULT_2CAR_CKPT), "--reset-optimizer"])

    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Pure-CV (front camera only) JEPA-v3 on more cars in experiments/jepa_v3_more_cars/."
    )
    parser.add_argument(
        "--track",
        type=str,
        default="split_circuit",
        choices=["grand_prix", "oval", "mega_circuit", "split_circuit"],
        help="Circuit preset (default: split_circuit).",
    )
    parser.add_argument("--num-cars", type=int, default=4, help="Number of cars per race (>= 2, default: 4).")
    parser.add_argument("--num-races", type=int, default=2, help="Parallel race arenas (default: 2 -> 8 total agents for 4 cars).")
    parser.add_argument("--image-size", type=int, default=64, choices=[64, 84])
    parser.add_argument("--vision-embed-dim", type=int, default=64, choices=[64, 128])
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--minibatch-chunks", type=int, default=16)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default=None, help="Optional subfolder tag inside checkpoints/ & plots/.")
    parser.add_argument("--save-dir", type=str, default=None, help="Optional custom checkpoint directory (e.g., Google Drive path).")
    parser.add_argument("--plot-dir", type=str, default=None, help="Optional custom plot directory.")
    parser.add_argument("--warmstart-2car", action="store_true", help="Warm-start from 2-car jepa_v3/best_race_model.pt with reset optimizer.")
    parser.add_argument("--auto-resume", action="store_true", help="Resume from latest_race_model.pt in save-dir if present.")
    parser.add_argument("--resume", type=str, default=None, help="Explicit checkpoint path to resume from.")
    parser.add_argument("--reset-optimizer", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the exact command and exit without training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _ensure_linux_nvidia_egl()
    cmd = build_command(args)

    print("Command:\n  " + " \\\n    ".join(cmd))
    if args.dry_run:
        return

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    raise SystemExit(subprocess.call(cmd, cwd=str(REPO_ROOT), env=env))


if __name__ == "__main__":
    main()
