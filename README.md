# POMDP Autonomous Racing (MuJoCo + Sobel ViT + GTrXL-PPO)

A pure-PyTorch reinforcement learning project (no black-box RL libraries) training **decentralized multi-car racing agents under genuine partial observability (POMDP)** in MuJoCo.

The final model drives using **only a single `64×64` front-facing camera converted to color-invariant Sobel edges** — with **zero raycasts, zero velocity sensors, and zero global pose at evaluation time** — and generalizes zero-shot to **monochrome grey walls (`95%` win rate), unseen tracks (`100%` on `oval`), and unseen car counts (`2 → 4` cars, `24/24` wins)**.

![Zero-Shot 4-Car Sobel + ViT Attention](assets/sobel_auxgeom_4cars_grand_prix_attn.gif)
*Zero-shot 4-car race on `grand_prix` (`seed=10`, **4/4 alive**, `17.9 s`) from a policy trained on **only 2 cars** using **Sobel front-cam vision only** (`0` raycasts at eval).*

> **HD 1280×720 Broadcast Videos:** [Google Drive Folder](https://drive.google.com/drive/folders/1YD_NpBSvkeqi9ldyi6OjQKNHoDX50XWu?usp=sharing)

---

## How the Project Evolved

1. **Single-Car Raycast POMDP** — Built a GTrXL (GRU-gated causal Transformer, `K=16`) policy that infers hidden speed and pose from 15 noisy rangefinders (`100%` goal success).
2. **Multi-Car Self-Play** — Scaled to $N$-car torque-driven racing with shared weights (`97.5–100%` finishes on `mega_circuit`, `16/16` zero-shot wins on unseen `split_circuit`, `2 → 6` cars).
3. **Pure RGB Vision + JEPA** — Replaced all raycasts with a `64×64` onboard F1 T-cam, `HybridViTEncoder`, and EMA JEPA next-latent prediction (`100%` finish on `grand_prix`).
4. **Vision + Side Rays** — Added 6 flank rays to cut Turn-1 blind-spot crashes on `split_circuit` (`5/10 → 0/10`) and fixed Colab L4 EGL rendering (`179×` faster, `~300 FPS`).
5. **The Shortcut Discovery** — Stripping wall colors to monochrome grey crashed **every RGB model (`100% → 0%` Fin)**, proving RGB policies cheated on red/white inner curbs vs. dark outer walls.
6. **Final Model: Sobel + Linear Geometry Head** — Replaced raw RGB with zero-centered Sobel edges and added one training-only linear head (`nn.Linear(64, 24)`) on `z_t`. Result: **`95%` monochrome finish**, **`100%` unseen `oval`**, **`24/24` zero-shot 4-car wins**, and **`0` raycasts at eval**.

---

## Final Model Architecture (`experiments/vision_aux_geom/`)

```mermaid
flowchart TD
    CAM["Onboard F1 T-Cam RGB Frame I_t (3 x 64 x 64, dt = 0.10 s)"]
    SOBEL["Zero-Centered GPU Sobel Frontend (0 params)\nGrayscale -> replicate pad -> [Gx*18, Gy*9, (|G|-0.024)*9] in [-3, +3]"]
    VIT["HybridViTEncoder (110k params)\n2-Layer Conv Stem -> 8x8 Patches + [CLS] -> 2-Layer Pre-LN ViT -> e_t (R^64)"]
    GTRXL["GTrXL Temporal Belief Trunk (171k params, K = 16 / 1.6 s)\nToken [e_t, a_{t-1}, r_{t-1}] -> Causal + Episode Mask -> 2-Layer GRU-Gated Transformer -> z_t (R^64)"]

    ACTOR["Actor Head (Train + Eval, 132 params)\nLinear(64->2) -> (throttle, steer)"]
    CRITIC["Critic Head (Train Only)\nz_t.detach() -> Linear(64->1)"]
    GEOM["Linear Geometry Head (Train Only, 1.5k params)\nLinear(64->24) -> [21 rays, v, w, nearest_wall]"]
    JEPA["JEPA + VICReg (Train Only)\nf_psi(z_t, a_t) -> Frozen EMA Target ViT(Sobel(I_{t+1}))"]

    CAM --> SOBEL --> VIT --> GTRXL
    GTRXL --> ACTOR
    GTRXL -.-> CRITIC
    GTRXL -.-> GEOM
    GTRXL -.-> JEPA
```

**Why each piece exists:**
- **Zero-Centered Sobel `[Gx, Gy, |G|]` (`0` params):** Strips wall hue completely while keeping crisp road/wall/rival geometry (`std ≈ 0.5` per channel, no `+0.5` offset).
- **HybridViT + GTrXL (`281,316` eval params):** Extracts spatial edge features `e_t`, then integrates the last `1.6 s` (`K=16`) into a belief state `z_t` that tracks speed, yaw rate, and walls that just passed outside the `±37.5°` camera FOV.
- **Training-Only Linear Geometry Head (`nn.Linear(64, 24)`):** Supervises `z_t` with privileged rays, speed `v`, yaw rate `w`, and nearest-wall clearance during training (`MSE w=0.20`, `2×` weight on blind-spot side rays), then is **dropped completely at eval time**.
- **Stability Guardrails:** Detached critic (`z_t.detach()`), JEPA EMA (`τ=0.99`) + VICReg variance hinge, cosine LR decay (`4e-5 → 1e-5`), and strict per-minibatch KL stop (`0.010`) with pre-step weight rollback (`>0.020`).

---

## Final Model Results & Visual Artifacts

All numbers below are from `experiments/vision_aux_geom/checkpoints_sobel_auxgeom24/best_race_model.pt` (iter `364`) evaluated with **verified `0` raycast queries**.

### 1. Zero-Raycast Generalization (20 Fixed Seeds)

| Track & Wall Condition | Cars | Seeds | Fin% | Crash% | Mean Prog% | Win Lap |
|---|---:|---:|---:|---:|---:|---:|
| **`grand_prix` (`original`)** | 2 | 20 | **95.0%** | **7.5%** | 91.3% | **17.49 s** |
| **`grand_prix` (`monochrome` — zero wall colors)** | 2 | 20 | **95.0%** | 12.5% | 89.7% | **17.48 s** |
| **Unseen `oval`** | 2 | 20 | **100.0%** | **0.0%** | 93.9% | **16.11 s** |
| **Zero-Shot 4 Cars (`grand_prix` & unseen `oval`)** | 4 | 12 each | **100.0% (24/24)** | 20.8% | 84.2% | **14.0–16.4 s** |
| Unseen `mega_circuit` (`200 m`) / `split_circuit` (`280 m`) | 2 | 20 | 0.0% / 0.0% | 47.5% / 92.5% | 67.3% / 39.3% | n/a |
| `grand_prix` (`both_red_white` zebra outer wall) | 2 | 20 | 0.0% | 55.0% | -0.6% | n/a |

> **Monochrome (`95%`) vs. Zebra Outer Wall (`0%`):** Sobel removes 100% of **hue** shortcuts (grey walls match colored walls at `17.48 s` vs `17.49 s`), while painting alternating red/white stripes onto the outer wall creates high-contrast vertical `Gx` texture on the right side that the model never saw in training.

![Monochrome Zero-Color Walls — Sobel + ViT Attention](assets/sobel_auxgeom_monochrome_attn.gif)
*`grand_prix` with all wall colors stripped to uniform grey (`95.0%` Fin): Raw RGB | Color+Attn | Sobel | Sobel+Attn.*

### 2. What the Model Sees & Remembers (Attention + Linear Probes)

Even though the `64×64` front camera (`±37.5°` horizontal FOV) **cannot see `±60°` or `±90°` flank walls in a single frame**, GTrXL's temporal belief `z_t` reconstructs them linearly (`N = 2,000` active steps, 80/20 chronological split):

| Probed Physical Quantity | Direct `aux_geom` $R^2$ | Refit `z_t` $R^2$ | Refit `e_t` $R^2$ | Temporal Gain (`z_t - e_t`) |
|---|---:|---:|---:|---:|
| **`ray_left (+60°)`** *(outside FOV)* | +0.385 | **`+0.807`** | +0.642 | `+0.165` |
| **`side_left (+90°)`** *(blind spot)* | **`+0.547`** | **`+0.778`** | +0.668 | `+0.110` |
| **`side_right (-90°)`** *(blind spot)* | **`+0.482`** | **`+0.660`** | +0.538 | `+0.122` |
| **Linear Speed `v` (m/s)** | +0.014 | **`+0.589`** | +0.423 | `+0.166` |
| **Yaw Rate `w` (rad/s)** | +0.294 | **`+0.482`** | +0.141 | **`+0.341 (3.4×)`** |

![Sobel 3-Row Attention Grid](assets/sobel_auxgeom_attention_grid.png)
*8 rollout timesteps on `grand_prix`: Raw RGB (top), zero-centered Sobel `[Gx, Gy, |G|]` (middle), and ViT `[CLS]` attention over Sobel edges (bottom).*

![Linear Probes e_t vs z_t](assets/sobel_auxgeom_probes.png)
*Chronological 80/20 linear probes comparing single-frame ViT `e_t` (left) against post-GTrXL temporal belief `z_t` (right).*

**More Latest-Model Clips:** [Grand Prix 8-Panel Attn](assets/sobel_auxgeom_grand_prix_attn.gif) · [Grand Prix Broadcast](assets/sobel_auxgeom_grand_prix_broadcast.gif) · [Monochrome Broadcast](assets/sobel_auxgeom_monochrome_broadcast.gif) · [Unseen Oval 8-Panel Attn](assets/sobel_auxgeom_oval_ood_attn.gif) · [Unseen Oval Broadcast](assets/sobel_auxgeom_oval_ood_broadcast.gif)

---

## Quickstart

### 1. Install
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r req.txt
```
> **macOS:** Use `.venv/bin/mjpython` for interactive 3D viewers; use standard `python` for training, eval, and recording.

### 2. Watch the Final Model Drive Live (Zero Raycasts)
```bash
# 4-car zero-shot race on monochrome grey walls with live ViT attention HUD
.venv/bin/mjpython -m experiments.vision_aux_geom.eval_view \
  --checkpoint experiments/vision_aux_geom/checkpoints_sobel_auxgeom24/best_race_model.pt \
  --track grand_prix --wall-scheme monochrome --num-cars 4 --show-attention --allow-pause
```

### 3. Run the 20-Seed Benchmark + Probes, or Train from Scratch
```bash
# Full 20-seed benchmark + wall-color OOD + linear probes
python -m experiments.vision_aux_geom.eval_fixed_seeds \
  --checkpoint experiments/vision_aux_geom/checkpoints_sobel_auxgeom24/best_race_model.pt \
  --tracks grand_prix split_circuit oval mega_circuit --num-seeds 20 --run-probes --wall-color-test

# Train Stage 6 from scratch (or open experiments/vision_aux_geom/colab_aux_geom.ipynb for Colab L4)
python -m experiments.vision_aux_geom.train \
  --track grand_prix --num-cars 2 --num-races 4 \
  --iterations 400 --aux-geom-coef 0.2 --side-ray-weight 2.0 \
  --target-kl 0.010 --lr 4e-5 --lr-end 1e-5 --lr-decay-start 80 --device auto
```

<details>
<summary><strong>Earlier Milestone Commands (Stages 1–4)</strong></summary>

```bash
# Stage 3: Pure RGB Vision + JEPA
.venv/bin/mjpython -m pomdp_car_mujoco.eval_race_view \
  --checkpoint checkpoints_race_grand_prix_2cars_vision_jepa_v3/best_race_model.pt \
  --track split_circuit --track-override --show-attention --allow-pause --rays none

# Stage 2: 4-Car Pure Raycast Racing
.venv/bin/mjpython -m pomdp_car_mujoco.eval_race_view \
  --checkpoint checkpoints_race_mega_v2_4cars/best_race_model.pt \
  --track split_circuit --track-override --num-cars 4

# Stage 1: Single-Car Raycast POMDP
.venv/bin/mjpython -m pomdp_car_mujoco.eval_view --checkpoint checkpoints/best_model.pt
```
</details>

---

## Repository Layout

```text
├── experiments/vision_aux_geom/    # Final model: Sobel + Linear aux_geom_head, trainer, eval, viewer & Colab L4 notebook
│   └── checkpoints_sobel_auxgeom24/  # Trained iter-364 weights + 20-seed & probe eval_report
├── pomdp_car_mujoco/               # Core MuJoCo POMDP envs, HybridViT, GTrXL-PPO, viewers & probes
├── assets/                         # README GIFs & diagnostic PNGs (HD MP4s on Google Drive)
├── checkpoints*/                   # 5 kept milestone best_*.pt weights (16 MB total)
└── req.txt / LICENSE
```
