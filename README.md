# POMDP Autonomous Car Navigation & Multi-Agent Racing (MuJoCo + Hybrid ViT + GTrXL-PPO)

A pure-PyTorch reinforcement learning research project (zero black-box RL libraries) exploring **genuine partial observability (POMDP)** in 4-wheel rear-drive, front-steering **MuJoCo** race cars—progressing from noisy rangefinder navigation to competitive multi-car self-play, pixels-only Vision Transformers with JEPA self-supervision, and finally **color-invariant Sobel edge vision with a minimal linear geometry head** that generalizes zero-shot to **monochrome tracks, unseen circuits, and unseen car counts** using **zero raycasts at evaluation**.

![Zero-Shot 4-Car Sobel + ViT Attention + Top-Down Pack](assets/sobel_auxgeom_4cars_grand_prix_attn.gif)
*Zero-shot 4-car race (`grand_prix`, `seed=10`, **4/4 alive**, `17.9 s` win) from a policy trained on **only 2 cars** with **zero-centered Sobel `[Gx, Gy, |G|]` front-cam vision only** (`0` raycasts at eval). Left `2×2`: all 4 cars' live ViT `[CLS]` attention overlaid on Sobel edges. Right: all 4 cars racing together.*

> **HD 1280×720 Broadcast MP4s** are hosted on **[Google Drive](https://drive.google.com/drive/folders/1YD_NpBSvkeqi9ldyi6OjQKNHoDX50XWu?usp=sharing)** to keep the git repository lightweight; animated GIFs of every milestone are embedded directly below.

---

## Project Progression

```mermaid
flowchart LR
    S1["1. Phase 1\nSingle-Car Raycast\nGTrXL-PPO\n100% Goal Success"]
    S2["2. Phase 2\nN-Car Self-Play\nTorque + Splits\n16/16 OOD Wins"]
    S3["3. Phase 3A\nRGB Vision + JEPA\nHybridViT + GTrXL\n100% GP / 15.1s"]
    S4["4. Phase 3B\nVision + 6 Side Rays\nColab L4 (179x EGL)\n0/10 Turn-1 Crash"]
    S5["5. Color Ablation\nMonochrome = 0% Fin\nExposed RGB Wall\nColor Shortcut"]
    S6["6. Phase 3C\nSobel + Linear AuxGeom\n95% Monochrome Fin\n100% 4-Car & Oval"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

| Stage | Sensors (Eval Time) | Core Addition | Key Quantitative Result |
|---|---|---|---|
| **1. Single-Car POMDP** | 15 noisy rays + goal bearing (`18d`) | GTrXL GRU-gated causal Transformer (`K=16`) + episode-boundary masking | **100% goal success** with hidden velocity/pose |
| **2. Multi-Car Racing** | 15 front + 6 side rays (`48d`, $N$-invariant) | Shared-parameter decentralized self-play, torque drive, variable speeds, `split_circuit` | **97.5–100% Fin** on `mega_circuit`; **16/16 (100%) zero-shot wins** on unseen `split_circuit`; transfers `2→6` cars & `0.65×` grip |
| **3. Pure RGB Vision** | `64×64` F1 T-cam RGB only (`0` rays) | `HybridViTEncoder` + JEPA EMA (`tau=0.99`) + VICReg + detached critic + 3-group grad clip | **8/8 (100%) Fin** on `grand_prix` (`15.1 s`); temporal speed $R^2: 0.41 \to 0.73$; `100%` zero-shot win on `split_circuit` (`seed=3`) |
| **4. Vision + Side Rays** | `64×64` RGB + 6 flank rays (`LayerNorm(16)`) | Modality-aligned `side_encoder` (`0%` render cost, `2.65×` faster than 3-cam pano) + Colab L4 EGL fix (`179×` faster) | Cut Turn-1 `split_circuit` crashes **`5/10 → 0/10`** |
| **5. Shortcut Discovery** | RGB models tested on monochrome & symmetric walls | Stripped wall colors to track grey (`monochrome`) & painted outer walls red/white (`both_red_white`) | **All RGB models collapsed `95–100% → 0%` Fin** (`2–6%` prog) — proving wall-color shortcut learning |
| **6. Sobel + AuxGeom** | **`64×64` Sobel `[Gx, Gy, \|G\|]` only (`0` rays)** | Zero-centered gain-matched Sobel + 1 training-only linear head `nn.Linear(64, 24)` on `z_t` + KL rollback (`>0.020`) | **`95.0%` Fin (`17.48 s`) on monochrome walls**, **`100%` Fin / `0%` Crash on unseen `oval`**, **`12/12` (100%) zero-shot 4-car wins**, `±90°` blind-spot wall $R^2 = 0.66\text{–}0.81$ |

---

## Stage 6 (Latest): Color-Invariant Sobel + Minimal Linear Geometry Head (`experiments/vision_aux_geom/`)

### Architecture Flowchart (Sobel + HybridViT + GTrXL + JEPA + Linear `aux_geom_head`)

```mermaid
flowchart TD
    ENV["MuJoCo N-Car Race Arena (action_repeat=2, dt=0.10s)"]
    CAM["Per-Car F1 T-Cam Egocentric RGB Frame I_t (3 x 64 x 64, [0,1])"]
    SOBEL["Zero-Centered GPU Sobel Frontend (0 trainable params)\nGrayscale -> replicate pad -> [Gx*18, Gy*9, (|G|-0.024)*9] in [-3, +3]"]

    subgraph VIT_ONLINE["Online HybridViTEncoder (~110k params)"]
        STEM["2-Layer Stride-2 Conv2d Stem (ChannelLN + GELU + AdaptiveAvgPool -> 8x8 Grid)"]
        PATCH["64 Spatial Patch Tokens + Learnable [CLS] + 2D PosEmbed (65 x 64)"]
        VIT_BLK["2-Layer Pre-LN Vision Transformer (d=64, 4 Heads, GELU MLP)"]
        POOL["[CLS] Token Projection + LayerNorm -> Visual Embedding e_t (R^64)"]
        STEM --> PATCH --> VIT_BLK --> POOL
    end

    subgraph TEMPORAL["GTrXL Temporal Belief Backbone (K=16 Rolling Context)"]
        TOK["Compose Token tau_t = [e_t (64), a_{t-1} (2), r_{t-1} (1)] + PosEmbed"]
        MASK["Causal + Episode/DNF Boundary Attention Mask"]
        GTRXL["2-Layer GRU-Gated Pre-LN Causal Transformer (d=64, 4 Heads, gate_bias=0.5)"]
        ZOUT["Final LayerNorm -> Temporal Latent Belief z_t (R^64)"]
        TOK --> GTRXL
        MASK --> GTRXL
        GTRXL --> ZOUT
    end

    subgraph EVAL_HEAD["Inference Head (Train + Eval, ZERO Raycasts)"]
        ACTOR["Actor Head (Linear 64->2, gain=0.10, tanh mean, log_std in [-2.5, 0.0])"]
        ACT["Continuous Action a_t = (throttle/brake, steer) -> Back to MuJoCo"]
        ACTOR --> ACT
    end

    subgraph TRAIN_ONLY["Training-Only Heads (Dropped Automatically at Eval)"]
        DET["Stop-Gradient: z_t.detach()"]
        CRITIC["Critic Head (Linear 64->1, Clipped SmoothL1 on r/20)"]
        GEOM["Minimal Linear Geometry Head: nn.Linear(64, 24)\nMSE (w=0.20, side 2x) -> [21 rays, v, w, nearest_wall]"]
        EMA["Frozen EMA Target ViT (tau=0.99) on Sobel(I_{t+1})"]
        JEPA["JEPA Predictor MLP f_psi(z_t, a_t.detach) + Cosine (0.15) + VICReg (0.10)"]
        DET --> CRITIC
        EMA --> JEPA
    end

    GUARD["3-Group Grad Clip (0.5) + Strict Per-MB KL Stop (0.010) + Pre-Step Rollback (>0.020) + Cosine LR"]

    ENV --> CAM --> SOBEL --> STEM
    POOL --> TOK
    ZOUT --> ACTOR
    ZOUT --> DET
    ZOUT -.-> GEOM
    ZOUT -.-> JEPA
    ACT -.-> ENV
    ACTOR --> GUARD
    CRITIC --> GUARD
    GEOM --> GUARD
    JEPA --> GUARD
```

### Visual Demos — Color & Sobel Attention + 5-Panel Broadcasts (`ZERO Raycasts at Eval`)

| Scenario (`best_race_model.pt`, iter 364) | 8-Panel Color & Sobel Attention GIF | 5-Panel Broadcast GIF | Verified Benchmark |
|---|---|---|---|
| **`grand_prix` (`monochrome` grey walls)** | [sobel_auxgeom_monochrome_attn.gif](assets/sobel_auxgeom_monochrome_attn.gif) | [sobel_auxgeom_monochrome_broadcast.gif](assets/sobel_auxgeom_monochrome_broadcast.gif) | **95.0% Fin**, `12.5%` Crash, **`17.48 s`** *(all RGB = `0%`!)* |
| **`grand_prix` (`original`)** | [sobel_auxgeom_grand_prix_attn.gif](assets/sobel_auxgeom_grand_prix_attn.gif) | [sobel_auxgeom_grand_prix_broadcast.gif](assets/sobel_auxgeom_grand_prix_broadcast.gif) | **95.0% Fin**, `7.5%` Crash, `17.49 s` |
| **Unseen OOD `oval` (2c / 4c)** | [sobel_auxgeom_oval_ood_attn.gif](assets/sobel_auxgeom_oval_ood_attn.gif) | [sobel_auxgeom_oval_ood_broadcast.gif](assets/sobel_auxgeom_oval_ood_broadcast.gif) | **100.0% Fin (20/20 & 12/12)**, **`0.0%` Crash**, `16.11 s` |
| **Zero-Shot 4 Cars (`grand_prix`)** | [sobel_auxgeom_4cars_grand_prix_attn.gif](assets/sobel_auxgeom_4cars_grand_prix_attn.gif) | *(All 4 cars Sobel+Attn + Pack Top-Down)* | **12/12 (100%) wins**, `4/4` alive on `seed=10` (`17.9 s`) |

**Monochrome Grey Walls (`grand_prix`, `95.0%` Fin — `Raw | Color+Attn | Sobel | Sobel+Attn` + 5-Panel Broadcast):**

![Sobel Monochrome 8-Panel Attention](assets/sobel_auxgeom_monochrome_attn.gif)
![Sobel Monochrome 5-Panel Broadcast](assets/sobel_auxgeom_monochrome_broadcast.gif)

**In-Distribution `grand_prix` & Zero-Shot Unseen `oval` (`100%` Fin / `0%` Crash):**

![Sobel grand_prix 8-Panel Attention](assets/sobel_auxgeom_grand_prix_attn.gif)
![Sobel OOD oval 5-Panel Broadcast](assets/sobel_auxgeom_oval_ood_broadcast.gif)

### 20-Seed Fixed-Seed & Wall-Color OOD Benchmark (`ZERO Raycasts`)

| Track & Wall Condition | Cars | Seeds | Fin% | Crash% | Mean Prog% | Win Lap | Return |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`grand_prix` (`original`)** | 2 | 20 | **95.0%** | **7.5%** | **91.3%** | **17.49 s** | +243.64 |
| **`grand_prix` (`monochrome` — zero wall colors)** | 2 | 20 | **95.0%** | **12.5%** | **89.7%** | **17.48 s** | +233.93 |
| **Unseen OOD `oval`** | 2 | 20 | **100.0%** | **0.0%** | **93.9%** | **16.11 s** | +244.01 |
| **Zero-Shot 4 Cars (`grand_prix` & unseen `oval`)** | 4 | 12 each | **100.0% (24/24)** | 20.8% | **84.2%** | **14.0–16.4 s** | — |
| **Unseen OOD `mega_circuit` (200 m)** | 2 | 20 | 0.0% | 47.5% | **67.3%** | n/a | +289.09 |
| **Unseen OOD `split_circuit` (280 m)** | 2 | 20 | 0.0% | 92.5% | **39.3%** | n/a | +175.52 |
| **`grand_prix` (`both_red_white` zebra stripes on outer wall)** | 2 | 20 | 0.0% | 55.0% | -0.6% | n/a | -75.98 |

> **Why `monochrome = 95%` while `both_red_white = 0%`:** Sobel eliminates 100% of RGB **hue** shortcuts (so uniform monochrome grey walls work identically to colored walls, `17.48 s` vs `17.49 s`). However, red/white inner curbs have huge **luminance** jumps (`ΔY = 0.51`) vs. smooth dark-slate outer walls (`ΔY = 0.12`), so painting zebra curbs onto the outer wall creates strong vertical `Gx` stripe texture on the right side that Sobel only ever saw on the left—a clean second-order texture shortcut fixable via wall-texture randomization.

### Blind-Spot Temporal Linear Probes (`N = 2,000` active steps, Direct `aux_geom_head` MSE = `0.0296`)

Because a square `64×64` camera (`fovy = 70°`) only spans **`±35°` horizontally**, the `±60°` and `±90°` flank walls are **physically outside the single-frame FOV**—yet GTrXL temporal belief `z_t` decodes them linearly at **`R² = 0.66–0.81`**:

| Probed Physical Quantity | Direct `aux_geom` $R^2$ | Refit `z_t` Probe $R^2$ | Refit `e_t` Probe $R^2$ | **Temporal Gain (`z_t - e_t`)** |
|---|---:|---:|---:|---:|
| **`ray_left (+60°)`** *(outside `±35°` FOV)* | +0.385 | **`+0.807`** | +0.642 | **`+0.165`** |
| **`side_left (+90°)`** *(blind spot beside car)* | **`+0.547`** | **`+0.778`** | +0.668 | **`+0.110`** |
| **`side_right (-90°)`** *(blind spot beside car)* | **`+0.482`** | **`+0.660`** | +0.538 | **`+0.122`** |
| **Linear Speed `v` (m/s)** | +0.014 | **`+0.589`** | +0.423 | **`+0.166`** |
| **Yaw Rate `w` (rad/s)** | +0.294 | **`+0.482`** | +0.141 | **`+0.341 (3.4×)`** |

![Sobel 3-Row Attention Grid (Raw RGB | Sobel Input | ViT Attention)](assets/sobel_auxgeom_attention_grid.png)
![Sobel Linear Probes (e_t vs z_t)](assets/sobel_auxgeom_probes.png)

---

## Stages 3–5: Earlier Vision Milestones (RGB JEPA, Vision + Side Rays & Color Shortcut Ablation)

### Stage 3 (RGB Pure CV `jepa_v3`) & Stage 4 (Vision + 6 Side Rays)
* **Pure RGB CV (`jepa_v3`, iter 625):** `8/8` (100%) deterministic finishes on `grand_prix` (`15.1 s` winning laps with live overtaking), `e_t → z_t` temporal speed $R^2: 0.414 \to 0.730$, nearest-wall $R^2: 0.237 \to 0.547$, and a **`100%` zero-shot win on unseen `split_circuit` (`seed=3`, `50.4 s`, `2/2` alive)**.
* **Vision + 6 Side Blind-Spot Rays (`--vision-side-rays`):** Encodes 6 flank rays (`±75/90/105°`) via a modality-aligned `side_encoder` (`2s-1 → MLP → LayerNorm(16)`) at `0%` extra render cost (`2.65×` faster than 3-cam panorama), cutting Turn-1 crashes on unseen `split_circuit` from `5/10 → 0/10`.
* **Stage 5 Wall-Color Ablation (Motivation for Sobel):** Stripping wall colors to monochrome grey or painting outer walls red/white dropped **every RGB model** (`PureCV_jepa_v3` & `Vision+SideRays`) from **`95–100% → 0%` Fin** (`2.0–6.3%` prog, steering hard right `-0.70 to -0.83`), proving RGB models cheated on curb hues.

**Pure RGB CV (`jepa_v3`) — Zero-Shot `split_circuit` Win (`seed=3`) & `grand_prix` P2 Rival Tracking:**

![Pure CV 4-Panel split_circuit Zero-Shot Win](assets/split_circuit_vision_pure_cv_4panel.gif)
![grand_prix P2 Rival Tracking Raw vs ViT Attention](assets/vision_ego_attention_p2.gif)

* **Additional Stage 3–4 Clips:** [P1 `grand_prix` RGB Attention](assets/vision_ego_attention.gif) · [Vision + Side Rays `split_circuit` 4-Panel](assets/split_circuit_vision_sideray_4panel.gif) · [Vision + Side Rays P2](assets/vision_sideray_attention_p2.gif) · [OOD `oval` RGB Attention](assets/ood_oval_attention.gif)

![Phase 3 Pixels-Only RGB JEPA 8-Panel Training Dashboard](plots_race_grand_prix_2cars_vision_jepa_v3/race_training_curves.png)

---

## Stages 1 & 2: Raycast POMDP Navigation & Multi-Car Competitive Self-Play

* **Phase 1 (Single-Car Obstacle Arena, `obs_dim = 18`):** 15 noisy forward rays (`±60°`, `15 m`) + egocentric goal distance/bearing with velocity, slip, and pose hidden → **100% goal success**.
* **Phase 2 ($N$-Car Racing, `obs_dim = 48`, invariant to $N$):** All $N$ cars share **one GTrXL policy $\theta$** (`170k` params) with strictly separated per-car `K=16` temporal memory windows (`[N_agents, 16, 51]`) and individual per-car GAE advantages.
* **`mega_v2_4cars` Results (1,200 iters):** **`97.5–100%` clean finishes**, `5%` DNF rate, `+451` return, `36–39 s` laps, and **16/16 (100%) zero-shot clean wins on unseen `split_circuit`** (`280.4 m` dual-fork circuit).

**4-Car Pure Raycast Zero-Shot on `split_circuit` (Top-Down 21-Beam Raycasts + All 4 Onboard T-Cams, 3-Car Photo Finish):**

![4-Car Pure Raycast split_circuit](assets/split_circuit_raycast_4cars_cams.gif)

### Phase 2 Raycast Zero-Shot Generalization Benchmarks

| Policy → Zero-Shot Test Scenario | Clean Win % | Cars Alive % | Mean Progress | Winning Lap | Avg Lead Changes |
|---|---:|---:|---:|---:|---:|
| **`mega_v2`** (trained: 4c `mega_circuit`) — Baseline | **100%** | 75% | 79.5% | 36.3 s | 3.5 |
| **`mega_v2`** → Unseen car counts: **2 cars / 6 cars** | **100% / 100%** | **100% / 89%** | 93.9% / 86.6% | 37.2 s / 36.0 s | 1.5 / 3.0 |
| **`mega_v2`** → Unseen speed **`7.2 m/s`** / slippery **`grip=0.65`** | **100% / 100%** | 100% / 54% | 97.7% / 61.6% | **32.3 s** / 44.6 s | 2.8 / 3.8 |
| **`mega_v2`** → Unseen **`split_circuit`** (4c, 16 seeds) | **100% (16/16)** | 44% (up to 75%) | 76.2% | **47.6 s** | 3.6 |
| **`race_torque`** (trained: 2c `grand_prix`) → **4c `mega_circuit`** | **100%** | **83%** | 78.9% | **35.6 s** | 2.2 |

![Phase 2 4-Car Mega Circuit 6-Panel Dashboard](plots_race_mega_v2_4cars/race_training_curves.png)
*Additional Phase 2 assets: [4-Car `mega_circuit` Broadcast GIF Preview](assets/demo_preview.gif) · [`split_circuit` Blueprint](assets/split_circuit_map.png)*

---

## POMDP Formulation, Vehicle Physics & Circuit Presets

* **True Underlying State $s_t$ (Hidden from Agent):** Full MuJoCo `qpos` (`13×N`) & `qvel` (`12×N`) — global `(x, y)`, forward speed, lateral slip, yaw rate, steering angles, wheel spin, and randomized per-car top speed.
* **Torque Drive Physics:** Rear-wheel `<motor gear="6.5"/>` + quadratic aero drag ($F_{\text{drag}} = -c_d |v| v$). Each race samples per-car top speeds $\sim \text{clip}(\mathcal{N}(5.5, 0.75), 3.2, 7.8)\text{ m/s}$ so trailing cars get genuine overtaking pace. Independent car DNF (`continue_on_crash=True`) masks post-crash steps (`active_mask=0`) while surviving cars finish.
* **Circuits (`pomdp_car_mujoco/race_assets.py`):**
  * **`grand_prix`** (`82.5 m`, `5.0 m` wide): Technical fast lane + sharp S-bend chicane.
  * **`oval`** (`~74 m`, `5.2 m` wide): High-speed OOD generalization test track.
  * **`mega_circuit`** (`199.8 m`, `7.6 m` wide): 60 m & 50 m overtaking straights, sweeping hairpin, West S-bend.
  * **`split_circuit`** (`280.4 m`, `4.2–13.4 m` wide): Variable-width chicanes + two symmetric split-island forks for dual-lane overtaking.

---

## Engineering Log: Failures Diagnosed & Resolved

| Failure Observed | Root Cause | Fix Applied |
|---|---|---|
| **RGB wall-color shortcut (`100% → 0%` on monochrome walls)** | Raw RGB ViT memorized red/white inner curbs vs. dark-slate outer walls | Zero-centered, gain-matched 3-ch Sobel `[Gx*18, Gy*9, (\|G\|-0.024)*9]` + linear `aux_geom_head(64→24)` → **`95.0%` Fin (`17.48 s`) on monochrome**, **`100%` Fin on unseen `oval` & 4-car races** |
| **Mid-training KL spikes scrambling policy & `aux_geom`** | Skipping minibatch `k` on `kl > 0.010` left an oversized step from minibatch `k-1` committed | Lowered LR (`2.5e-5 → 5e-6`, cosine from iter 80) + pre-step weight snapshot rollback whenever `mb_kl > 0.020` |
| **JEPA embedding collapse (`e_t_std → 0.007`)** | Plain MSE next-latent loss collapsed to a constant vector | Frozen EMA `target_vit` (`tau=0.99`) + masked cosine loss (`0.15`) + VICReg variance hinge (`0.10`, target `0.25`) → `e_t_std ≈ 0.45` |
| **GTrXL gradient starvation (`G0/G1 ≈ 0.003`)** | `--detach-critic` + `actor_gain=0.01` + `gate_bias=2.0` + single global grad clip | `actor_init_gain=0.10`, `gate_bias=0.5`, and **3 independent grad-clip groups (`ViT \| GTrXL+Actor \| Critic`)** → `36–47×` stronger GTrXL grads |
| **Colab L4 stuck at `9 FPS` (`5,238 ms` / 40 frames)** | Missing `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` caused Mesa CPU fallback + separate EGL contexts per env | Auto-wrote `10_nvidia.json` + shared **1 `mujoco.Renderer`** across `VectorRaceEnv` → **`179×` faster rendering** (`29.3 ms` / 40 frames, `~285 FPS`) |
| **Onboard camera near-clipping (`< 2.6 m` invisible)** | MuJoCo scales `znear` by `stat.extent` (`~52 m`) | Set `znear="0.002"` (`~0.10 m`), raised F1 T-cam to `z=0.52` pitched `14°` down |

### Open Research Directions
1. **Wall-texture randomization for Sobel:** Randomizing alternating stripe contrast on both walls during training will remove the remaining luminance-stripe asymmetry (`both_red_white = 0%`).
2. **Multi-track Sobel training (`grand_prix` + `split_circuit`):** Currently trained only on `82.5 m` `grand_prix`, Sobel reaches `67.3%` on `mega_circuit` and `39.3%` on `split_circuit`; mixing `split_circuit` into training should bring `split_circuit` finishes to `90%+` with zero raycasts.

---

## Repository Structure

```text
.
├── req.txt / .gitignore                              # Pinned Python 3.11 deps & git hygiene (*.mp4, .venv ignored)
├── colab_train.ipynb                                 # Colab Pro L4 GPU trainer for pomdp_car_mujoco
├── experiments/
│   ├── vision_aux_geom/                              # Stage 6: Zero-Centered Sobel + Linear Geometry Head (24d, 0 rays @ eval)
│   │   ├── model_aux_geom.py                         # AuxGeomGTrXLActorCritic (GPU Sobel [Gx,Gy,|G|] + nn.Linear(64,24))
│   │   ├── buffer_aux_geom.py                        # AuxGeomVisionRolloutBuffer (privileged [rays, v, w, nearest_wall])
│   │   ├── train.py                                  # PPO + JEPA + aux_geom trainer (KL rollback + cosine LR decay)
│   │   ├── eval_fixed_seeds.py                       # 0-raycast fixed-seed eval, Sobel-aware probes & wall-color OOD tests
│   │   ├── eval_view.py                              # Interactive 3D mjpython viewer for Sobel models (--wall-scheme)
│   │   ├── record_assets.py                          # Records Color+Sobel Attention GIFs, 4-car GIFs & HD Broadcast MP4s
│   │   ├── colab_aux_geom.ipynb                      # Colab L4 GPU trainer & verifier for Sobel + AuxGeom
│   │   └── checkpoints_sobel_auxgeom24/              # Trained iter-364 Sobel model + 20-seed & probe eval_report
│   └── jepa_v3_more_cars/                            # Multi-car pure-CV launcher for split_circuit
├── pomdp_car_mujoco/
│   ├── vision.py / model.py / buffer.py              # HybridViTEncoder, GTrXLActorCritic, ContextWindow & Rollout Buffers
│   ├── race_assets.py / race_env.py                  # N-car MJCF, F1 T-cam, 4 circuits, shared-renderer EGL support
│   ├── train_race_ppo.py / eval_race_view.py         # Phase 2/3 PPO trainer & interactive viewer (--show-attention, --human-car)
│   ├── eval_vision_probes.py / record_demo.py        # Linear probes, attention GIFs & HD broadcast recorder
│   └── assets.py / env.py / train_ppo.py / eval_view.py  # Phase 1 single-car POMDP arena & shared checkpoint loader
├── assets/                                           # Compact GIFs & diagnostic PNGs embedded in README
├── checkpoints*/                                     # Saved best weights & training_history.json
└── plots*/                                           # 6-panel & 8-panel training dashboards
```

---

## Quickstart & Commands

### Setup
```bash
source .venv/bin/activate
# Or fresh install:
python3 -m venv .venv && source .venv/bin/activate && pip install -r req.txt
```
> **macOS Viewer Note:** Interactive 3D viewers require **`mjpython`** on macOS; headless training, probing, and recording use standard **`python`**.

### Stage 6 — Sobel + Linear Geometry Head (`experiments/vision_aux_geom/`)
```bash
# 1. Train Pure-Vision Sobel + JEPA + Linear aux_geom_head (24d, KL rollback + cosine LR)
python -m experiments.vision_aux_geom.train \
  --track grand_prix --num-cars 2 --num-races 4 \
  --iterations 400 --aux-geom-coef 0.2 --side-ray-weight 2.0 \
  --target-kl 0.010 --lr 2.5e-5 --lr-end 5e-6 --lr-decay-start 80 --device auto

# 2. Interactive 3D Viewer (original | monochrome | both_red_white, 2 or 4 cars, ZERO raycasts!)
.venv/bin/mjpython -m experiments.vision_aux_geom.eval_view \
  --checkpoint experiments/vision_aux_geom/checkpoints_sobel_auxgeom24/best_race_model.pt \
  --track grand_prix --wall-scheme monochrome --num-cars 4 --show-attention --allow-pause --episodes 5

# 3. Full 20-Seed Fixed-Seed Benchmark + Wall-Color OOD + Direct aux_geom & Ridge Probes
python -m experiments.vision_aux_geom.eval_fixed_seeds \
  --checkpoint experiments/vision_aux_geom/checkpoints_sobel_auxgeom24/best_race_model.pt \
  --tracks grand_prix split_circuit oval mega_circuit --num-seeds 20 --run-probes --wall-color-test

# 4. Record Color+Sobel Attention GIFs & 1280x720 HD Broadcast MP4s
python -m experiments.vision_aux_geom.record_assets \
  --checkpoint experiments/vision_aux_geom/checkpoints_sobel_auxgeom24/best_race_model.pt
```
*For Colab L4 GPU training (`~285 FPS`), open [`experiments/vision_aux_geom/colab_aux_geom.ipynb`](experiments/vision_aux_geom/colab_aux_geom.ipynb).*

### Stages 3–4 — RGB Vision (JEPA EMA & Side Rays)
```bash
# Train Pure RGB Vision + JEPA EMA
python -m pomdp_car_mujoco.train_race_ppo \
  --obs-mode vision --image-size 64 --action-repeat 2 \
  --track grand_prix --num-cars 2 --num-races 2 \
  --rollout-steps 128 --minibatch-chunks 16 --iterations 800 \
  --detach-critic --gate-bias 0.5 --aux-next-latent --aux-coef 0.15 \
  --var-reg-coef 0.10 --var-target 0.25 --lr 1e-4 --target-kl 0.015 --device mps

# Watch RGB Vision with AR Attention HUD or Drive Manually (--human-car 1)
.venv/bin/mjpython -m pomdp_car_mujoco.eval_race_view \
  --checkpoint checkpoints_race_grand_prix_2cars_vision_jepa_v3/best_race_model.pt \
  --track split_circuit --track-override --show-attention --allow-pause --steer-deadzone 0.06 --rays none
```

### Stages 1–2 — Pure Raycast Navigation & Multi-Car Racing
```bash
# Phase 2: Train 4-Car Raycast Racing on split_circuit / mega_circuit
python -m pomdp_car_mujoco.train_race_ppo \
  --track split_circuit --num-cars 4 --num-races 4 --iterations 1200 \
  --lr 5e-5 --reward-scale 0.05 --vf-coef 0.25 --log-std-min -2.5 --target-kl 0.01

# Phase 2: Watch 4-Car Raycast Racing Live
.venv/bin/mjpython -m pomdp_car_mujoco.eval_race_view \
  --checkpoint checkpoints_race_mega_v2_4cars/best_race_model.pt \
  --track split_circuit --track-override --num-cars 4 --episodes 5

# Phase 1: Single-Car POMDP Obstacle Arena
python -m pomdp_car_mujoco.train_ppo --iterations 300 --randomize-start --sensor-noise
.venv/bin/mjpython -m pomdp_car_mujoco.eval_view --checkpoint checkpoints/best_model.pt --episodes 5
```
