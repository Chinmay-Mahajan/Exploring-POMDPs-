# POMDP Autonomous Car Navigation & Multi-Agent Racing (MuJoCo + GTrXL Transformer-PPO)

A pure-PyTorch reinforcement learning project (zero black-box RL libraries) that trains 4-wheel rear-drive, front-steering cars in **MuJoCo** under **genuine partial observability (POMDP)** using a **GTrXL GRU-Gated Pre-LN Causal Transformer** trained end-to-end with **PPO + GAE**.

The project progresses across three phases:
* **Phase 1 — Single-Car POMDP Obstacle Navigation:** Navigating around static obstacles to a goal beacon using only noisy forward rangefinders and egocentric goal bearings (**100% goal success**).
* **Phase 2 — $N$-Car Competitive Self-Play Racing (Pure Raycast):** 2 to 6+ cars racing head-to-head on closed-loop circuits—including variable-width roads, tight chicanes, and equal-difficulty branching forks—using a **single shared GTrXL policy** with decentralized per-car execution (**97.5–100% clean finishes on `mega_circuit`, 16/16 (100%) zero-shot clean wins on unseen `split_circuit`**, and `4–7+` clean overtakes per race).
* **Phase 3 — Egocentric Vision Racing (Hybrid ViT + JEPA EMA + GTrXL):**
  * **Pure CV (`64×64` Front Camera Only, Zero Raycasts):** `HybridViTEncoder` → `GTrXL`, trained end-to-end with **JEPA EMA next-latent cosine supervision + VICReg variance regularization**, detached critic, and 3-group independent gradient clipping (**8/8 clean finishes on `grand_prix`**, `15.1 s` laps, temporal speed $R^2 = 0.73$, and a **100% zero-shot winning lap on unseen `split_circuit`**).
  * **Vision + 6 Side Blind-Spot Rays (`--vision-side-rays`):** Adds 6 noisy door-mounted ultrasonic distance rays (`±75°, ±90°, ±105°`, `4.0 m` cutoff) via a modality-aligned `side_encoder` (`LayerNorm(16)`) at **`0%` extra render cost (`2.65×` faster than 3-cam panorama)**, eliminating early Turn-1 crashes (`0/10` vs. `5/10` for pure CV on unseen `split_circuit`).

---

## Visual Demos

### 1. Zero-Shot `split_circuit` (280.4 m) — 5-Panel Broadcast MP4s & 4-Panel Attention GIFs

| Model / Sensor Suite | 1280×720 5-Panel HD MP4 (Top-Down + All Cars' FOV) | Full-Race Multi-Panel GIF | Result on Unseen `split_circuit` |
|---|---|---|---|
| **Pure Raycast (`mega_v2_4cars`, 4 cars)** | [split_circuit_raycast_4cars_cams.mp4](assets/split_circuit_raycast_4cars_cams.mp4) (`57 s`, `26 MB`) | [split_circuit_raycast_4cars_cams.gif](assets/split_circuit_raycast_4cars_cams.gif) | **16/16 (100%) clean wins**; `seed=0`: 3-car photo finish (`100% / 97.5% / 96.3%`, 4 overtakes) |
| **Pure CV Front Cam Only (`jepa_v3`, iter 625)** | [split_circuit_vision_pure_cv_broadcast.mp4](assets/split_circuit_vision_pure_cv_broadcast.mp4) (`52 s`, `17 MB`) | [split_circuit_vision_pure_cv_4panel.gif](assets/split_circuit_vision_pure_cv_4panel.gif) | `seed=3`: **100% zero-shot win (`50.4 s`, 2/2 alive)**; bimodal across seeds (`5/10` early Turn-1 crash) |
| **Vision + 6 Side Rays (Colab, iter 191)** | [split_circuit_vision_sideray_broadcast.mp4](assets/split_circuit_vision_sideray_broadcast.mp4) (`45 s`, `17 MB`) | [split_circuit_vision_sideray_4panel.gif](assets/split_circuit_vision_sideray_4panel.gif) | **`0/10` early Turn-1 crashes**; `9/10` reach `48.4%` with overtakes (still early in training) |

**4-Car Pure Raycast on `split_circuit` (Top-Down 21-Beam Raycasts + All 4 Onboard F1 T-Cams, 3-Car Photo Finish):**

![4-Car Pure Raycast split_circuit Top-Down + All 4 Onboard Cams](assets/split_circuit_raycast_4cars_cams.gif)

**Pure CV Front Cam Only (`jepa_v3`, iter 625) — 100% Zero-Shot Win on `split_circuit` (Both Cars Clean + ViT Attention):**

![Pure CV 4-Panel split_circuit Zero-Shot Win](assets/split_circuit_vision_pure_cv_4panel.gif)

**Vision + 6 Side Blind-Spot Rays (iter 191) — Both Cars Clean + ViT Attention on `split_circuit`:**

![Vision + 6 Side Rays 4-Panel split_circuit](assets/split_circuit_vision_sideray_4panel.gif)

### 2. `grand_prix` & OOD `oval` — Onboard Camera vs. ViT `[CLS]` Attention Overlays
* **P1 Winner (`RED`, `grand_prix` seed 13 — `15.1 s` win with live overtake):**
  ![Full-Lap Egocentric Camera vs ViT Attention Overlay — P1](assets/vision_ego_attention.gif)
* **P2 Trailing Car (`BLUE`, `grand_prix` seed 7 — `100%` bumper-to-bumper rival tracking, `99.1%` finish):**
  ![Full-Lap Egocentric Camera vs ViT Attention Overlay — P2 Trailing Car](assets/vision_ego_attention_p2.gif)
* **Additional Clips:** [Vision + Side Rays P2 (`grand_prix`)](assets/vision_sideray_attention_p2.gif) · [Zero-Shot OOD `oval` Attention](assets/ood_oval_attention.gif) · [Phase 2 4-Car `mega_circuit` HD Broadcast MP4 (21 s)](assets/demo_race.mp4) ([GIF Preview](assets/demo_preview.gif))

---

## Repository Structure

```text
.
├── .venv/                                            # Local Python 3.11 virtual environment
├── req.txt                                           # Pinned dependencies (MuJoCo, PyTorch, imageio-ffmpeg, etc.)
├── plan.md                                           # Original Phase 1 specification
├── README.md                                         # Complete documentation, results & engineering log
├── colab_train.ipynb                                 # Ready-to-run Google Colab Pro L4/A100 GPU trainer (auto-EGL + Drive)
├── experiments/
│   └── jepa_v3_more_cars/
│       └── train.py                                  # Pure-CV front-cam-only 4–6 car split_circuit launcher (Mac & Colab)
├── assets/
│   ├── split_circuit_raycast_4cars_cams.{mp4,gif}    # 4-car pure-raycast split_circuit (top-down + all 4 onboard cams)
│   ├── split_circuit_vision_pure_cv_broadcast.mp4    # 1280x720 5-panel Pure CV zero-shot win on split_circuit
│   ├── split_circuit_vision_pure_cv_4panel.gif       # 2x2 both-cars clean + ViT attention GIF (Pure CV on split_circuit)
│   ├── split_circuit_vision_sideray_broadcast.mp4    # 1280x720 5-panel Vision + 6 Side Rays on split_circuit
│   ├── split_circuit_vision_sideray_4panel.gif       # 2x2 both-cars clean + ViT attention GIF (Vision + Side Rays)
│   ├── vision_ego_attention.gif                      # grand_prix P1 winner raw vs ViT attention
│   ├── vision_ego_attention_p2.gif                   # grand_prix P2 bumper-to-bumper rival tracking raw vs ViT attention
│   ├── vision_sideray_attention_p2.gif               # grand_prix P2 Vision + 6 Side Rays attention
│   ├── ood_oval_attention.gif                        # Zero-shot OOD oval attention GIF
│   ├── demo_race.mp4 / demo_preview.gif              # Phase 2 4-car mega_circuit broadcast demo
│   └── split_circuit_map.png                         # Top-down blueprint of split_circuit
├── pomdp_car_mujoco/
│   ├── __init__.py
│   ├── vision.py                                     # HybridViTEncoder (Conv stem -> 8x8 or 8x16 pano -> 2-layer Pre-LN ViT)
│   ├── model.py                                      # GTrXLActorCritic (raycast/vision + side_encoder + EMA target_vit + JEPA)
│   ├── buffer.py                                     # ContextWindowBuffer + SequenceRolloutBuffer + VisionSequenceRolloutBuffer
│   ├── assets.py / env.py / train_ppo.py             # Phase 1 single-car POMDP obstacle arena
│   ├── eval_view.py / plot_attention.py              # Phase 1 viewer, shared _load_policy (excludes train-only aux) & plots
│   ├── race_assets.py                                # N-car MJCF, F1 T-cam, left/right pano cams, 4 closed-loop circuits
│   ├── race_env.py                                   # N-car POMDP env (raycast, 64x64 vision, 64x128 pano, + shared EGL renderer)
│   ├── train_race_ppo.py                             # Shared-policy PPO trainer (3-group clip, JEPA EMA, VICReg, 8-panel plots)
│   ├── eval_race_view.py                             # Interactive mjpython viewer (--show-attention, --allow-pause, --human-car, --steer-deadzone)
│   ├── eval_vision_probes.py                         # Linear probes, single/dual-car attention GIFs, & 5-panel 1280x720 MP4s
│   └── record_demo.py                                # Headless HD MP4 & GIF recorder (--showcase & --four-car-cams)
├── checkpoints*/                                     # Saved best / latest / periodic .pt weights & training_history.json
└── plots*/                                           # Reward curves & 6/8-panel training dashboards
```

---

## Full Architecture Flowchart (Vision JEPA + Hybrid ViT + GTrXL-PPO)

```mermaid
flowchart TD
    ENV["MuJoCo N-Car Race Arena (action_repeat=2, dt=0.10s)"]
    CAM["Per-Car F1 T-Cam Egocentric RGB Frame I_t (3 x 64 x 64, [0,1])"]
    CAM_NEXT["Next-Step RGB Frame I_{t+1} (Training Only)"]

    subgraph VIT_ONLINE["Online HybridViTEncoder (~110k params)"]
        STEM["2-Layer Stride-2 Conv2d Stem (ChannelLN + GELU + AdaptiveAvgPool -> 8x8 Grid)"]
        PATCH["64 Spatial Patch Tokens + Learnable [CLS] + 2D PosEmbed (65 x 64)"]
        VIT_BLK["2-Layer Pre-LN Vision Transformer (d=64, 4 Heads, GELU MLP)"]
        POOL["[CLS] Token Projection + LayerNorm -> Visual Embedding e_t (R^64)"]
        STEM --> PATCH --> VIT_BLK --> POOL
    end

    subgraph TEMPORAL["GTrXL Temporal Belief Backbone (K=16 Rolling Context)"]
        SIDE["Optional Side Radar Encoder (--vision-side-rays): 6 Flank Rays -> 2s-1 -> MLP -> LN(16)"]
        TOK["Compose Token tau_t = [e_t (64), opt e_side (16), a_{t-1} (2), r_{t-1} (1)] + PosEmbed"]
        MASK["Causal + Episode/DNF Boundary Attention Mask"]
        GTRXL["2-Layer GRU-Gated Pre-LN Causal Transformer (d=64, 4 Heads, gate_bias=0.5)"]
        ZOUT["Final LayerNorm -> Temporal Latent Belief z_t (R^64)"]
        SIDE -.-> TOK
        TOK --> GTRXL
        MASK --> GTRXL
        GTRXL --> ZOUT
    end

    subgraph HEADS["Policy & Detached Value Heads"]
        ACTOR["Actor Head (Linear 64->2, init gain=0.10, tanh mean, log_std in [-2.5, 0.0])"]
        ACT["Continuous Action a_t = (throttle/brake, steer) -> Back to MuJoCo"]
        DET["Stop-Gradient: z_t.detach() (--detach-critic)"]
        CRITIC["Critic Head (Linear 64->1, Clipped SmoothL1 on r/20, vf_coef=0.25)"]
        ACTOR --> ACT
        DET --> CRITIC
    end

    subgraph JEPA["JEPA Self-Supervised Auxiliary Branch (Training Only, Excluded at Eval)"]
        EMA["Frozen EMA Target ViT (tau=0.99, updated after optimizer.step)"]
        PRED["Predictor MLP f_psi([z_t, a_t.detach()]) -> LayerNorm + GELU -> pred_e_{t+1}"]
        COS["Masked Cosine Loss: 0.15 * (1 - cos(pred_e_{t+1}, target_e_{t+1}))"]
        VIC["VICReg Variance Hinge: 0.10 * ReLU(0.25 - per_dim_std(e_t))"]
        EMA --> COS
        PRED --> COS
    end

    CLIP["3-Group Independent Grad Clip (max_norm=0.5 each): ViT | GTrXL+Actor | Critic + Per-Minibatch KL Guard (0.015)"]

    ENV --> CAM --> STEM
    ENV -.-> CAM_NEXT -.-> EMA
    POOL --> TOK
    POOL -.-> VIC
    ZOUT --> ACTOR
    ZOUT --> DET
    ZOUT -.-> PRED
    ACT -.-> ENV
    ACTOR --> CLIP
    CRITIC --> CLIP
    COS --> CLIP
    VIC --> CLIP
    CLIP -.->|"EMA tau=0.99"| EMA
```

### Architecture Specifications — `pomdp_car_mujoco/vision.py` & `pomdp_car_mujoco/model.py`

* **Token Construction:**
  $$\tau_t^{(i)} = \big[\, o_t^{(i)} \text{ or } e_t^{(i)},\; (\text{optional } e_{\text{side}}^{(i)}),\; a_{t-1}^{(i)},\; r_{t-1}^{(i)} \,\big]$$
  * Phase 1 (raycast): `18 + 2 + 1 = 21` dims
  * Phase 2 (raycast): `48 + 2 + 1 = 51` dims (invariant to $N$)
  * Phase 3A (pure vision): `64 + 2 + 1 = 67` dims (`HybridViTEncoder` `e_t ∈ R^64`, `LayerNorm` $\mu=0,\sigma=1$)
  * Phase 3B (`--vision-side-rays`): `64 + 16 + 2 + 1 = 83` dims entering `token_embed` (`6` noisy flank distances centered `2s - 1` → `Linear(6→16) → GELU → Linear(16→16) → LayerNorm(16)` so `e_side` matches `e_t`'s exact $\mu=0,\sigma=1$ scale!)
  * Optional `--vision-pano`: `64×128` `[Left | Front | Right]` `198°` stitched RGB with `8×16 = 128` ViT patches.
* **Context Window:** Rolling **`K = 16`** timesteps (`0.8 s` at 20 Hz raycast; `1.6 s` at 10 Hz vision with `action_repeat = 2`).
* **Backbone Parameters:**
  * Raycast `GTrXLActorCritic`: **`170,181`** params (`L = 2`, `d_model = 64`, `n_heads = 4`, GRU gates `gate_bias = 0.5`).
  * Vision + 6 Side Rays `GTrXLActorCritic`: **`282,821` inference params** (`110,176` ViT + `165,504` GTrXL + `416` `side_encoder` + `6,725` embeds/heads), **`299,909` trainable**, **`410,085` total** including frozen EMA `target_vit` (`110k`) + JEPA predictor (`17k`), which are **automatically excluded during eval/inference** (`_load_policy` in `eval_view.py`).
* **3-Group Independent Gradient Clipping (`max_grad_norm = 0.5` each):** Clips `vision_encoder.*`, `GTrXL + Actor + SideEncoder + Aux`, and `critic.*` independently so large ViT or Critic gradients never shrink GTrXL/Actor updates.

### Decentralized Execution, Shared-Parameter Self-Play
In Phase 2, all $N$ cars share a **single network $\theta$**, yet their observations and 16-step memory windows are **strictly separated** across the batch dimension (`[N_agents, K=16, 51]`):
* Attention runs **over time only** (within each car's own 16-step history)—Car A never attends to Car B's internal state.
* PPO computes **individual per-car GAE advantages** $A_t^{(i)}$ (not a team sum). Passing cars receive positive advantage while overtaken/slower cars receive negative advantage from *different egocentric observations*, specializing the single policy into a role-conditioned racer that knows both how to overtake from behind and hold pace in front.

---

## True Environment State ($s_t$) vs. Agent Observation ($o_t$)

### Phase 1 — Single-Car Obstacle Arena (`obs_dim = 18`)

| Aspect | True State $s_t$ (MuJoCo `MjData`) | Agent Observation $o_t \in \mathbb{R}^{18}$ |
| :--- | :--- | :--- |
| **Chassis Pose** | 3D position $(x,y,z)$ + quaternion (`qpos[0:7]`) | **Hidden** |
| **Velocities & Slip** | Linear $(v_x,v_y,v_z)$ + angular $(\omega_x,\omega_y,\omega_z)$ (`qvel[0:6]`) | **Intentionally Hidden** |
| **Steering & Wheels** | Front steer hinge angles + 4 wheel spin angles & rates | **Intentionally Hidden** |
| **Surroundings** | Exact coordinates/sizes of walls & 3 box obstacles | **15 forward rays** (`±60°`, `15.0 m` cutoff, normalized `[0, 1]`) |
| **Goal** | World goal $(x_g, y_g)$ | Egocentric `clip(dist/30, 0, 1)`, `sin(bearing)`, `cos(bearing)` |

### Phase 2 — $N$-Car Competitive Racing (`obs_dim = 48`, invariant to $N$)

* **True State $s_t$:** Full `qpos` (`13 × N` dims) + `qvel` (`12 × N` dims) for all $N$ cars, per-car randomized `max_speed`, track geometry, and exact arc-length progress of every car.
* **Per-Car Observation $o_t^{(i)} \in \mathbb{R}^{48}$** (speed, lateral slip, yaw rate, steering angles, randomized top speed, global `(x, y)`, and rear blind zone are all **hidden**):

| Indices | Dims | Feature | Range / Noise | Purpose |
|---|---:|---|---|---|
| `[0 : 15]` | 15 | **Front rangefinders** | `[0, 1]` ($\div 8.0\text{ m}$), $+\,\mathcal{N}(0, 0.02)$ | `±60°` forward fan from front bumper (`8.0 m` cutoff) |
| `[15 : 21]` | 6 | **Side flank rangefinders** | `[0, 1]` ($\div 4.0\text{ m}$), $+\,\mathcal{N}(0, 0.02)$ | Door-mounted at `±75°, ±90°, ±105°` (`4.0 m` cutoff) for wheel-to-wheel awareness |
| `[21 : 42]` | 21 | **Per-ray `is_car` flags** | `{0.0, 1.0}` | `1.0` if that ray hit **any rival car**, `0.0` if wall/island/clear |
| `[42 : 44]` | 2 | **Near track lookahead** | `sin θ, cos θ`, $+\,\mathcal{N}(0, 0.015\text{ rad})$ | Branch-aware direction to centerline `+5.0 m` ahead |
| `[44 : 46]` | 2 | **Far track lookahead** | `sin θ, cos θ`, $+\,\mathcal{N}(0, 0.015\text{ rad})$ | Branch-aware direction to centerline `+11.5 m` ahead (corner anticipation) |
| `[46]` | 1 | **Relative race gap** | `[-1, 1]` ($\div 20\text{ m}$) | If leading (P1): lead over P2 (`> 0`). Else: gap behind P1 (`< 0`) |
| `[47]` | 1 | **Lap completion** | `[0, 1]` | `race_progress / target_race_dist` |

---

## Vehicle Physics & Circuit Presets

### Realistic Torque Drive (`--torque-control`, default)
* Rear-wheel `<motor gear="6.5" ctrlrange="-1 1"/>` torque actuators + quadratic aerodynamic drag ($F_{\text{drag}} = -c_d |v| v$) calibrated per car.
* Action `0` coasts on momentum, `< 0` actively brakes/reverses, and `> 0` accelerates realistically (`0 → 5.3 m/s` in `~2 s`).
* **Randomized Per-Car Speeds:** Every reset samples each car's top speed from $\text{clip}(\mathcal{N}(\mu=5.5,\ \sigma=0.75),\ 3.2,\ 7.8)\text{ m/s}$, creating genuine pace mismatches so trailing cars must actively overtake on straights.
* **Independent Car DNF (`continue_on_crash=True`):** If one car hits a wall or collides, only that car receives its crash penalty, terminates, and is parked off-track (`x < -160 m`). Surviving cars keep racing to the checkered flag; post-DNF steps carry `active_mask = 0.0` so they are excluded from GAE and PPO losses.

### Closed-Loop Circuits (`pomdp_car_mujoco/race_assets.py`)

| Track Preset | Lap Length | Road Width | Key Features |
|---|---:|---:|---|
| **`grand_prix`** | `82.5 m` | `5.0 m` | Tight technical circuit with South fast lane & sharp North S-bend chicane |
| **`oval`** | `~74 m` | `5.2 m` | High-speed gentle oval for warm-up and zero-shot testing |
| **`mega_circuit`** | `199.8 m` | `7.6 m` | 60 m South & 50 m North overtaking straights, sweeping East hairpin, West S-bend |
| **`split_circuit`** | `280.4 m` | `4.0 – 13.4 m` | **Variable-width complex:** 8.8 m South straight, **2 equal-difficulty symmetric twin-branch forks** (East & North amber islands, `4.06–4.09 m` twin lanes), and **two narrow `4.0 m` braking chicanes** |

![split_circuit Top-Down Blueprint](assets/split_circuit_map.png)

---

## Reward Model & PPO Stability Engineering

### Phase 2 Reward Hierarchy (Anti-Rage-Quit & Anti-Farming)
| Component | Raw Value | Purpose |
|---|---:|---|
| **1st-Place Finish Prize** | **`+150.0`** | Rewards winning the race cleanly |
| **Non-Winner Clean Finish** | **`-20.0`** | Mild finish penalty—strictly better than crashing so trailing cars never rage-quit |
| **Clean Overtake Bonus / Overtaken** | **`+15.0` / `-6.0`** | Immediate reward for pulling `> 1.2 m` ahead of a live rival (`2.4 m` hysteresis + `120`-step cooldown prevents ping-pong farming; live-only check prevents DNF-phantom overtakes) |
| **Lead Bonus / Trail Penalty** | **`+0.08` / `0.0`** | Continuous incentive to hold P1 with zero negative bleed on P2–PN |
| **Progress & Step Shaping** | `+2.5 × Δs − 0.02 − 0.005‖Δa‖²` | Smooth, fast forward progress (+ wall-only clearance `< 0.85 m` & stall `< 0.35 m/s` penalties) |
| **Car-to-Car Collision** | **`-80.0`** | Discourages ramming while allowing tight clean passes |
| **Wall / Island Crash (DNF)** | **`-150.0`** | Always the worst outcome |

### Key PPO Stability Fixes (`pomdp_car_mujoco/train_race_ppo.py`)
1. **Chunk-Aligned Baseline `log_probs` (`ref_logp`):** Recomputes `rollout_buf.log_probs` on the exact length-`K` training chunks at $\theta_{\text{old}}$ right before Epoch 0, eliminating phantom chunk-boundary positional KL spikes (`0.04–0.074`) so Epoch 0 Batch 0 starts at exact `KL = 0.0000`.
2. **Return Scaling (`--reward-scale 0.05` = $r / 20$):** Scales returns from `[-200, +450]` into `~[-10, +22]` (while keeping terminal/plot returns in raw units).
3. **Clipped SmoothL1 (Huber) Critic + `vf_coef = 0.25`:** Combines `SmoothL1Loss(beta=1.0)` with PPO value clipping (`--vf-clip-eps 0.5`) so surprise crash batches cannot hijack the shared GTrXL trunk.
4. **Gaussian `log_std` Floor (`[-2.5, 0.0]`):** Keeps $\sigma \ge 0.082$ and clamps `actor_log_std.data` in-place after each step so late-stage $\text{KL} \propto \Delta\mu^2 / \sigma^2$ cannot explode.
5. **Per-Minibatch `target_kl` Early Stopping (`0.010`):** Breaks immediately if `kl > 1.5 * target_kl` *before* `loss.backward()` / `optimizer.step()`, paired with linear LR annealing (`5e-5 → 5e-6`).
6. **Pre-Clip Transformer Block Gradient Diagnostics:** Logs and plots raw pre-clip L2 gradient norms flowing into **Block 0 (Layer 1)** and **Block 1 (Layer 2)** alongside PPO & Critic losses in a 6-panel dashboard.

---

## Training Results & Diagnostics

### Phase 3: Pixels-Only JEPA Vision Racing — 8-Panel Dashboard (`grand_prix`, 800 Iterations, Zero Raycasts)
Trained purely from `64×64` egocentric RGB frames with JEPA EMA (`tau = 0.99`), VICReg variance hinge (`e_t_std ≈ 0.40–0.75`), detached critic, `actor_gain = 0.10`, `gate_bias = 0.5`, and 3-group gradient clipping:
* **Evaluation (`latest_race_model.pt`):** **8/8 (100%) clean full-lap finishes, 16/16 cars alive**; **`best_race_model.pt`** hits **`15.1 s`** winning laps with clean overtaking.
* **Linear Probe Check (`eval_vision_probes.py`, 2,000 steps, chronological 80/20 split):** confirms the temporal GTrXL genuinely infers hidden physics from frame history:

| Probed Hidden State Quantity | Single-Frame ViT (`e_t`) $R^2$ | Temporal ViT + GTrXL (`z_t`) $R^2$ | **Temporal Gain** |
|---|---:|---:|---:|
| **True Car Forward Speed (m/s)** | `0.414` | **`0.730`** | **`+0.315`** |
| **Nearest Wall Distance (m)** | `0.237` | **`0.547`** | **`+0.310`** |

![Phase 3 Pixels-Only JEPA Vision 8-Panel Dashboard](plots_race_grand_prix_2cars_vision_jepa_v3/race_training_curves.png)

### Phase 2: Raycast 4-Car `mega_circuit` — 6-Panel Dashboard (1,200 Iterations)
Achieved **97.5–100% clean finish rate**, **5% car DNF rate**, **`+451` mean return**, **`36–39 s` laps**, and **rock-solid KL `< 0.0045`** with zero collapse across all 1,200 iterations:

![Phase 2 4-Car Mega Circuit 6-Panel Dashboard](plots_race_mega_v2_4cars/race_training_curves.png)

### Zero-Shot Generalization Benchmarks (6 Deterministic Races per Scenario, No Retraining)

| Policy Checkpoint → Zero-Shot Test Scenario | Clean Win % | Cars Alive % | Mean Progress | Winning Lap | Avg Lead Changes |
|---|---:|---:|---:|---:|---:|
| **`mega_v2`** (trained: `mega_circuit`, 4 cars) — Baseline | **100%** | 75% | 79.5% | 36.3 s | 3.5 |
| **`mega_v2`** → Unseen car count: **2 cars** (`mega_circuit`) | **100%** | **100%** | 93.9% | 37.2 s | 1.5 |
| **`mega_v2`** → Unseen car count: **6 cars** (`mega_circuit`) | **100%** | **89%** | 86.6% | 36.0 s | 3.0 |
| **`mega_v2`** → Unseen speed: **7.2 m/s** (`mega_circuit`, 4c) | **100%** | **100%** | 97.7% | **32.3 s** | 2.8 |
| **`mega_v2`** → Unseen physics: **grip = 0.65** (slippery, 4c) | **100%** | 54% | 61.6% | 44.6 s | 3.8 |
| **`mega_v2`** → Unseen track: **`oval`** (`5.2 m` wide, 4c) | **67%** | 58% | 82.1% | 15.4 s | 5.0 |
| **`mega_v2`** → Unseen track: **`grand_prix`** (`5.0 m` narrow chicane) | 0% | 17% | 60.1% | n/a | 4.0 |
| **`mega_v2`** (trained: `mega_circuit`, 4c raycast) → Unseen **`split_circuit`** (`4c`, 16 seeds) | **100% (16/16)** | 44% (up to 75%) | 76.2% | **47.6 s** | 3.6 |
| **`jepa_v3`** (trained: `grand_prix`, 2c **Pure CV**) → Unseen **`split_circuit`** (`2c`, 10 seeds) | 10% (`seed=3` **100% win**) | 35% | 42.3% | **50.4 s** | 0.5 |
| **`vision_sideray`** (Colab **iter 191**, 2c `grand_prix`) → Unseen **`split_circuit`** (`2c`, 10 seeds) | 0% (early ckpt) | 0% (stops at 48.4% hairpin) | 46.3% | n/a | 1.0 |
| **`race_torque`** (trained: 2c `grand_prix`) → **4c `mega_circuit`** | **100%** | **83%** | 78.9% | **35.6 s** | 2.2 |

**Takeaway:** Training on the harder, tighter `grand_prix` track transfers **100% zero-shot** to the 2.5× larger 4-car `mega_circuit`, `mega_v2` transfers **16/16 (100%) zero-shot** to the unseen multi-branch `split_circuit`, and pure `64×64` vision (`jepa_v3`) can already complete full `100%` zero-shot laps on `split_circuit` (`50.4 s`)—while adding 6 side blind-spot rays eliminates early Turn-1 vision crashes (`0/10` vs. `5/10`).

---

## Current Workings, Engineering Failures & Lessons Learned

### What Works Reliably Right Now
* **Pure Raycast (`mega_v2_4cars`):** `97.5–100%` clean finishes on `mega_circuit`, **`16/16` (100%) zero-shot wins** on unseen `split_circuit`, and zero-shot transfer across `2 → 6` cars, `7.2 m/s` speeds, and `0.65×` slippery grip.
* **Pure CV Vision (`jepa_v3`, zero raycasts):** `8/8` (100%) deterministic finishes on `grand_prix` (`15.1 s` laps with overtaking), genuine temporal physics inference (`Speed R²: 0.414 → 0.730`, `Wall R²: 0.237 → 0.547`), and clean `100%` zero-shot `split_circuit` laps (`seed=3`).
* **Fast Hybrid Vision (`--vision-side-rays`):** `2.65×` faster than 3-cam panorama (`115–121 FPS` Mac, `~275 FPS` Colab L4 GPU) with matched `LayerNorm` modality scaling (`e_t` & `e_side` both $\mu=0, \sigma=1$), eliminating early Turn-1 crashes on `split_circuit` (`0/10` early crashes by iter 191).
* **Colab Pro L4 GPU Pipeline (`colab_train.ipynb`):** Full hardware-accelerated EGL rendering (`0.73 ms/frame`, `1,365 render FPS`) + disconnect-safe Drive checkpointing & auto-resume.
* **Interactive 3D Diagnostics (`eval_race_view.py`):** Live 3D AR ViT attention projected inside the render camera (`--show-attention`), pause & single-step (`--allow-pause`), Arrow-key human driving vs. AI (`--human-car`), and steering jitter deadzone (`--steer-deadzone`).

### Resolved Engineering Failures (Root Cause → Fix)
| Failure Observed | Root Cause | Fix Applied |
|---|---|---|
| **JEPA embedding collapse (`e_t_std → 0.007`)** | Plain MSE next-latent loss found trivial constant embedding solution | Switched to frozen EMA `target_vit` (`tau=0.99`) + masked cosine loss (`0.15`) + VICReg variance hinge (`0.10`, target `0.25`) → `e_t_std ∈ [0.40, 0.75]` |
| **GTrXL gradient starvation (`G0/G1 ≈ 0.003`)** | `--detach-critic` + `actor_gain=0.01` + `gate_bias=2.0` + single global `clip_grad_norm_` let Critic/ViT squash GTrXL grads | Raised `actor_init_gain=0.10`, lowered `gate_bias=0.5`, and split into **3 independent grad-clip groups (`ViT \| GTrXL+Actor \| Critic`)** → `36–47×` healthier gradients |
| **Onboard camera near-clipping (`< 2.6 m` invisible)** | MuJoCo multiplies `znear` by `model.stat.extent` (`~52 m`); `znear=0.05` clipped everything near the bumper | Set `znear="0.002"` (`~0.10 m`), raised F1 T-cam to `z=0.52` pitched `14°` down, added gradient skybox |
| **3-cam panorama (`--vision-pano`) 2.6× slowdown** | `3×` MuJoCo renders/step + `3.9×` quadratic ViT attention (`129²/65²` tokens) dropped throughput `121 → 45 FPS` | Added fast `--vision-side-rays` + `side_encoder` (`LayerNorm(16)`) reusing already-computed side flank rays at `0%` render overhead |
| **Colab L4 stuck at `9 FPS` (`5,238 ms` / 40 frames)** | Colab lacked `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` (silently fell back to CPU Mesa `llvmpipe`) + `VectorRaceEnv` created `N` separate EGL contexts | Auto-wrote `10_nvidia.json` + shared **1 single `mujoco.Renderer`** across all parallel `VectorRaceEnv` arenas → **`179×` faster rendering** (`5,238 ms → 29.3 ms`) |
| **Side-ray scale mismatch (`150×` lower variance than `e_t`)** | Raw `[0, 1]` side rays ($\sigma \approx 0.25$, 6 dims) concatenated next to `LayerNorm(64)` `e_t` ($\sigma \approx 1.0$, 64 dims) | Added modality-aligned `side_encoder` (`2s-1 → Linear(6→16) → GELU → Linear(16→16) → LayerNorm(16)`) |

### Open Failure Modes & Next Experiments
1. **Unseen `split_circuit` bimodality (Pure CV `jepa_v3`):** Trained only on 82 m `grand_prix`, Pure CV crashes at Turn 1 on `5/10` seeds of `split_circuit` (when spawned facing the wider 8.8 m entry), even though it wins `100%` cleanly on `seed=3`.
2. **Early checkpoint hairpin clip (`vision_sideray` at iter 191):** Consistently reaches `48.4%` (`9/10` seeds) with zero Turn-1 crashes, but currently clips the sharp `48.4%` 90° hairpin—needs continued training to iter `600–1,000` (running on Colab) or `split_circuit` fine-tuning.
3. **Late-stage raycast regression on `split_circuit` (`latest_race_model.pt` iter 854):** Collapsed into reverse-stalling at spawn (`prog% ≈ -2%`), whereas `best_race_model.pt` (iter 299) remained healthy and `mega_v2_4cars/best_race_model.pt` dominated with **16/16** zero-shot wins.
4. **2-car → 4-car unseen rival colors in vision:** 2-car vision models (`RED` vs `BLUE`) have never seen **green** or **yellow** cars in their front camera. Use [`experiments/jepa_v3_more_cars/train.py`](experiments/jepa_v3_more_cars/train.py) to train (or `--warmstart-2car` fine-tune) 4–6 cars natively on `split_circuit`.

---

## Quickstart & Commands

### Setup
```bash
# Activate existing local virtual environment
source .venv/bin/activate

# (Or recreate from scratch)
python3 -m venv .venv && source .venv/bin/activate && pip install -r req.txt
```
> **macOS Viewer Note:** Interactive rendering (`eval_view.py`, `eval_race_view.py`) requires **`mjpython`** on macOS. Headless training (`train_ppo.py`, `train_race_ppo.py`) and offscreen video recording (`record_demo.py`) use standard **`python`**.

### Phase 3 — Pixels-Only Vision Racing (JEPA EMA + Hybrid ViT + GTrXL)
```bash
source .venv/bin/activate

# 1. Train pixels-only vision racer with JEPA EMA + VICReg + 3-group grad clip (zero raycasts)
python -m pomdp_car_mujoco.train_race_ppo \
  --obs-mode vision --image-size 64 --action-repeat 2 \
  --track grand_prix --num-cars 2 --num-races 2 \
  --rollout-steps 128 --minibatch-chunks 16 --iterations 800 \
  --detach-critic --gate-bias 0.5 \
  --aux-next-latent --aux-coef 0.15 --ema-tau 0.99 \
  --var-reg-coef 0.10 --var-target 0.25 \
  --lr 1e-4 --target-kl 0.015 --device mps \
  --save-dir checkpoints_race_grand_prix_2cars_vision_jepa_v3 \
  --plot-dir plots_race_grand_prix_2cars_vision_jepa_v3

# 2. Train Fast Vision + 6 Side Blind-Spot Rays (zero extra renders, 2.65x faster than 3-cam pano)
python -m pomdp_car_mujoco.train_race_ppo \
  --obs-mode vision --vision-side-rays --image-size 64 --action-repeat 2 \
  --track grand_prix --num-cars 2 --num-races 4 \
  --rollout-steps 256 --minibatch-chunks 16 --iterations 1000 \
  --detach-critic --gate-bias 0.5 \
  --aux-next-latent --aux-coef 0.15 --ema-tau 0.99 \
  --var-reg-coef 0.10 --var-target 0.25 \
  --lr 5e-5 --target-kl 0.015 --device auto

# 3. Train Pure-CV (front cam only) with 4+ cars on split_circuit (separate experiment dir)
python experiments/jepa_v3_more_cars/train.py --num-cars 4 --num-races 2
# (Or warm-start from 2-car jepa_v3: add --warmstart-2car --iterations 1400)

# 4. Interactive 3D Viewer with AR ViT Attention HUD, Pause/Single-Step, Human Control & Deadzone
#    Press ']' to cycle onboard cams (attention HUD auto-follows!), Space/P to pause, '.' to step 1 frame
mjpython -m pomdp_car_mujoco.eval_race_view \
  --checkpoint checkpoints_race_grand_prix_2cars_vision_jepa_v3/best_race_model.pt \
  --track split_circuit --track-override \
  --show-attention --allow-pause --steer-deadzone 0.06 --rays none --episodes 5

#    Race against the AI! Drive BLUE (car 1) with Arrow keys (Up/Down/Left/Right, X=coast)
mjpython -m pomdp_car_mujoco.eval_race_view \
  --checkpoint checkpoints_race_grand_prix_2cars_vision_jepa_v3/best_race_model.pt \
  --human-car 1 --show-attention --attention-car 0 --allow-pause --rays none --episodes 0

# 5. Run ViT [CLS] attention heatmaps, e_t vs. z_t linear probes, 4-panel GIF & 5-panel 1280x720 MP4
python -m pomdp_car_mujoco.eval_vision_probes \
  --checkpoint checkpoints_race_grand_prix_2cars_vision_jepa_v3/best_race_model.pt \
  --probe-steps 2000 --clip-steps 80 --deterministic --device mps

python -m pomdp_car_mujoco.eval_vision_probes \
  --checkpoint checkpoints_race_grand_prix_2cars_vision_jepa_v3/best_race_model.pt \
  --track split_circuit --seed 3 --broadcast-mp4 assets/split_circuit_vision_pure_cv_broadcast.mp4

# 6. Record 4-car Pure-Raycast Top-Down + All 4 Onboard Camera Feeds (MP4 + GIF)
python -m pomdp_car_mujoco.record_demo --four-car-cams \
  --checkpoint checkpoints_race_mega_v2_4cars/best_race_model.pt \
  --track split_circuit --seed 0 --stride 2 \
  --out assets/split_circuit_raycast_4cars_cams.mp4 \
  --gif assets/split_circuit_raycast_4cars_cams.gif
```

### Google Colab Pro (L4 / A100 GPU)
Open [`colab_train.ipynb`](colab_train.ipynb) in Google Colab (**Runtime → Change runtime type → L4 GPU**). It automatically configures `MUJOCO_GL=egl` + `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` (179× GPU rendering speedup), writes checkpoints/plots directly to Google Drive, and auto-resumes if a session disconnects.

### Phase 2 — Multi-Car Racing (Raycast: Train, View, Record)
```bash
source .venv/bin/activate

# 1. Headless 4-car training on mega_circuit (or split_circuit / grand_prix / oval)
python -m pomdp_car_mujoco.train_race_ppo \
  --track split_circuit \
  --num-cars 4 \
  --num-races 4 \
  --iterations 1200 \
  --overtake-bonus 15.0 \
  --overtaken-penalty 6.0 \
  --lr 5e-5 \
  --reward-scale 0.05 \
  --vf-coef 0.25 \
  --log-std-min -2.5 \
  --target-kl 0.01

# 2. Resume training cleanly from a checkpoint (with --reset-optimizer if changing reward scale)
python -m pomdp_car_mujoco.train_race_ppo \
  --resume checkpoints_race_mega_v2_4cars/best_race_model.pt \
  --reset-optimizer --iterations 1600 --lr 3e-5

# 3. Watch trained 4-car racing live in 3D MuJoCo (press R or Reset for fresh race)
mjpython -m pomdp_car_mujoco.eval_race_view \
  --checkpoint checkpoints_race_mega_v2_4cars/best_race_model.pt \
  --track mega_circuit --num-cars 4 --episodes 5

# 4. Test zero-shot generalization (e.g., 6 cars, slippery grip, or pursuit handicap)
mjpython -m pomdp_car_mujoco.eval_race_view \
  --checkpoint checkpoints_race_mega_v2_4cars/best_race_model.pt \
  --track mega_circuit --num-cars 6 --grip 0.7 --episodes 3

mjpython -m pomdp_car_mujoco.eval_race_view \
  --checkpoint checkpoints_race_torque/best_race_model.pt \
  --pursuit --episodes 3

# 5. Re-render the HD MP4 video demo & README GIF preview headlessly
python -m pomdp_car_mujoco.record_demo --showcase --seed 105 --split-seed 10
```

### Phase 1 — Single-Car POMDP Obstacle Navigation
```bash
source .venv/bin/activate

# Headless training
python -m pomdp_car_mujoco.train_ppo --iterations 300 --randomize-start --sensor-noise

# Live 3D evaluation with State vs. Observation telemetry
mjpython -m pomdp_car_mujoco.eval_view --checkpoint checkpoints/best_model.pt --episodes 5

# Causal self-attention heatmap & 2D trajectory plot
python -m pomdp_car_mujoco.plot_attention --checkpoint checkpoints/best_model.pt
```
