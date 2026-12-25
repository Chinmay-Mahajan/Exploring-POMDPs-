# POMDP Autonomous Car Navigation & Multi-Agent Racing (MuJoCo + GTrXL Transformer-PPO)

A pure-PyTorch reinforcement learning project (zero black-box RL libraries) that trains 4-wheel rear-drive, front-steering cars in **MuJoCo** under **genuine partial observability (POMDP)** using a **GTrXL GRU-Gated Pre-LN Causal Transformer** trained end-to-end with **PPO + GAE**.

The project progresses across two phases:
* **Phase 1 — Single-Car POMDP Obstacle Navigation:** Navigating around static obstacles to a goal beacon using only noisy forward rangefinders and egocentric goal bearings (**100% goal success**).
* **Phase 2 — $N$-Car Competitive Self-Play Racing:** 2 to 6+ cars racing head-to-head on closed-loop circuits—including variable-width roads, tight chicanes, and equal-difficulty branching forks—using a **single shared GTrXL policy** with decentralized per-car execution (**97.5–100% clean finishes, 5% DNF rate, and 7+ clean overtakes per race**).

---

## Video Demo

> **Full HD Demo (1280×720 MP4, 21 s):** [assets/demo_race.mp4](assets/demo_race.mp4) — 4-car shared-policy racing on `mega_circuit` with live 3D rangefinder laser rays (**magenta** = rival spotted, **red/yellow/green** = wall distance), live F1 leaderboard, randomized speeds, overtake banners, and a clean 4/4 checkered-flag finish.

![4-Car POMDP Racing Demo Preview](assets/demo_preview.gif)

---

## Repository Structure

```text
.
├── .venv/                                # Local Python 3.11 virtual environment
├── req.txt                               # Pinned dependencies (MuJoCo, PyTorch, imageio-ffmpeg, etc.)
├── plan.md                               # Original Phase 1 specification
├── README.md                             # Complete documentation & reference guide
├── assets/
│   ├── demo_race.mp4                     # Full HD (1280x720) showcase video demo
│   ├── demo_preview.gif                  # Compact animated preview embedded above
│   └── split_circuit_map.png             # Top-down blueprint of split_circuit
├── pomdp_car_mujoco/
│   ├── __init__.py
│   ├── model.py                          # GTrXL GRU-Gated Pre-LN Causal Transformer Actor-Critic (170k params)
│   ├── buffer.py                         # Rolling K-step ContextWindowBuffer + SequenceRolloutBuffer (masked GAE)
│   ├── assets.py                         # Phase 1 MJCF generator (car, walls, obstacles, goal, 15 rays)
│   ├── env.py                            # Phase 1 Gymnasium POMDP wrapper (MuJoCoCarPOMDP)
│   ├── train_ppo.py                      # Phase 1 headless parallel PPO trainer
│   ├── eval_view.py                      # Phase 1 macOS mjpython viewer + State vs. Obs telemetry
│   ├── plot_attention.py                 # Causal self-attention heatmap & 2D trajectory visualizer
│   ├── race_assets.py                    # Phase 2 N-car & closed-loop track generator (4 circuits + split islands)
│   ├── race_env.py                       # Phase 2 N-car POMDP wrapper (torque drive, noisy rays, DNF, overtakes)
│   ├── train_race_ppo.py                 # Phase 2 shared-policy self-play PPO trainer + 6-panel diagnostics
│   ├── eval_race_view.py                 # Phase 2 macOS mjpython N-car race viewer + dynamics/pursuit overrides
│   └── record_demo.py                    # Headless MuJoCo offscreen HD MP4 & GIF demo recorder
├── checkpoints*/                         # Saved best / latest / periodic .pt weights & training_history.json
└── plots*/                               # Reward curves & 6-panel training dashboards
```

---

## Model Architecture: GTrXL-Gated Pre-LN Causal Transformer

Implemented from scratch in `pomdp_car_mujoco/model.py` (`TransformerActorCritic`):

* **Token Construction:** At each step $t$, each agent builds a token combining its current partial observation with its own previous action and scaled reward:
  $$\tau_t^{(i)} = \big[\, o_t^{(i)},\; a_{t-1}^{(i)},\; r_{t-1}^{(i)} \,\big]$$
  * Phase 1 token dim: `18 + 2 + 1 = 21`
  * Phase 2 token dim: `48 + 2 + 1 = 51` (**invariant to number of cars $N$**, so the exact same weights drive 2, 4, or 6+ cars)
* **Context Window:** Rolling **`K = 16`** timesteps (`0.8 s` at `20 Hz` control rate).
* **Backbone (~170,181 parameters in Phase 2):**
  * Input linear projection (`51 → 64`) + learned positional embedding `[1, 16, 64]`.
  * **`L = 2` Pre-LN Causal Transformer Blocks** (`d_model = 64`, `n_heads = 4`, `d_ff = 256`) with **GTrXL GRU-style residual gates** (`gate_bias = 2.0`, initialized near identity so gradients flow smoothly from iteration 1).
  * **Causal + Episode-Boundary Attention Mask (`build_causal_episode_mask`)**: blocks future tokens (`j > i`) *and* strictly blocks attention across episode resets or post-DNF boundaries so prior races never leak into the current context.
  * Final `LayerNorm(64)`.
* **Actor & Critic Heads** (reading latest latent belief $z_t \in \mathbb{R}^{64}$):
  * **Actor:** `Linear(64 → 2)` + `tanh` mean for continuous `(throttle/brake, steering) ∈ [-1, 1]²`, with learnable state-independent `actor_log_std` clamped to **`[-2.5, 0.0]`** ($\sigma \ge e^{-2.5} \approx 0.082$) to prevent late-stage Gaussian collapse.
  * **Critic:** `Linear(64 → 1)` estimating scaled value $V_\theta(z_t)$.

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

## Training Results & Zero-Shot Generalization

### 6-Panel Training Dashboard — 4-Car `mega_circuit` (1,200 Iterations)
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
| **`race_torque`** (trained: 2c `grand_prix`) → **4c `mega_circuit`** | **100%** | **83%** | 78.9% | **35.6 s** | 2.2 |

**Takeaway:** Training on the harder, tighter `grand_prix` track transfers **100% zero-shot** to the 2.5× larger 4-car `mega_circuit`, and speed randomization + $N$-invariant observations give **100% zero-shot transfer** across unseen car counts (`2 → 6`), speeds (`7.2 m/s`), and reduced tire grip (`0.65x`).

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

### Phase 2 — Multi-Car Racing (Train, View, Record)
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
