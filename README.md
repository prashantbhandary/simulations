# DRL-Based Adaptive MIMO Wireless Optimization for Multi-Agent Robot Swarms

[![DOI](https://img.shields.io/badge/DOI-10.13140%2FRG.2.2.11389.40163-blue)](https://doi.org/10.13140/RG.2.2.11389.40163)

A research-grade simulator that jointly trains a swarm of mobile robots to
**(i)** navigate to a shared goal while avoiding collisions and
**(ii)** optimise their wireless transmissions over a stochastic
distributed-MIMO channel, using **MADDPG** (Multi-Agent Deep Deterministic
Policy Gradient).

> **Key principle.** The wireless channel is **not** an action. It is a
> stochastic environment (Rayleigh / Rician fading + path loss + mobility +
> interference). The deep-RL agents only choose **transmit power** and
> **velocity**. The simulator therefore studies the *joint* problem of
> communication-aware navigation.

## Paper
This project is described in a technical report:
**Communication-Aware Multi-Robot Control with MADDPG: Joint Transmit-Power and Velocity Learning over a Fading Channel, with a First ESP32 Hardware Test** — **Prashant Bhandari**, 2026. [Read the paper](https://www.researchgate.net/publication/418425437) · DOI: [10.13140/RG.2.2.11389.40163](https://doi.org/10.13140/RG.2.2.11389.40163)

---

## Table of contents

1. [System overview](#1-system-overview)
2. [Repository layout](#2-repository-layout)
3. [Installation](#3-installation)
4. [Quick start](#4-quick-start)
5. [Wireless model](#5-wireless-model)
6. [MIMO model](#6-mimo-model)
7. [Multi-agent MDP](#7-multi-agent-mdp)
8. [Reward design](#8-reward-design)
9. [MADDPG learner](#9-maddpg-learner)
10. [Baselines](#10-baselines)
11. [Metrics & outputs](#11-metrics--outputs)
12. [Configuration reference](#12-configuration-reference)
13. [Reproducibility](#13-reproducibility)
14. [Extending the simulator](#14-extending-the-simulator)
15. [Troubleshooting](#15-troubleshooting)
16. [Citation](#16-citation)

---

## 1. System overview

Three mobile robots share a 2-D arena and must converge to a goal location
`G = (x_g, y_g)`. Every step each robot:

1. observes its local state (position, velocity, goal vector, neighbour
   geometry, CSI, RSSI, SINR estimate, battery, last TX power);
2. chooses a continuous action `a = (p_tx, v_x, v_y)`;
3. emits radio energy that propagates over a random fading channel;
4. receives a scalar reward combining wireless quality, energy efficiency,
   reliability, goal progress, and collision avoidance.

The channel realisation, path loss, and inter-robot interference are computed
by the *environment* — agents only see noisy summaries.

```
                +----------------------+         joint action a_1..a_N
                |  MADDPG controller   | <----------------------------+
                |  (decentralised      |                              |
   o_1..o_N --> |   actors,            |                              |
                |   centralised        |                              |
                |   critic)            |                              |
                +----------------------+                              |
                          ^                                           |
                          | rewards r_1..r_N                          |
                          |                                           v
   +--------------------------------------------------------------------------+
   |                          SwarmMIMOEnv                                    |
   |   - 2-D mobility (position, velocity, arena clipping)                    |
   |   - Distance matrix, log-distance path loss                              |
   |   - Per-pair Rayleigh / Rician fading h_ij ~ CN(0,1)                    |
   |   - Distributed-MIMO combining + diversity gain                          |
   |   - Per-receiver SINR with co-channel interference + noise               |
   |   - Shannon throughput, Rayleigh-outage packet-loss                      |
   |   - Reward: alpha*log(1+SINR) - beta*p - gamma*PLR                       |
   |             + delta * goal_progress - eta * crowding                     |
   +--------------------------------------------------------------------------+
```

---

## 2. Repository layout

```
simulations/
├── config.py            # Single source of truth for all hyperparameters
├── utils.py             # dB/linear conversions, path-loss, fading, throughput
├── environment.py       # Multi-agent wireless + mobility environment
├── replay_buffer.py     # Joint-transition replay buffer for MADDPG
├── maddpg.py            # Actor, Critic, OU noise, MADDPG controller
├── baselines.py         # Fixed-power + SINR-threshold controllers
├── visualization.py     # Plots, animation, CSV writer
├── train.py             # End-to-end training + evaluation driver
├── requirements.txt
└── README.md            # this file
```

Every file is independently importable and unit-testable.

---

## 3. Installation

Requires **Python 3.10+** (the codebase uses PEP 604 union syntax under
`from __future__ import annotations`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt`:

| package    | minimum | role                                 |
|------------|---------|--------------------------------------|
| numpy      | 1.24    | Channel maths, RNG, arrays           |
| torch      | 2.1     | MADDPG actor/critic networks         |
| matplotlib | 3.7     | Plots                                |
| pillow     | 10.0    | GIF writer for animations            |

GPU is optional — the code auto-selects `cuda` if available and falls back
to CPU. Force CPU with `--cpu`.

---

## 4. Quick start

```bash
# full training + evaluation + plots (≈ 400 episodes)
python train.py

# fast smoke test
python train.py --episodes 30 --cpu

# alternate seed
python train.py --episodes 200 --seed 7
```

Outputs are written to `results/`:

```
results/
├── maddpg.pt              # trained checkpoint
├── training_metrics.csv   # per-episode metrics
├── training_curves.png    # reward, throughput, PLR, etc. vs episode
├── comparison.png         # MADDPG vs FixedPower vs SINR-Thresh bar chart
├── trajectory_drl.png     # MADDPG swarm trajectory (eval)
├── trajectory_fixed.png   # Fixed-power baseline trajectory (same seed)
└── swarm_drl.gif          # animated swarm + comm links + collisions
```

---

## 5. Wireless model

### 5.1 Path loss (log-distance model)

```
PL(d) [dB] = PL(d_0) + 10 * α * log10(d / d_0)
g(d)       = 10^(-PL/10)                          (linear large-scale gain)
```

Defaults: `α = 3.0`, `d_0 = 1 m`, `PL(d_0) = 40 dB` (free-space at 2.4 GHz).
Tunable in [config.py](config.py) → `WirelessConfig`.

### 5.2 Small-scale fading

| model    | distribution                                  | use case                          |
|----------|-----------------------------------------------|-----------------------------------|
| Rayleigh | `h ~ CN(0, 1)` → `|h|² ~ Exp(1)`              | NLOS, dense multipath (default)   |
| Rician   | `h = √(K/(K+1)) + √(1/(K+1)) · CN(0,1)`       | Strong LOS component (K-factor)   |

Fresh fading is drawn every step → temporally uncorrelated block fading.

### 5.3 SINR and throughput

For each receiver `j`:

```
S_j   = P_intended · g_{i→j} · |h_{i→j}|² · G_div
I_j   = Σ_{k ≠ intended} P_k · g_{k→j} · |h_{k→j}|²
SINR_j = S_j / (I_j + N0 · B)
C_j    = B · log2(1 + SINR_j)        # Shannon capacity (per receiver)
```

`G_div = N_active^d_div` is the spatial-diversity gain from the
distributed-MIMO combining (default `d_div = 0.5`, so `G_div ≈ √N`).

### 5.4 Packet-loss probability

Rayleigh outage probability:

```
P_out = 1 − exp(−γ_th / SINR_eff)
```

with default `γ_th = 5 dB`. Closed-form, monotonically decreasing in SINR,
and differentiable — well-suited for shaping the DRL reward.

---

## 6. MIMO model

The simulator implements a **simplified distributed-MIMO uplink**:

- Each robot is a single-antenna TX node (configurable: `n_tx_antennas`).
- A virtual aggregator receives the superposition of all simultaneous
  transmissions.
- For SINR accounting, one ordered pair `(i = (j−1) mod N) → j` is treated
  as the **intended link** at each receiver `j`; the remaining `N − 2`
  transmissions form **co-channel interference**.
- A **spatial-diversity gain** `G_div = N_active^0.5` captures the
  coherent-combining benefit short of full beamforming (no per-symbol
  phase steering is simulated — that would require sub-symbol modelling
  outside the scope of this work).

This abstraction matches the tractability assumptions used in DRL-for-PHY
papers at NeurIPS / INFOCOM (a one-shot Q-function over per-step SINR
rather than per-symbol receiver processing).

---

## 7. Multi-agent MDP

| component   | dim       | description                                                                  |
|-------------|-----------|------------------------------------------------------------------------------|
| Observation | `19`*     | own position (2) + velocity (2) + goal-vector (2) + per-neighbour `{dx, dy, dist, |h|, RSSI}` (5·(N−1)) + own SINR (1) + battery (1) + previous TX power (1) |
| Action      | `3`       | normalised TX power `[0,1]`, `v_x`, `v_y` ∈ `[−1, 1]`                        |
| Reward      | scalar/agent | see [§8](#8-reward-design)                                                |
| Episode end | up to 200 steps OR all agents within goal tolerance OR battery depletion     |

*For the default `N = 3`. Generalises automatically to any `N` because
`obs_dim` is computed in `environment.py:__init__`.

The environment exposes a Gymnasium-style API:
```python
obs_list, info  = env.reset(seed=...)
obs_list, rew_list, done, info = env.step(actions_list)
```

---

## 8. Reward design

The per-agent reward integrates **five objectives**:

```
R_i =   α · log2(1 + SINR_i)                     # wireless quality
      − β · p_tx_i (normalised)                   # energy efficiency
      − γ · PLR_i                                 # reliability
      + δ · (prev_d_goal_i − cur_d_goal_i)        # goal progress
      − η · Σ_{j ≠ i} 1 / (d_ij + ε)              # soft collision (crowding)
      − Penalty_hard  if any d_ij < d_collision   # hard-collision spike
      + Bonus_goal    if d_i < goal_tolerance     # arrival bonus
```

Default weights (tunable in [config.py](config.py) → `RewardConfig`):

| weight                   | value | rationale                                              |
|--------------------------|-------|--------------------------------------------------------|
| `alpha_sinr`             | 1.0   | log throughput is in nats/bits — small scale           |
| `beta_power`             | 0.05  | discourages saturating at P_max                        |
| `gamma_ploss`            | 2.0   | PLR ∈ [0, 1] — make it sting                           |
| `delta_goal`             | 5.0   | dominant during early episodes (sparse-reward fix)     |
| `eta_collision`          | 1.0   | gentle until robots actually clump                     |
| `collision_hard_penalty` | 50.0  | one-shot when `d < d_collision`                        |
| `goal_bonus`             | 100.0 | one-shot when within tolerance                         |

These knobs are the main lever for tuning trade-offs (e.g. raise
`beta_power` if the swarm sits at max TX power; raise `eta_collision`
for safer formations at the cost of slower goal arrival).

---

## 9. MADDPG learner

Implemented in [maddpg.py](maddpg.py) following Lowe et al., 2017:

- **Decentralised actors** `μ_i(o_i)` — execution only needs local obs.
- **Centralised critic** `Q_i(s, a_1 … a_N)` — training only.
- Target networks for both actor and critic, **Polyak averaged** with
  `τ = 0.01` after every gradient step.
- **Ornstein–Uhlenbeck noise** for temporally-correlated exploration with
  multiplicative decay (`σ ← σ · 0.9995`, floor `0.02`).
- Single shared replay buffer of joint transitions (B, N, obs_dim) /
  (B, N, act_dim) / (B, N) / (B, N, obs_dim) / (B,).
- TX-power action is stored in tanh-space (`[−1, 1]`) for actor/critic
  consistency and remapped to `[0, 1]` only at the environment boundary.

Hyperparameter defaults (in [config.py](config.py) → `TrainConfig`):

| param         | value     |
|---------------|-----------|
| episodes      | 400       |
| batch_size    | 256       |
| buffer_size   | 200 000   |
| γ (discount)  | 0.95      |
| τ (Polyak)    | 0.01      |
| actor_lr      | 1e-4      |
| critic_lr     | 1e-3      |
| hidden_dim    | 128       |
| grad_clip     | 1.0       |

---

## 10. Baselines

Both baselines share the same hand-crafted navigator (artificial
potential field: goal attraction + neighbour repulsion) so that any
performance gap is attributable solely to the **TX power policy**.

| baseline                  | TX power policy                                                                              |
|---------------------------|-----------------------------------------------------------------------------------------------|
| **FixedPowerController**  | constant normalised power `p ∈ [0, 1]` (default `0.5`)                                        |
| **SinrThresholdController** | classic outer-loop control: bump power up when `SINR < target − margin`, down when above; defaults `target = 12 dB`, `margin = 2 dB`, step `0.05` |

`run_baseline()` rolls each controller out for `n_episodes` and returns the
same six metrics that `train.py` reports for MADDPG.

---

## 11. Metrics & outputs

| metric                | meaning                                                  |
|-----------------------|-----------------------------------------------------------|
| `reward`              | cumulative mean reward across agents per episode          |
| `throughput`          | mean Shannon throughput (bits/s) per agent per step       |
| `tx_power_dbm`        | mean per-step transmit power (dBm)                        |
| `packet_loss`         | mean per-step outage probability                          |
| `collisions`          | total per-episode hard-collision events                   |
| `goal_steps`          | steps to reach the goal (capped at `max_steps`)           |
| `actor_loss` / `critic_loss` | training diagnostics                               |

Visual outputs:

- **`training_curves.png`** — 8-panel time-series, one per metric above
- **`comparison.png`** — MADDPG vs Fixed vs SINR-Thresh grouped bars
- **`trajectory_drl.png` / `trajectory_fixed.png`** — XY trajectories,
  start (circle) / end (X) / goal (red star)
- **`swarm_drl.gif`** — animated swarm with green communication links
  modulated by RSSI strength and red highlights on collisions

---

## 12. Configuration reference

All defaults live in [config.py](config.py). The dataclass hierarchy is:

```
Config
├── world    : WorldConfig     (n_agents, arena, dt, max_speed, goal, ...)
├── wireless : WirelessConfig  (fc, B, α, PL0, σ_noise, fading model, P_min/max)
├── energy   : EnergyConfig    (battery, movement draw, PA efficiency)
├── reward   : RewardConfig    (α, β, γ, δ, η, hard penalty, goal bonus)
├── train    : TrainConfig     (episodes, batch, buffer, lr, τ, γ_disc, noise)
└── device   : str             ("cpu" / "cuda")
```

Override at runtime, e.g.:

```python
from config import default_config
cfg = default_config()
cfg.world.n_agents = 5
cfg.wireless.fading_model = "rician"
cfg.train.episodes = 1000
```

---

## 13. Reproducibility

`utils.set_global_seed(seed)` seeds `random`, `numpy`, `torch`, and
`torch.cuda`. The environment carries its own `np.random.Generator` so
parallel envs do not share RNG state. Pass `--seed N` to `train.py` for
deterministic runs (modulo nondeterministic CUDA kernels).

The evaluation pass in `train.py` uses a **disjoint seed range**
(`cfg.train.seed + 10_000 + k`) so that MADDPG and the baselines see the
*same* set of episode initialisations — apples-to-apples comparison.

---

## 14. Extending the simulator

| change                                  | where                                                                 |
|-----------------------------------------|-----------------------------------------------------------------------|
| Add more robots                         | `cfg.world.n_agents` (obs/action dims auto-scale)                     |
| Switch to Rician fading                 | `cfg.wireless.fading_model = "rician"` + tune `rician_K_db`           |
| Different path-loss exponent            | `cfg.wireless.path_loss_exponent`                                     |
| Add per-antenna beamforming             | extend `_update_channel()` to draw a `(n_tx, n_rx)` channel matrix    |
| Replace MADDPG with QMIX                | implement a new file `qmix.py` with the same `act / store / learn` API|
| Richer movement (acceleration limits)   | edit the `step()` block in [environment.py](environment.py)           |
| New baseline (e.g. WMMSE power control) | add a controller class to [baselines.py](baselines.py)                |

Each module hides its internals behind a small public surface — most
extensions touch only one file.

---

## 15. Troubleshooting

| symptom                                              | likely cause / fix                                                      |
|------------------------------------------------------|--------------------------------------------------------------------------|
| `ModuleNotFoundError: torch`                         | activate the venv, `pip install -r requirements.txt`                    |
| `TypeError: unsupported operand type(s) for | ...`  | you are on Python 3.9 — upgrade to 3.10+                                |
| Rewards plateau very low (≈ 0) for hundreds of eps   | OU noise still high; lower `noise_sigma` or raise `noise_decay`         |
| Swarm clumps and never reaches the goal              | raise `delta_goal`, lower `eta_collision`                               |
| TX power saturates at max                            | raise `beta_power`, or scale down `alpha_sinr`                          |
| GIF write fails on minimal install                   | code falls back to a first-frame PNG automatically; install `pillow`    |

---

## 16. Citation

If you use this simulator in academic work, please cite as:

```bibtex
@misc{drl_mimo_swarm_2026,
  title  = {DRL-Based Adaptive MIMO Wireless Optimization for Multi-Agent Robot Swarms},
  author = {Bhandari, Prashant},
  year   = {2026},
  note   = {Open-source research simulator}
}
```

Underlying references:

- Lowe et al., **"Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments"**, NeurIPS 2017 (MADDPG).
- Goldsmith, **"Wireless Communications"**, Cambridge 2005 (fading, path loss, outage probability).
- Marzetta et al., **"Fundamentals of Massive MIMO"**, Cambridge 2016 (distributed/cell-free MIMO).
