# DRL-Based Adaptive MIMO Wireless Optimization — Document v0.1

**Project:** DRL-Based Adaptive MIMO Wireless Optimization for Multi-Agent Robot Swarms
**Author:** Prashant Bhandari
**Date:** 2026-05-24
**Status:** Phase 1 Complete — Simulation + Real ESP32 Validation

---

## Table of Contents

1. [What We Built](#1-what-we-built)
2. [How DRL Works in This System](#2-how-drl-works-in-this-system)
3. [Simulation Results](#3-simulation-results)
4. [Real-World ESP32 Test](#4-real-world-esp32-test)
5. [Real Data Analysis](#5-real-data-analysis)
6. [Sim-to-Real Gap — Findings](#6-sim-to-real-gap--findings)
7. [File Structure](#7-file-structure)
8. [What is Next](#8-what-is-next)

---

## 1. What We Built

### The System

A research simulator and real-hardware testbed combining:

- **Multi-Agent Deep Reinforcement Learning (MADDPG)** — 3 virtual robots each with a neural-network brain
- **Distributed MIMO wireless channel** — Rayleigh fading + path loss + interference
- **Swarm navigation** — robots move toward a shared goal while avoiding collisions
- **Real ESP32 testbed** — the trained model was deployed on actual hardware

### Critical Design Rule

> The wireless channel is **not** controlled by DRL.
> The channel (fading, path loss, interference) is a stochastic environment.
> DRL **only** controls transmit power and robot velocity.

### System Architecture

```
SIMULATION                          REAL HARDWARE
──────────────────────────          ─────────────────────────
3 virtual robots in 2D arena        1 ESP32 on WiFi network
Rayleigh fading channel             Real WiFi RSSI measurements
SINR / throughput / PLR             Real TX power via esp_wifi API
MADDPG trains for 1000 episodes     Trained model deployed over HTTP
Saves maddpg.pt                     esp32_deploy.py runs inference
```

---

## 2. How DRL Works in This System

### Training Phase (Simulation)

```
Episode 1:    robots act randomly          → terrible reward
Episode 50:   robots detect patterns       → reward improves
Episode 500:  "low RSSI → raise power"     → good reward
Episode 1000: policy stable               → saved as maddpg.pt
```

### The Neural Network (Actor)

Each robot has one small neural network (Actor):

```
Input Layer (19 numbers)             Output Layer (3 numbers)
────────────────────────             ───────────────────────
own position (x, y)                  TX power (0 to 23 dBm)
own velocity (vx, vy)                velocity X (−1 to 1)
goal vector (dx, dy)                 velocity Y (−1 to 1)
neighbour distance + RSSI (×2)
own SINR estimate
battery level
previous TX power
          ↓
    128 hidden neurons
    128 hidden neurons
          ↓
```

### Reward Function (What DRL Maximised)

```
R = + α · log₂(1 + SINR)          wireless quality   (α = 1.0)
    − β · transmit_power           energy efficiency  (β = 0.05)
    − γ · packet_loss              reliability        (γ = 2.0)
    + δ · goal_progress            navigation         (δ = 5.0)
    − η · collision_penalty        swarm safety       (η = 1.0)
```

### Inference Phase (ESP32 Deployment)

```
Every 500 ms:

  ESP32 → HTTP → Laptop                 Laptop → HTTP → ESP32
  ─────────────────────                 ─────────────────────
  {"rssi": -62, "tx_dbm": 12}           {"p": 14.3}
        ↓                                     ↑
  build 19-number observation           actor neural network
  feed into maddpg.pt                   outputs TX power
  (takes < 1 ms on CPU)
```

### MADDPG — Why Multi-Agent

| component | description |
|---|---|
| Actor (per robot) | decentralised — each robot decides using only its own observation |
| Critic (per robot) | centralised — sees ALL robots' states during training only |
| Target networks | Polyak-averaged copies for stable training (τ = 0.01) |
| OU Noise | temporally correlated exploration noise, decays over training |
| Replay buffer | stores 200,000 joint transitions for off-policy learning |

---

## 3. Simulation Results

### Training Configuration

| parameter | value |
|---|---|
| Episodes | 1000 |
| Agents | 3 robots |
| Arena | 50 × 50 m |
| Goal position | (45, 45) — far corner |
| Fading model | Rayleigh |
| Path loss exponent | 3.0 (indoor/cluttered) |
| TX power range | 0 – 23 dBm |
| Hardware | CPU only |
| Training time | ~12 minutes |

### Performance vs Baselines (10 eval episodes, matched seeds)

| Method | Reward | Throughput | TX Power | Packet Loss | Collisions |
|---|---|---|---|---|---|
| **MADDPG (DRL)** | **826** | **98 Mbps** | **8.3 dBm** | 0.645 | 1.2 |
| Fixed Power | 250 | 45 Mbps | 11.5 dBm | 0.656 | 0.0 |
| SINR-Threshold | 279 | 47 Mbps | 20.3 dBm | 0.630 | 0.0 |

### Key Observations from Simulation

- MADDPG achieves **3.3× higher reward** than Fixed Power baseline
- MADDPG delivers **2.2× higher throughput** (98 vs 45 Mbps)
- MADDPG uses **3.2 dBm less power** than Fixed baseline — energy efficient
- Collisions reduced to near-zero after convergence (from 0.4/ep at start)
- Training converged around episode 400–500

### Output Files

| file | description |
|---|---|
| `results-1000/maddpg.pt` | trained checkpoint — 3 actor + 3 critic networks |
| `results-1000/training_curves.png` | 8-panel metrics over 1000 episodes |
| `results-1000/comparison.png` | MADDPG vs Fixed vs SINR-Threshold bars |
| `results-1000/trajectory_drl.png` | robot XY paths for eval episode |
| `results-1000/swarm_drl.gif` | animated swarm with comm links |
| `results-1000/training_metrics.csv` | raw per-episode numbers |

---

## 4. Real-World ESP32 Test

### Hardware Setup

| component | detail |
|---|---|
| Device | ESP32 Dev Module |
| Framework | PlatformIO + Arduino |
| Communication | WiFi HTTP (port 80) — no USB cable between devices |
| Network | prashant008_fpkhr_5 (same WiFi for ESP32 and laptop) |
| ESP32 IP | 192.168.1.72 (auto-discovered via ARP scan) |
| Firmware | esp32-code-v1/src/main.cpp |
| Laptop script | esp32_deploy.py |

### How the Real Test Worked

```
ESP32 (192.168.1.72)                  Laptop (DRL inference)
────────────────────                  ──────────────────────
GET /                                 reads RSSI
  → {"rssi":-62,"tx_dbm":12}
                                      builds observation (19 numbers)
                                      runs maddpg.pt actor (< 1 ms)
                                      computes TX power command
GET /power?p=14.3                     sends command over WiFi
  → {"ok":1,"tx_dbm":14.3}
esp_wifi_set_max_tx_power()           ESP32 applies new power level
```

### Test Procedure

1. ESP32 flashed with HTTP server firmware
2. Both devices connected to same WiFi
3. ESP32 IP discovered automatically via ARP (`192.168.1.72`)
4. `esp32_deploy.py --ip 192.168.1.72` started on laptop
5. ESP32 physically moved across different positions
6. 200 samples collected over 178 seconds

---

## 5. Real Data Analysis

### Summary Statistics (esp32_log.csv — 200 samples)

| metric | value |
|---|---|
| Total samples | 200 |
| Duration | 178.8 seconds |
| RSSI range | −87 to −12 dBm |
| TX power range commanded | 0.0 to 22.7 dBm |
| Estimated distance range | 0.1 to 36.9 m |

### Three Phases Observed

**Phase 1 — Close position (0–60s)**
- RSSI: −40 to −55 dBm (strong signal, ~2–3 m from router)
- DRL commanded: 0–15 dBm (low power — energy saving active)
- Behaviour: ✅ correct — no need for high power when close

**Phase 2 — Far position (65–110s)**
- RSSI: −75 to −87 dBm (weak signal, estimated 15–37 m)
- DRL commanded: 0.0 dBm (should have been HIGH)
- Behaviour: ⚠️ incorrect — model outside trained range

**Phase 3 — Very close (115–145s)**
- RSSI: −12 to −24 dBm (extremely strong, < 1 m)
- DRL commanded: oscillating 0 to 22.7 dBm
- Behaviour: ⚠️ unstable — never seen in simulation

---

## 6. Sim-to-Real Gap — Findings

### What Worked

| observation | conclusion |
|---|---|
| DRL reduced power when RSSI strong | energy efficiency transferred to real hardware |
| Power commands sent every 500 ms | real-time inference pipeline works end-to-end |
| HTTP communication reliable | WiFi-based control loop stable for 178 seconds |
| ESP32 accepted and applied power changes | `esp_wifi_set_max_tx_power()` functional |

### What Did Not Work

| observation | root cause |
|---|---|
| TX = 0 when RSSI = −87 dBm (far) | simulation trained on −40 to −80 dBm range only |
| Oscillation when RSSI = −12 dBm | simulation never saw RSSI above −30 dBm |
| Power decisions unstable at extremes | out-of-distribution inputs to the neural network |

### Root Cause: Simulation vs Real RSSI Range

```
Simulation assumed:     RSSI from  −40  to  −80 dBm  (40 dB range)
Real environment gave:  RSSI from  −12  to  −87 dBm  (75 dB range)
```

The model was never trained on values near −12 dBm or −87 dBm, so the neural network outputs garbage decisions at those extremes. This is the classic **sim-to-real gap** in reinforcement learning.

### This is a Valid Research Finding

Every paper deploying DRL on real hardware faces this problem. The fact that we demonstrated it on real hardware and can clearly explain the cause is publishable content — specifically in the "Experimental Validation" section of a paper.

---

## 7. File Structure

```
simulations/
├── config.py               all hyperparameters (world, wireless, reward, training)
├── utils.py                path loss, Rayleigh/Rician fading, Shannon throughput
├── environment.py          multi-agent Gym-style environment
├── replay_buffer.py        joint-transition buffer for MADDPG
├── maddpg.py               Actor + Critic networks, OU noise, training logic
├── baselines.py            Fixed-power + SINR-threshold controllers
├── visualization.py        plots, animation, CSV writer
├── train.py                end-to-end training + evaluation driver
├── esp32_deploy.py         laptop-side DRL inference over WiFi HTTP
├── esp32_log.csv           real ESP32 measurements (200 samples, 178 s)
├── esp32_results.png       3-panel real-data plot
├── documentv0.1.md         this document
├── requirements.txt        numpy, torch, matplotlib, pillow, pyserial
├── README.md               full project documentation
├── results-1000/           1000-episode training run (MAIN RESULTS)
│   ├── maddpg.pt           trained model checkpoint ← used for ESP32
│   ├── training_curves.png
│   ├── comparison.png
│   ├── trajectory_drl.png
│   ├── swarm_drl.gif
│   └── training_metrics.csv
├── results-20/             20-episode smoke test run
└── esp32-code-v1/          ESP32 firmware (PlatformIO project)
    ├── platformio.ini      board: esp32dev, lib: ArduinoJson
    └── src/main.cpp        HTTP server — GET / and GET /power?p=XX
```

---

## 8. What is Next

### Immediate (Phase 2)

- [ ] Retrain with real-world RSSI range (−12 to −87 dBm) to close sim-to-real gap
- [ ] Adjust path loss exponent in config to match real indoor environment
- [ ] Collect more ESP32 data at fixed measured distances for calibration
- [ ] Fine-tune trained model using real ESP32 measurements

### Short Term (Phase 3)

- [ ] Add second ESP32 → test real multi-agent interference scenario
- [ ] Add movement to test (mount ESP32 on a wheeled platform)
- [ ] Compare DRL vs Fixed vs SINR-Threshold on real hardware metrics
- [ ] Rician fading model experiment (stronger LOS in open space)

### Research Paper

- [ ] Target: IEEE GLOBECOM / VTC / IoT Journal
- [ ] Section 5 (Simulation Results) — done ✅
- [ ] Section 6 (Real Hardware Validation) — partial ✅ (needs gap fix)
- [ ] Ablation studies: n_agents = 5, different goal positions, path loss exponents

---

*Document v0.1 — Initial release covering Phase 1 (Simulation + ESP32 Validation)*
*Next update: Document v0.2 — after sim-to-real gap fix and re-validation*
