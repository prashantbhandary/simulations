"""
config.py
---------
Centralised hyperparameters for the DRL-MIMO swarm simulator.

All physical units are SI unless otherwise noted.
The defaults reflect a plausible small-cell / indoor mobile-robot scenario
operating in the sub-6 GHz ISM band.
"""

from dataclasses import dataclass, field
from typing import Tuple


# ---------------------------------------------------------------------------
# 1. WORLD / MOBILITY
# ---------------------------------------------------------------------------
@dataclass
class WorldConfig:
    n_agents: int = 3                       # number of mobile robots in the swarm
    arena_size: float = 50.0                # square arena edge length in metres
    dt: float = 0.1                         # simulation time-step in seconds
    max_speed: float = 2.0                  # robot maximum speed (m/s)
    safe_distance: float = 1.5              # minimum allowed inter-robot distance (m)
    collision_distance: float = 0.5         # hard collision threshold (m)
    goal_position: Tuple[float, float] = (45.0, 45.0)
    goal_tolerance: float = 2.0             # episode terminates when all agents within tol of goal
    max_steps: int = 200                    # truncate episode after this many steps
    initial_spread: float = 5.0             # robots start within +- this around origin


# ---------------------------------------------------------------------------
# 2. WIRELESS / MIMO
# ---------------------------------------------------------------------------
@dataclass
class WirelessConfig:
    carrier_freq_hz: float = 2.4e9          # 2.4 GHz ISM
    bandwidth_hz: float = 20e6              # 20 MHz channel
    path_loss_exponent: float = 3.0         # alpha — typical indoor/cluttered exponent
    reference_distance: float = 1.0         # d0 for the log-distance path-loss model (m)
    reference_path_loss_db: float = 40.0    # PL(d0) at 2.4 GHz, free-space ~ 40 dB at 1 m
    noise_power_dbm: float = -90.0          # thermal-noise floor (dBm)
    fading_model: str = "rayleigh"          # "rayleigh" or "rician"
    rician_K_db: float = 6.0                # K-factor for Rician (ignored if Rayleigh)
    n_tx_antennas: int = 1                  # per-robot antennas (kept = 1 for tractability)
    n_rx_antennas: int = 1                  # virtual receiver antennas
    diversity_gain_exp: float = 0.5         # spatial-diversity scaling: G = N_links^exp
    p_min_dbm: float = 0.0                  # min transmit power (1 mW)
    p_max_dbm: float = 23.0                 # max transmit power (~200 mW, regulatory cap)
    sinr_threshold_db: float = 5.0          # used for packet-loss BER approximation


# ---------------------------------------------------------------------------
# 3. ENERGY / BATTERY
# ---------------------------------------------------------------------------
@dataclass
class EnergyConfig:
    battery_capacity_j: float = 5000.0      # joules at start of episode
    movement_power_w: float = 5.0           # base motion power draw
    radio_efficiency: float = 0.35          # PA efficiency — TX_draw = p_radiated / eff


# ---------------------------------------------------------------------------
# 4. REWARD WEIGHTS  (single source of truth — tune here, not in env code)
# ---------------------------------------------------------------------------
@dataclass
class RewardConfig:
    alpha_sinr: float = 1.0                 # +alpha * log2(1 + SINR)
    beta_power: float = 0.05                # -beta  * normalised tx power
    gamma_ploss: float = 2.0                # -gamma * packet loss probability
    delta_goal: float = 5.0                 # +delta * goal-progress (delta_distance)
    eta_collision: float = 1.0              # -eta   * inverse-distance crowding term
    collision_hard_penalty: float = 50.0    # one-shot penalty if d_ij < collision_distance
    goal_bonus: float = 100.0               # one-shot bonus on reaching the goal


# ---------------------------------------------------------------------------
# 5. MADDPG TRAINING
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    seed: int = 42
    episodes: int = 400
    batch_size: int = 256
    buffer_size: int = 200_000
    gamma: float = 0.95                     # discount factor
    tau: float = 0.01                       # Polyak averaging for target nets
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    hidden_dim: int = 128
    warmup_steps: int = 2_000               # random actions before learning starts
    update_every: int = 1                   # gradient updates per env step
    noise_sigma: float = 0.2                # OU / Gaussian exploration std
    noise_decay: float = 0.9995             # multiplicative per-step decay
    noise_min: float = 0.02
    grad_clip: float = 1.0                  # actor / critic gradient norm clip
    log_every: int = 10                     # log to stdout every N episodes
    eval_every: int = 50                    # full eval pass every N episodes


# ---------------------------------------------------------------------------
# 6. GLOBAL CONFIG BUNDLE
# ---------------------------------------------------------------------------
@dataclass
class Config:
    world:    WorldConfig    = field(default_factory=WorldConfig)
    wireless: WirelessConfig = field(default_factory=WirelessConfig)
    energy:   EnergyConfig   = field(default_factory=EnergyConfig)
    reward:   RewardConfig   = field(default_factory=RewardConfig)
    train:    TrainConfig    = field(default_factory=TrainConfig)
    device:   str            = "cpu"        # set to "cuda" if available — train.py handles


def default_config() -> Config:
    """Convenience constructor used by every entry-point script."""
    return Config()
