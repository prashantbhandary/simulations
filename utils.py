"""
utils.py
--------
Helper functions for the wireless layer (path loss, fading, dBm conversions)
and small numerical utilities used across the project.

These are *physics-of-the-channel* helpers — none of them are trainable,
all of them are stochastic only through their RNG argument.
"""

from __future__ import annotations
import math
import numpy as np


# ---------------------------------------------------------------------------
# dB <-> linear conversions
# ---------------------------------------------------------------------------
def db_to_linear(x_db: float | np.ndarray) -> np.ndarray:
    return np.power(10.0, np.asarray(x_db) / 10.0)


def linear_to_db(x_lin: float | np.ndarray, eps: float = 1e-30) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(np.asarray(x_lin), eps))


def dbm_to_watt(p_dbm: float | np.ndarray) -> np.ndarray:
    return 1e-3 * db_to_linear(p_dbm)


def watt_to_dbm(p_w: float | np.ndarray, eps: float = 1e-30) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(np.asarray(p_w), eps) / 1e-3)


# ---------------------------------------------------------------------------
# Path loss — log-distance model
#   PL(d)[dB] = PL(d0) + 10 * alpha * log10(d / d0)
# Linear gain:  g(d) = 10^(-PL/10)
# ---------------------------------------------------------------------------
def path_loss_linear(distance: np.ndarray,
                     alpha: float,
                     d0: float,
                     pl_d0_db: float,
                     eps: float = 1e-3) -> np.ndarray:
    d = np.maximum(distance, eps)                                  # avoid log(0) at coincidence
    pl_db = pl_d0_db + 10.0 * alpha * np.log10(d / d0)
    return db_to_linear(-pl_db)                                    # linear channel gain (< 1)


# ---------------------------------------------------------------------------
# Small-scale fading
#   Rayleigh: h ~ CN(0, 1)  ->  |h|^2 ~ Exp(1)
#   Rician  : h = sqrt(K/(K+1)) + sqrt(1/(K+1)) * CN(0,1)
# Returned shape mirrors `shape` argument.
# ---------------------------------------------------------------------------
def rayleigh_channel(shape: tuple, rng: np.random.Generator) -> np.ndarray:
    real = rng.standard_normal(shape)
    imag = rng.standard_normal(shape)
    return (real + 1j * imag) / math.sqrt(2.0)


def rician_channel(shape: tuple, k_db: float, rng: np.random.Generator) -> np.ndarray:
    K = db_to_linear(k_db)
    los = math.sqrt(K / (K + 1.0))                                 # deterministic LOS component
    nlos_scale = math.sqrt(1.0 / (K + 1.0))
    nlos = rayleigh_channel(shape, rng) * nlos_scale
    return los + nlos


def fading_channel(shape: tuple,
                   model: str,
                   rng: np.random.Generator,
                   k_db: float = 6.0) -> np.ndarray:
    if model == "rayleigh":
        return rayleigh_channel(shape, rng)
    if model == "rician":
        return rician_channel(shape, k_db, rng)
    raise ValueError(f"Unknown fading model: {model}")


# ---------------------------------------------------------------------------
# Packet loss approximation
#   For Rayleigh fading + uncoded BPSK, BER ~ 0.5 * (1 - sqrt(SINR/(1+SINR)))
# A simpler tractable form widely used in DRL-wireless papers is the outage
# probability:  P_out = 1 - exp(-gamma_th / SINR_eff).
# We adopt the latter — it is the closed-form Rayleigh outage probability and
# is monotonic in SINR, which is what the reward needs.
# ---------------------------------------------------------------------------
def packet_loss_probability(sinr_linear: np.ndarray,
                            sinr_threshold_db: float) -> np.ndarray:
    gamma_th = db_to_linear(sinr_threshold_db)
    sinr_safe = np.maximum(sinr_linear, 1e-9)
    return 1.0 - np.exp(-gamma_th / sinr_safe)


# ---------------------------------------------------------------------------
# Shannon throughput (single-stream)
# ---------------------------------------------------------------------------
def shannon_throughput(sinr_linear: np.ndarray, bandwidth_hz: float) -> np.ndarray:
    return bandwidth_hz * np.log2(1.0 + np.maximum(sinr_linear, 0.0))


# ---------------------------------------------------------------------------
# Misc numerical helpers
# ---------------------------------------------------------------------------
def clip(x, lo, hi):
    return max(lo, min(hi, x))


def set_global_seed(seed: int) -> None:
    """Seed numpy, python random, and torch (if available)."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
