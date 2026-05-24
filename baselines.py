"""
baselines.py
------------
Non-learning controllers used for comparison against MADDPG.

Both baselines share the same hand-crafted *navigation* policy
(goal-attraction + neighbour-repulsion potential field) so that the
*difference in results* is attributable to the transmit-power policy alone.

Baseline 1: FixedPowerController
    transmit power is held at a constant fraction of the dynamic range.

Baseline 2: SinrThresholdController
    transmit power is increased when measured SINR is below a target
    threshold and decreased when comfortably above it
    (simple linear control law — classic "outer-loop power control").
"""

from __future__ import annotations
from typing import List
import numpy as np

from config import Config
from environment import ACTION_DIM


# ---------------------------------------------------------------------------
# Shared movement controller — artificial potential field
# ---------------------------------------------------------------------------
def _potential_field_velocity(positions: np.ndarray,
                              goal: np.ndarray,
                              cfg: Config,
                              k_att: float = 1.0,
                              k_rep: float = 5.0) -> np.ndarray:
    """
    Compute commanded normalised velocity for every agent using a
    plain attractive-repulsive potential field. Returns shape (N, 2) in [-1, 1].
    """
    N = positions.shape[0]
    velocities = np.zeros_like(positions)

    for i in range(N):
        # Attractive force towards the goal
        attract = goal - positions[i]
        if np.linalg.norm(attract) > 1e-6:
            attract = attract / np.linalg.norm(attract)

        # Repulsive force from each neighbour within the safe distance
        repel = np.zeros(2)
        for j in range(N):
            if j == i:
                continue
            diff = positions[i] - positions[j]
            d = np.linalg.norm(diff)
            if d < cfg.world.safe_distance and d > 1e-6:
                repel += diff / (d ** 2)

        v = k_att * attract + k_rep * repel
        norm = np.linalg.norm(v)
        if norm > 1.0:
            v = v / norm                                          # cap to unit length
        velocities[i] = v
    return velocities


# ---------------------------------------------------------------------------
# Baseline 1: fixed transmit power
# ---------------------------------------------------------------------------
class FixedPowerController:
    """Always transmits at the same normalised power level."""

    def __init__(self, cfg: Config, power_norm: float = 0.5):
        self.cfg = cfg
        self.power_norm = float(np.clip(power_norm, 0.0, 1.0))

    def act(self, observations: List[np.ndarray], info: dict) -> List[np.ndarray]:
        positions = info["positions"]
        goal = np.array(self.cfg.world.goal_position)
        v_cmd = _potential_field_velocity(positions, goal, self.cfg)

        actions: List[np.ndarray] = []
        for i in range(self.cfg.world.n_agents):
            a = np.zeros(ACTION_DIM, dtype=np.float32)
            a[0] = self.power_norm
            a[1:3] = v_cmd[i]
            actions.append(a)
        return actions


# ---------------------------------------------------------------------------
# Baseline 2: SINR-threshold adaptive power
# ---------------------------------------------------------------------------
class SinrThresholdController:
    """
    Classic outer-loop power control:
        if SINR_i < target - margin  ->  increase  power
        if SINR_i > target + margin  ->  decrease  power
    Power is stored per agent and updated each step.
    """

    def __init__(self, cfg: Config,
                 target_sinr_db: float = 12.0,
                 margin_db: float = 2.0,
                 step_norm: float = 0.05,
                 init_power_norm: float = 0.5):
        self.cfg = cfg
        self.target = target_sinr_db
        self.margin = margin_db
        self.step = step_norm
        self.power_norm = np.full(cfg.world.n_agents, init_power_norm, dtype=np.float32)

    def reset(self) -> None:
        self.power_norm[:] = 0.5

    def act(self, observations: List[np.ndarray], info: dict) -> List[np.ndarray]:
        sinr_db = info.get("sinr_db", np.zeros(self.cfg.world.n_agents))
        positions = info["positions"]
        goal = np.array(self.cfg.world.goal_position)
        v_cmd = _potential_field_velocity(positions, goal, self.cfg)

        # Per-agent linear control
        for i in range(self.cfg.world.n_agents):
            if sinr_db[i] < self.target - self.margin:
                self.power_norm[i] += self.step
            elif sinr_db[i] > self.target + self.margin:
                self.power_norm[i] -= self.step
        self.power_norm = np.clip(self.power_norm, 0.0, 1.0)

        actions: List[np.ndarray] = []
        for i in range(self.cfg.world.n_agents):
            a = np.zeros(ACTION_DIM, dtype=np.float32)
            a[0] = self.power_norm[i]
            a[1:3] = v_cmd[i]
            actions.append(a)
        return actions


# ---------------------------------------------------------------------------
# Evaluation utility — runs a baseline for `n_episodes` and returns metrics
# ---------------------------------------------------------------------------
def run_baseline(env, controller, n_episodes: int = 20, seed: int = 0) -> dict:
    """Roll out a baseline controller and return averaged metrics."""
    rewards, throughputs, energies = [], [], []
    losses, collisions, goal_times = [], [], []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        if hasattr(controller, "reset"):
            controller.reset()
        ep_reward = 0.0
        ep_tput, ep_energy, ep_loss, ep_col = 0.0, 0.0, 0.0, 0
        steps_taken = env.cfg.world.max_steps
        done = False
        while not done:
            actions = controller.act(obs, info)
            obs, rewards_t, done, info = env.step(actions)
            ep_reward += float(np.mean(rewards_t))
            ep_tput   += float(np.mean(info["throughput"]))
            ep_loss   += float(np.mean(info["packet_loss"]))
            ep_col    += int(info["collisions"])
            ep_energy += float(np.mean(info["tx_power_dbm"]))
            if info.get("all_at_goal", False):
                steps_taken = info["step"]
                break

        rewards.append(ep_reward)
        throughputs.append(ep_tput / max(env.cfg.world.max_steps, 1))
        energies.append(ep_energy / max(env.cfg.world.max_steps, 1))
        losses.append(ep_loss / max(env.cfg.world.max_steps, 1))
        collisions.append(ep_col)
        goal_times.append(steps_taken)

    return dict(
        mean_reward=float(np.mean(rewards)),
        mean_throughput=float(np.mean(throughputs)),
        mean_power_dbm=float(np.mean(energies)),
        mean_packet_loss=float(np.mean(losses)),
        mean_collisions=float(np.mean(collisions)),
        mean_goal_steps=float(np.mean(goal_times)),
    )
