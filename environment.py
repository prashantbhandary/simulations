"""
environment.py
--------------
Multi-agent Gymnasium-style environment combining:

    (1) 2-D mobility / swarm navigation
    (2) A stochastic distributed-MIMO wireless channel
    (3) A shared goal-reaching task with collision avoidance

Agents control TX power and velocity; the wireless channel itself is *not* an
action — it evolves as a random process conditioned on inter-agent geometry.

The environment exposes both a single-step Gymnasium-style API
(`reset` / `step`) and a multi-agent layout:
    obs:    list[np.ndarray] of length N
    action: list[np.ndarray] of length N  (each shape (3,))
    reward: list[float]      of length N
    done:   bool
    info:   dict             (metrics for logging/visualisation)
"""

from __future__ import annotations
from typing import List, Tuple, Dict, Any, Optional
import numpy as np

from config import Config, default_config
from utils import (
    db_to_linear, dbm_to_watt, path_loss_linear, fading_channel,
    packet_loss_probability, shannon_throughput,
)


# Per-agent action layout: [tx_power_norm in [0,1], vx_norm in [-1,1], vy_norm in [-1,1]]
ACTION_DIM = 3


class SwarmMIMOEnv:
    """
    Multi-agent wireless-swarm environment.

    Observation per agent (concatenated np.ndarray, shape OBS_DIM):
        [ x_i, y_i,                                       # 2  : own position (norm)
          vx_i, vy_i,                                     # 2  : own velocity (norm)
          gx - x_i, gy - y_i,                             # 2  : goal vector (norm)
          { dx_j, dy_j, dist_ij, |h_ij|, RSSI_ij }*(N-1), # 5*(N-1) : per-neighbour
          SINR_i_db_norm,                                 # 1  : own SINR estimate
          battery_norm,                                   # 1  : battery [0,1]
          p_tx_prev_norm ]                                # 1  : last tx power [0,1]
    """

    # ---------------------------------------------------------------------- init
    def __init__(self, cfg: Optional[Config] = None, seed: Optional[int] = None):
        self.cfg = cfg if cfg is not None else default_config()
        self.rng = np.random.default_rng(seed if seed is not None else self.cfg.train.seed)

        self.N = self.cfg.world.n_agents
        self.action_dim = ACTION_DIM
        # Per-neighbour features: dx, dy, distance, |h|, RSSI  -> 5
        self.obs_dim = 2 + 2 + 2 + 5 * (self.N - 1) + 1 + 1 + 1

        # State holders — initialised in reset()
        self.positions:  np.ndarray = np.zeros((self.N, 2))
        self.velocities: np.ndarray = np.zeros((self.N, 2))
        self.batteries:  np.ndarray = np.full(self.N, self.cfg.energy.battery_capacity_j)
        self.prev_tx_dbm: np.ndarray = np.full(self.N, self.cfg.wireless.p_min_dbm)
        self.last_channel_mag: np.ndarray = np.ones((self.N, self.N))
        self.last_rssi_dbm:    np.ndarray = np.full((self.N, self.N), -120.0)
        self.last_sinr_db:     np.ndarray = np.zeros(self.N)
        self.last_packet_loss: np.ndarray = np.zeros(self.N)
        self.last_throughput:  np.ndarray = np.zeros(self.N)
        self.prev_dist_to_goal: np.ndarray = np.zeros(self.N)
        self.step_count: int = 0

    # ---------------------------------------------------------------------- reset
    def reset(self, seed: Optional[int] = None) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        spread = self.cfg.world.initial_spread
        self.positions = self.rng.uniform(-spread, spread, size=(self.N, 2))
        self.velocities = np.zeros((self.N, 2))
        self.batteries = np.full(self.N, self.cfg.energy.battery_capacity_j)
        self.prev_tx_dbm = np.full(self.N, self.cfg.wireless.p_min_dbm)
        self.step_count = 0

        goal = np.array(self.cfg.world.goal_position)
        self.prev_dist_to_goal = np.linalg.norm(self.positions - goal, axis=1)

        # Run a "dummy" channel realisation so the first observation has sensible RSSI/SINR.
        self._update_channel(np.full(self.N, self.cfg.wireless.p_min_dbm))

        return self._build_observations(), self._build_info(rewards=np.zeros(self.N))

    # ---------------------------------------------------------------------- step
    def step(self, actions: List[np.ndarray]):
        """
        actions: list of length N, each shape (3,) with components
                 (tx_power_norm in [0,1], vx_norm in [-1,1], vy_norm in [-1,1])
        """
        actions = np.asarray(actions, dtype=np.float32).reshape(self.N, ACTION_DIM)
        actions = np.clip(actions, [0.0, -1.0, -1.0], [1.0, 1.0, 1.0])

        # 1) Decode actions -------------------------------------------------
        tx_norm = actions[:, 0]
        p_min, p_max = self.cfg.wireless.p_min_dbm, self.cfg.wireless.p_max_dbm
        tx_dbm = p_min + tx_norm * (p_max - p_min)                  # linearly map to dBm range

        v_cmd = actions[:, 1:3] * self.cfg.world.max_speed          # commanded velocity (m/s)
        self.velocities = v_cmd
        self.positions += self.velocities * self.cfg.world.dt

        # Confine robots to the arena (soft reflection — keeps gradients clean).
        half = self.cfg.world.arena_size / 2.0
        self.positions = np.clip(self.positions, -half, half + self.cfg.world.arena_size)

        # 2) Wireless layer -------------------------------------------------
        self._update_channel(tx_dbm)

        # 3) Energy book-keeping -------------------------------------------
        tx_watts = dbm_to_watt(tx_dbm) / self.cfg.energy.radio_efficiency
        move_watts = self.cfg.energy.movement_power_w * np.linalg.norm(self.velocities, axis=1) / self.cfg.world.max_speed
        self.batteries -= (tx_watts + move_watts) * self.cfg.world.dt
        self.batteries = np.maximum(self.batteries, 0.0)

        # 4) Reward computation --------------------------------------------
        rewards, reward_terms = self._compute_rewards(tx_norm)

        # 5) Termination ---------------------------------------------------
        self.step_count += 1
        goal = np.array(self.cfg.world.goal_position)
        dist_to_goal = np.linalg.norm(self.positions - goal, axis=1)
        all_at_goal = bool(np.all(dist_to_goal < self.cfg.world.goal_tolerance))
        battery_dead = bool(np.any(self.batteries <= 0.0))
        truncated = self.step_count >= self.cfg.world.max_steps
        done = all_at_goal or battery_dead or truncated

        # 6) Cache state for next step ------------------------------------
        self.prev_tx_dbm = tx_dbm.copy()
        self.prev_dist_to_goal = dist_to_goal.copy()

        info = self._build_info(rewards=rewards, reward_terms=reward_terms,
                                all_at_goal=all_at_goal, truncated=truncated)
        return self._build_observations(), rewards.tolist(), done, info

    # ---------------------------------------------------------------------- wireless
    def _update_channel(self, tx_dbm: np.ndarray) -> None:
        """
        Realise one snapshot of the wireless channel for the whole swarm.

        For every ordered pair (i -> j) we draw a fresh small-scale fading
        coefficient and combine it with the deterministic path-loss gain.
        Diagonal entries (i == j) are zeroed.
        """
        N = self.N
        # Pairwise distances (symmetric, diagonal = 0)
        diff = self.positions[:, None, :] - self.positions[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, 1.0)                                 # placeholder to avoid divide-by-zero

        # Large-scale gain g(d_ij)
        pl_lin = path_loss_linear(
            dist,
            alpha=self.cfg.wireless.path_loss_exponent,
            d0=self.cfg.wireless.reference_distance,
            pl_d0_db=self.cfg.wireless.reference_path_loss_db,
        )                                                            # (N, N) linear gains

        # Small-scale fading h_ij
        h = fading_channel((N, N), self.cfg.wireless.fading_model, self.rng,
                           k_db=self.cfg.wireless.rician_K_db)
        h_mag2 = np.abs(h) ** 2                                      # (N, N) power gain

        # Composite channel power gain g_ij * |h_ij|^2
        chan_power = pl_lin * h_mag2
        np.fill_diagonal(chan_power, 0.0)
        np.fill_diagonal(dist, 0.0)

        # TX power per agent (watts)
        tx_w = dbm_to_watt(tx_dbm)                                   # (N,)

        # Received power at j FROM i  =  P_i * g_ij  (broadcast)
        rx_power_w = tx_w[:, None] * chan_power                       # (N, N)

        # Distributed-MIMO spatial-diversity gain ---------------------------
        # We treat the swarm as a virtual array — when N_links transmit
        # simultaneously the effective receive power is boosted by N^d where
        # d ~ 0.5 captures coherent-combining benefit short of full beamforming.
        active = (tx_w > 1e-9).astype(np.float64)
        n_active = max(int(active.sum()), 1)
        div_gain = n_active ** self.cfg.wireless.diversity_gain_exp

        # SINR per receiver agent j -----------------------------------------
        # Treat one ordered pair as the "intended" link (i=(j-1) mod N -> j)
        # and the remaining N-2 transmissions as co-channel interference.
        noise_w = dbm_to_watt(self.cfg.wireless.noise_power_dbm)
        intended_idx = (np.arange(N) - 1) % N
        signal_w = rx_power_w[intended_idx, np.arange(N)] * div_gain  # (N,)

        # Interference is sum of all other received powers at agent j
        total_rx_per_j = rx_power_w.sum(axis=0)                       # (N,)
        interference_w = np.maximum(total_rx_per_j - signal_w / max(div_gain, 1e-9), 0.0)

        sinr_lin = signal_w / (interference_w + noise_w + 1e-30)
        self.last_sinr_db = 10.0 * np.log10(np.maximum(sinr_lin, 1e-12))

        # Throughput + packet-loss per receiver -----------------------------
        self.last_throughput = shannon_throughput(sinr_lin, self.cfg.wireless.bandwidth_hz)
        self.last_packet_loss = packet_loss_probability(
            sinr_lin, sinr_threshold_db=self.cfg.wireless.sinr_threshold_db,
        )

        # Bookkeeping for observations --------------------------------------
        # |h_ij| magnitude (raw CSI scalar) and RSSI in dBm — both for the obs.
        self.last_channel_mag = np.abs(h)
        # RSSI_ij (dBm) at receiver j from transmitter i — using last TX power.
        rssi_lin = rx_power_w + 1e-30
        self.last_rssi_dbm = 10.0 * np.log10(rssi_lin * 1000.0)       # watts->dBm

    # ---------------------------------------------------------------------- reward
    def _compute_rewards(self, tx_norm: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Multi-objective reward (see config.RewardConfig).

        R_i = +alpha * log2(1 + SINR_i)        wireless quality
              - beta  * tx_norm_i               energy-efficiency
              - gamma * packet_loss_i           reliability
              + delta * (prev_dist - cur_dist)  goal-progress
              - eta   * sum_j 1/(d_ij + eps)    crowding / soft collision
              - hard_penalty                    one-shot, if any d_ij < collision_distance
              + goal_bonus                      one-shot, if agent within tolerance of goal
        """
        rc = self.cfg.reward
        sinr_lin = db_to_linear(self.last_sinr_db)

        # 1) Wireless terms (per-agent)
        r_sinr  = rc.alpha_sinr * np.log2(1.0 + sinr_lin)
        r_power = -rc.beta_power * tx_norm
        r_ploss = -rc.gamma_ploss * self.last_packet_loss

        # 2) Goal progress
        goal = np.array(self.cfg.world.goal_position)
        cur_dist = np.linalg.norm(self.positions - goal, axis=1)
        r_goal = rc.delta_goal * (self.prev_dist_to_goal - cur_dist)

        # 3) Collision avoidance — inverse-distance crowding term + hard penalty
        diff = self.positions[:, None, :] - self.positions[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        eps = 1e-2
        inv_d = 1.0 / (dist + eps)
        np.fill_diagonal(inv_d, 0.0)
        r_collide = -rc.eta_collision * inv_d.sum(axis=1)

        # Hard collision: any neighbour closer than collision_distance.
        d_no_diag = dist.copy()
        np.fill_diagonal(d_no_diag, np.inf)
        hard_hit = (d_no_diag < self.cfg.world.collision_distance).any(axis=1)
        r_hard = -rc.collision_hard_penalty * hard_hit.astype(np.float32)

        # 4) Goal-bonus (one-shot per agent on arrival)
        at_goal = cur_dist < self.cfg.world.goal_tolerance
        r_bonus = rc.goal_bonus * at_goal.astype(np.float32)

        total = r_sinr + r_power + r_ploss + r_goal + r_collide + r_hard + r_bonus

        terms = dict(
            r_sinr=r_sinr, r_power=r_power, r_ploss=r_ploss,
            r_goal=r_goal, r_collide=r_collide, r_hard=r_hard, r_bonus=r_bonus,
        )
        return total.astype(np.float32), terms

    # ---------------------------------------------------------------------- observations
    def _build_observations(self) -> List[np.ndarray]:
        obs_list: List[np.ndarray] = []
        arena = self.cfg.world.arena_size
        goal = np.array(self.cfg.world.goal_position)

        for i in range(self.N):
            own_pos = self.positions[i] / arena
            own_vel = self.velocities[i] / max(self.cfg.world.max_speed, 1e-9)
            goal_vec = (goal - self.positions[i]) / arena

            neighbours: List[np.ndarray] = []
            for j in range(self.N):
                if j == i:
                    continue
                rel = (self.positions[j] - self.positions[i]) / arena
                dist_ij = np.linalg.norm(self.positions[j] - self.positions[i]) / arena
                csi_mag = self.last_channel_mag[i, j]                # raw |h|
                rssi_norm = (self.last_rssi_dbm[i, j] + 120.0) / 120.0  # roughly into [-1, +1]
                neighbours.append(np.array([rel[0], rel[1], dist_ij,
                                            csi_mag, rssi_norm], dtype=np.float32))
            neighbours_vec = (np.concatenate(neighbours)
                              if neighbours else np.zeros(0, dtype=np.float32))

            sinr_norm = self.last_sinr_db[i] / 30.0                  # squash ~[-1, 1]
            batt_norm = self.batteries[i] / max(self.cfg.energy.battery_capacity_j, 1e-9)
            prev_tx_norm = (self.prev_tx_dbm[i] - self.cfg.wireless.p_min_dbm) / \
                           max(self.cfg.wireless.p_max_dbm - self.cfg.wireless.p_min_dbm, 1e-9)

            obs = np.concatenate([
                own_pos, own_vel, goal_vec,
                neighbours_vec,
                np.array([sinr_norm, batt_norm, prev_tx_norm], dtype=np.float32),
            ]).astype(np.float32)
            obs_list.append(obs)
        return obs_list

    # ---------------------------------------------------------------------- info
    def _build_info(self, rewards: np.ndarray,
                    reward_terms: Optional[Dict[str, np.ndarray]] = None,
                    all_at_goal: bool = False,
                    truncated: bool = False) -> Dict[str, Any]:
        diff = self.positions[:, None, :] - self.positions[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        d_no_diag = dist.copy()
        np.fill_diagonal(d_no_diag, np.inf)
        collisions = int((d_no_diag < self.cfg.world.collision_distance).any(axis=1).sum())

        return dict(
            rewards=rewards.copy(),
            reward_terms=reward_terms or {},
            positions=self.positions.copy(),
            velocities=self.velocities.copy(),
            batteries=self.batteries.copy(),
            sinr_db=self.last_sinr_db.copy(),
            throughput=self.last_throughput.copy(),
            packet_loss=self.last_packet_loss.copy(),
            rssi_dbm=self.last_rssi_dbm.copy(),
            channel_mag=self.last_channel_mag.copy(),
            tx_power_dbm=self.prev_tx_dbm.copy(),
            collisions=collisions,
            all_at_goal=all_at_goal,
            truncated=truncated,
            step=self.step_count,
        )
