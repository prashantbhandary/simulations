"""
replay_buffer.py
----------------
Vanilla fixed-capacity replay buffer for multi-agent transitions.

A single transition stores the joint observation / action / reward / next-obs
tuple — necessary for the centralised critic in MADDPG.
"""

from __future__ import annotations
from collections import deque
from typing import List, Tuple
import numpy as np


class MultiAgentReplayBuffer:
    def __init__(self, capacity: int, n_agents: int, obs_dim: int, act_dim: int):
        self.capacity = capacity
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.buffer = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.buffer)

    def push(self,
             obs: List[np.ndarray],
             actions: List[np.ndarray],
             rewards: List[float],
             next_obs: List[np.ndarray],
             done: bool) -> None:
        self.buffer.append((
            np.stack(obs).astype(np.float32),                 # (N, obs_dim)
            np.stack(actions).astype(np.float32),             # (N, act_dim)
            np.asarray(rewards, dtype=np.float32),            # (N,)
            np.stack(next_obs).astype(np.float32),            # (N, obs_dim)
            np.float32(done),
        ))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        idxs = np.random.randint(0, len(self.buffer), size=batch_size)
        batch = [self.buffer[i] for i in idxs]
        obs_b, act_b, rew_b, nobs_b, done_b = zip(*batch)
        return (
            np.stack(obs_b),                                  # (B, N, obs_dim)
            np.stack(act_b),                                  # (B, N, act_dim)
            np.stack(rew_b),                                  # (B, N)
            np.stack(nobs_b),                                 # (B, N, obs_dim)
            np.stack(done_b),                                 # (B,)
        )
