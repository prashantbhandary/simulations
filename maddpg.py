"""
maddpg.py
---------
Multi-Agent Deep Deterministic Policy Gradient (Lowe et al., 2017).

Layout:
    Actor_i  : obs_i -> action_i              (decentralised execution)
    Critic_i : (obs_1..N, act_1..N) -> Q_i    (centralised training)

Per-agent target networks are Polyak-averaged after every update.
Exploration noise is a per-agent Ornstein-Uhlenbeck process.
"""

from __future__ import annotations
from typing import List, Tuple
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from replay_buffer import MultiAgentReplayBuffer


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------
class Actor(nn.Module):
    """Maps a single agent's observation to a bounded continuous action."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.head = nn.Linear(hidden, act_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # tanh -> [-1, 1]; we rescale the first dim (tx power) to [0,1] outside.
        return torch.tanh(self.head(self.net(obs)))


class Critic(nn.Module):
    """Centralised Q-net: takes the joint obs and joint action."""

    def __init__(self, total_obs_dim: int, total_act_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(total_obs_dim + total_act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, joint_obs: torch.Tensor, joint_act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([joint_obs, joint_act], dim=-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# Ornstein-Uhlenbeck noise — temporally correlated exploration
# ---------------------------------------------------------------------------
class OUNoise:
    def __init__(self, dim: int, sigma: float = 0.2, theta: float = 0.15, dt: float = 1e-1):
        self.dim, self.sigma, self.theta, self.dt = dim, sigma, theta, dt
        self.state = np.zeros(dim, dtype=np.float32)

    def reset(self) -> None:
        self.state[:] = 0.0

    def sample(self) -> np.ndarray:
        dx = -self.theta * self.state * self.dt + \
              self.sigma * np.sqrt(self.dt) * np.random.standard_normal(self.dim)
        self.state = self.state + dx
        return self.state.astype(np.float32)


# ---------------------------------------------------------------------------
# MADDPG agent — bundles per-agent actor + centralised critic + targets
# ---------------------------------------------------------------------------
class MADDPGAgent:
    def __init__(self, agent_id: int, obs_dim: int, act_dim: int, n_agents: int, cfg: Config):
        self.id = agent_id
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        self.actor  = Actor(obs_dim, act_dim, cfg.train.hidden_dim).to(self.device)
        self.critic = Critic(obs_dim * n_agents, act_dim * n_agents,
                             cfg.train.hidden_dim).to(self.device)
        self.actor_target  = copy.deepcopy(self.actor).eval()
        self.critic_target = copy.deepcopy(self.critic).eval()

        for p in list(self.actor_target.parameters()) + list(self.critic_target.parameters()):
            p.requires_grad = False

        self.actor_optim  = torch.optim.Adam(self.actor.parameters(),  lr=cfg.train.actor_lr)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=cfg.train.critic_lr)

        self.noise = OUNoise(act_dim, sigma=cfg.train.noise_sigma)
        self.noise_sigma = cfg.train.noise_sigma

    # ----- action selection (decentralised) ---------------------------------
    def select_action(self, obs: np.ndarray, explore: bool = True) -> np.ndarray:
        with torch.no_grad():
            o = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
            a = self.actor(o).cpu().numpy()[0]                       # tanh output, in [-1, 1]
        if explore:
            a = a + self.noise.sample() * self.noise_sigma
        a = np.clip(a, -1.0, 1.0)
        # Convention: action[0] is tx power in [0,1]; remap from tanh-space.
        action_env = a.copy()
        action_env[0] = (a[0] + 1.0) / 2.0
        return action_env

    def decay_noise(self) -> None:
        self.noise_sigma = max(self.cfg.train.noise_min,
                               self.noise_sigma * self.cfg.train.noise_decay)


# ---------------------------------------------------------------------------
# MADDPG controller — orchestrates all N agents + the joint replay buffer
# ---------------------------------------------------------------------------
class MADDPG:
    def __init__(self, n_agents: int, obs_dim: int, act_dim: int, cfg: Config):
        self.cfg = cfg
        self.N = n_agents
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = torch.device(cfg.device)

        self.agents: List[MADDPGAgent] = [
            MADDPGAgent(i, obs_dim, act_dim, n_agents, cfg) for i in range(n_agents)
        ]
        self.buffer = MultiAgentReplayBuffer(cfg.train.buffer_size, n_agents, obs_dim, act_dim)
        self._learn_steps = 0

    # ----- environment interface --------------------------------------------
    def act(self, obs_list: List[np.ndarray], explore: bool = True) -> List[np.ndarray]:
        return [agent.select_action(obs_list[i], explore) for i, agent in enumerate(self.agents)]

    def store(self, obs, actions, rewards, next_obs, done):
        # We store actions in tanh-space so that critic / actor losses are internally consistent.
        tanh_actions = [a.copy() for a in actions]
        for a in tanh_actions:
            a[0] = a[0] * 2.0 - 1.0                                  # [0,1] -> [-1,1]
        self.buffer.push(obs, tanh_actions, rewards, next_obs, done)

    def decay_noise(self) -> None:
        for ag in self.agents:
            ag.decay_noise()

    # ----- learning step ----------------------------------------------------
    def learn(self) -> Tuple[float, float]:
        if len(self.buffer) < self.cfg.train.batch_size:
            return 0.0, 0.0

        obs_b, act_b, rew_b, nobs_b, done_b = self.buffer.sample(self.cfg.train.batch_size)
        B, N = obs_b.shape[:2]
        device = self.device

        obs_t  = torch.from_numpy(obs_b).to(device)                  # (B, N, obs_dim)
        act_t  = torch.from_numpy(act_b).to(device)                  # (B, N, act_dim)
        rew_t  = torch.from_numpy(rew_b).to(device)                  # (B, N)
        nobs_t = torch.from_numpy(nobs_b).to(device)
        done_t = torch.from_numpy(done_b).to(device)                 # (B,)

        joint_obs   = obs_t.reshape(B, -1)
        joint_act   = act_t.reshape(B, -1)
        joint_nobs  = nobs_t.reshape(B, -1)

        # Pre-compute target next-actions for ALL agents (decentralised).
        with torch.no_grad():
            next_actions = torch.stack([
                self.agents[i].actor_target(nobs_t[:, i, :]) for i in range(N)
            ], dim=1)                                                # (B, N, act_dim)
            joint_next_act = next_actions.reshape(B, -1)

        total_actor_loss = 0.0
        total_critic_loss = 0.0

        for i, agent in enumerate(self.agents):
            # ----- Critic update --------------------------------------------
            with torch.no_grad():
                q_next = agent.critic_target(joint_nobs, joint_next_act)
                target_q = rew_t[:, i] + self.cfg.train.gamma * (1.0 - done_t) * q_next

            q_pred = agent.critic(joint_obs, joint_act)
            critic_loss = F.mse_loss(q_pred, target_q)

            agent.critic_optim.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(agent.critic.parameters(), self.cfg.train.grad_clip)
            agent.critic_optim.step()

            # ----- Actor update ---------------------------------------------
            # Replace agent i's action in the joint action with the current actor
            # policy (others kept at sampled actions). This is the standard MADDPG trick.
            cur_actions = act_t.clone()
            cur_actions[:, i, :] = agent.actor(obs_t[:, i, :])
            joint_cur_act = cur_actions.reshape(B, -1)

            actor_loss = -agent.critic(joint_obs, joint_cur_act).mean()

            agent.actor_optim.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(agent.actor.parameters(), self.cfg.train.grad_clip)
            agent.actor_optim.step()

            total_critic_loss += float(critic_loss.item())
            total_actor_loss  += float(actor_loss.item())

            # ----- Polyak target update -------------------------------------
            self._soft_update(agent.actor_target,  agent.actor)
            self._soft_update(agent.critic_target, agent.critic)

        self._learn_steps += 1
        return total_actor_loss / N, total_critic_loss / N

    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        tau = self.cfg.train.tau
        with torch.no_grad():
            for tp, sp in zip(target.parameters(), source.parameters()):
                tp.data.mul_(1.0 - tau).add_(tau * sp.data)

    # ----- checkpoint -------------------------------------------------------
    def save(self, path: str) -> None:
        torch.save({
            f"agent_{i}": {
                "actor":  ag.actor.state_dict(),
                "critic": ag.critic.state_dict(),
            } for i, ag in enumerate(self.agents)
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        for i, ag in enumerate(self.agents):
            ag.actor.load_state_dict(ckpt[f"agent_{i}"]["actor"])
            ag.critic.load_state_dict(ckpt[f"agent_{i}"]["critic"])
            ag.actor_target  = copy.deepcopy(ag.actor).eval()
            ag.critic_target = copy.deepcopy(ag.critic).eval()
