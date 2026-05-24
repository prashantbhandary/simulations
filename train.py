"""
train.py
--------
End-to-end training entry-point for the DRL-MIMO swarm simulator.

Usage:
    python train.py                 # full training + baselines + plots
    python train.py --episodes 50   # quick smoke test

What this script does:
    1. Builds the environment, MADDPG learner, and two baseline controllers.
    2. Trains MADDPG for `cfg.train.episodes` episodes, logging metrics.
    3. Evaluates DRL and both baselines on the same seeds for fair comparison.
    4. Produces all required figures (training curves, comparison bars,
       trajectory snapshot, swarm animation).
"""

from __future__ import annotations
import argparse
import os
import time
from typing import Dict, List

import numpy as np
import torch

from config import default_config
from environment import SwarmMIMOEnv
from maddpg import MADDPG
from baselines import FixedPowerController, SinrThresholdController, run_baseline
from utils import set_global_seed
from visualization import (
    plot_training_curves, plot_comparison, plot_trajectory,
    animate_episode, save_metrics_csv,
)


# ---------------------------------------------------------------------------
# A single training episode
# ---------------------------------------------------------------------------
def run_episode(env: SwarmMIMOEnv, agent: MADDPG, train: bool = True,
                noise: bool = True, record: bool = False):
    obs, info = env.reset()
    ep_reward = 0.0
    ep_throughput = 0.0
    ep_power_dbm = 0.0
    ep_packet_loss = 0.0
    ep_collisions = 0
    steps = 0
    actor_loss_acc, critic_loss_acc = 0.0, 0.0

    traj_positions: List[np.ndarray] = []
    traj_rssi: List[np.ndarray] = []

    done = False
    while not done:
        actions = agent.act(obs, explore=noise)
        next_obs, rewards, done, info = env.step(actions)

        if train:
            agent.store(obs, actions, rewards, next_obs, done)
            a_loss, c_loss = agent.learn()
            actor_loss_acc += a_loss
            critic_loss_acc += c_loss
            agent.decay_noise()

        if record:
            traj_positions.append(info["positions"].copy())
            traj_rssi.append(info["rssi_dbm"].copy())

        obs = next_obs
        ep_reward       += float(np.mean(rewards))
        ep_throughput   += float(np.mean(info["throughput"]))
        ep_power_dbm    += float(np.mean(info["tx_power_dbm"]))
        ep_packet_loss  += float(np.mean(info["packet_loss"]))
        ep_collisions   += int(info["collisions"])
        steps += 1

    metrics = dict(
        reward=ep_reward,
        throughput=ep_throughput / max(steps, 1),
        tx_power_dbm=ep_power_dbm / max(steps, 1),
        packet_loss=ep_packet_loss / max(steps, 1),
        collisions=ep_collisions,
        goal_steps=steps,
        actor_loss=actor_loss_acc / max(steps, 1),
        critic_loss=critic_loss_acc / max(steps, 1),
        all_at_goal=bool(info.get("all_at_goal", False)),
    )

    if record:
        return metrics, np.stack(traj_positions), np.stack(traj_rssi)
    return metrics


# ---------------------------------------------------------------------------
# Main entry-point
# ---------------------------------------------------------------------------
def main(args):
    cfg = default_config()
    if args.episodes is not None:
        cfg.train.episodes = args.episodes
    if args.seed is not None:
        cfg.train.seed = args.seed
    cfg.device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"

    set_global_seed(cfg.train.seed)
    os.makedirs(args.outdir, exist_ok=True)

    env = SwarmMIMOEnv(cfg=cfg, seed=cfg.train.seed)
    agent = MADDPG(n_agents=env.N, obs_dim=env.obs_dim, act_dim=env.action_dim, cfg=cfg)

    print(f"[init] device={cfg.device}  obs_dim={env.obs_dim}  act_dim={env.action_dim} "
          f"agents={env.N}  episodes={cfg.train.episodes}")

    history: Dict[str, List[float]] = {
        "reward": [], "throughput": [], "tx_power_dbm": [],
        "packet_loss": [], "collisions": [], "goal_steps": [],
        "actor_loss": [], "critic_loss": [],
    }

    # ---------------- Training loop --------------------------------------
    t_start = time.time()
    for ep in range(cfg.train.episodes):
        m = run_episode(env, agent, train=True, noise=True, record=False)
        for k in history:
            history[k].append(m[k])

        if ep % cfg.train.log_every == 0 or ep == cfg.train.episodes - 1:
            recent = lambda key: float(np.mean(history[key][-cfg.train.log_every:]))
            elapsed = time.time() - t_start
            print(f"[ep {ep:4d}] "
                  f"R={recent('reward'):7.2f}  "
                  f"Tput={recent('throughput')/1e6:6.2f} Mbps  "
                  f"P={recent('tx_power_dbm'):5.2f} dBm  "
                  f"PLR={recent('packet_loss'):.3f}  "
                  f"Col={recent('collisions'):4.1f}  "
                  f"steps={recent('goal_steps'):5.1f}  "
                  f"a={recent('actor_loss'):+.3f} c={recent('critic_loss'):+.3f}  "
                  f"t={elapsed:5.1f}s")

    # ---------------- Save model + metrics -------------------------------
    ckpt_path = os.path.join(args.outdir, "maddpg.pt")
    agent.save(ckpt_path)
    save_metrics_csv(history, os.path.join(args.outdir, "training_metrics.csv"))
    plot_training_curves(history, save_path=os.path.join(args.outdir, "training_curves.png"))

    # ---------------- Evaluation -----------------------------------------
    print("\n[eval] Rolling out DRL + baselines on fresh seeds...")
    n_eval = args.eval_episodes
    eval_seed = cfg.train.seed + 10_000

    # DRL eval
    drl_rewards, drl_tputs, drl_powers, drl_losses, drl_cols, drl_goal = [], [], [], [], [], []
    for k in range(n_eval):
        env_eval = SwarmMIMOEnv(cfg=cfg, seed=eval_seed + k)
        m = run_episode(env_eval, agent, train=False, noise=False)
        drl_rewards.append(m["reward"])
        drl_tputs.append(m["throughput"])
        drl_powers.append(m["tx_power_dbm"])
        drl_losses.append(m["packet_loss"])
        drl_cols.append(m["collisions"])
        drl_goal.append(m["goal_steps"])
    drl_metrics = dict(
        mean_reward=float(np.mean(drl_rewards)),
        mean_throughput=float(np.mean(drl_tputs)),
        mean_power_dbm=float(np.mean(drl_powers)),
        mean_packet_loss=float(np.mean(drl_losses)),
        mean_collisions=float(np.mean(drl_cols)),
        mean_goal_steps=float(np.mean(drl_goal)),
    )

    # Baselines
    fixed_ctrl = FixedPowerController(cfg, power_norm=0.5)
    thresh_ctrl = SinrThresholdController(cfg)
    env_baseline = SwarmMIMOEnv(cfg=cfg, seed=eval_seed)
    fixed_metrics  = run_baseline(env_baseline, fixed_ctrl,  n_episodes=n_eval, seed=eval_seed)
    env_baseline2 = SwarmMIMOEnv(cfg=cfg, seed=eval_seed)
    thresh_metrics = run_baseline(env_baseline2, thresh_ctrl, n_episodes=n_eval, seed=eval_seed)

    results = {
        "MADDPG":        drl_metrics,
        "FixedPower":    fixed_metrics,
        "SINR-Thresh":   thresh_metrics,
    }
    print("\n[eval results]")
    for method, m in results.items():
        print(f"  {method:<14}  "
              f"R={m['mean_reward']:7.2f}  "
              f"Tput={m['mean_throughput']/1e6:6.2f} Mbps  "
              f"P={m['mean_power_dbm']:5.2f} dBm  "
              f"PLR={m['mean_packet_loss']:.3f}  "
              f"Col={m['mean_collisions']:4.1f}  "
              f"steps={m['mean_goal_steps']:5.1f}")

    plot_comparison(results, save_path=os.path.join(args.outdir, "comparison.png"))

    # ---------------- Visualisation: trajectory + animation --------------
    env_viz = SwarmMIMOEnv(cfg=cfg, seed=eval_seed)
    m_viz, traj, rssi = run_episode(env_viz, agent, train=False, noise=False, record=True)
    plot_trajectory(traj, goal=cfg.world.goal_position, arena_size=cfg.world.arena_size,
                    save_path=os.path.join(args.outdir, "trajectory_drl.png"),
                    title="MADDPG trajectory (eval)")
    animate_episode(traj, rssi_history=rssi,
                    goal=cfg.world.goal_position,
                    arena_size=cfg.world.arena_size,
                    collision_distance=cfg.world.collision_distance,
                    save_path=os.path.join(args.outdir, "swarm_drl.gif"))

    # Baseline trajectory for side-by-side comparison
    env_viz_b = SwarmMIMOEnv(cfg=cfg, seed=eval_seed)
    obs, info = env_viz_b.reset(seed=eval_seed)
    fixed_ctrl_v = FixedPowerController(cfg, power_norm=0.5)
    traj_b = [info["positions"].copy()]
    done = False
    while not done:
        a = fixed_ctrl_v.act(obs, info)
        obs, _, done, info = env_viz_b.step(a)
        traj_b.append(info["positions"].copy())
    plot_trajectory(np.stack(traj_b), goal=cfg.world.goal_position,
                    arena_size=cfg.world.arena_size,
                    save_path=os.path.join(args.outdir, "trajectory_fixed.png"),
                    title="Fixed-power baseline trajectory")

    print(f"\n[done] artefacts -> {args.outdir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=None,
                        help="Override cfg.train.episodes")
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--outdir", type=str, default="results")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA available")
    parser.add_argument("--goal", type=float, nargs=2, metavar=("X", "Y"),
                        default=None, help="Goal position e.g. --goal 25 25")
    parser.add_argument("--agents", type=int, default=None,
                        help="Number of robots e.g. --agents 5")
    args = parser.parse_args()

    if args.goal is not None:
        from config import WorldConfig
        WorldConfig.goal_position = tuple(args.goal)          # patched before Config built
    if args.agents is not None:
        from config import WorldConfig
        WorldConfig.n_agents = args.agents
    main(args)
