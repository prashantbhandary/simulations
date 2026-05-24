"""
visualization.py
----------------
Plotting + animation utilities for the swarm / wireless simulator.

All functions are pure with respect to data — they take pre-computed
trajectories or metric histories and emit matplotlib figures.  Nothing here
interacts with the DRL training loop directly, which keeps the pipeline
testable in headless CI.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Sequence

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")                                                # headless-safe default
import matplotlib.pyplot as plt
import matplotlib.animation as animation


# ---------------------------------------------------------------------------
# Plot 1: training curves
# ---------------------------------------------------------------------------
def plot_training_curves(metrics: Dict[str, Sequence[float]],
                         save_path: str = "training_curves.png") -> None:
    """metrics: dict of {name: list of per-episode values}"""
    n = len(metrics)
    fig, axes = plt.subplots(n, 1, figsize=(8, 2.4 * n), squeeze=False)
    for ax, (name, series) in zip(axes[:, 0], metrics.items()):
        ax.plot(series)
        ax.set_title(name)
        ax.set_xlabel("Episode")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 2: DRL vs baselines bar plot
# ---------------------------------------------------------------------------
def plot_comparison(results: Dict[str, Dict[str, float]],
                    save_path: str = "comparison.png") -> None:
    """
    results: {method_name: {metric_name: value}}
    Produces a grouped bar chart, one subplot per metric.
    """
    methods = list(results.keys())
    metric_names = list(next(iter(results.values())).keys())

    fig, axes = plt.subplots(1, len(metric_names),
                             figsize=(3.2 * len(metric_names), 3.4), squeeze=False)
    colors = plt.cm.tab10.colors
    for k, m in enumerate(metric_names):
        ax = axes[0, k]
        vals = [results[mth][m] for mth in methods]
        ax.bar(methods, vals, color=colors[:len(methods)])
        ax.set_title(m)
        ax.tick_params(axis='x', rotation=20)
        ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 3: swarm trajectory snapshot
# ---------------------------------------------------------------------------
def plot_trajectory(trajectory: np.ndarray,
                    goal: Sequence[float],
                    arena_size: float,
                    save_path: str = "trajectory.png",
                    title: str = "Swarm trajectory") -> None:
    """
    trajectory: ndarray of shape (T, N, 2)
    """
    T, N, _ = trajectory.shape
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = plt.cm.tab10.colors

    for i in range(N):
        ax.plot(trajectory[:, i, 0], trajectory[:, i, 1],
                color=colors[i % 10], alpha=0.7, label=f"Robot {i}")
        ax.scatter(trajectory[0, i, 0], trajectory[0, i, 1],
                   color=colors[i % 10], marker="o", s=80, edgecolor="black")
        ax.scatter(trajectory[-1, i, 0], trajectory[-1, i, 1],
                   color=colors[i % 10], marker="X", s=100, edgecolor="black")

    ax.scatter(goal[0], goal[1], color="red", marker="*", s=300,
               edgecolor="black", label="Goal", zorder=5)
    half = arena_size / 2.0
    ax.set_xlim(-half, half + arena_size)
    ax.set_ylim(-half, half + arena_size)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Animation: swarm movement + communication links + collisions
# ---------------------------------------------------------------------------
def animate_episode(trajectory: np.ndarray,
                    rssi_history: Optional[np.ndarray],
                    goal: Sequence[float],
                    arena_size: float,
                    collision_distance: float,
                    save_path: str = "swarm.gif",
                    rssi_threshold_dbm: float = -85.0,
                    fps: int = 10) -> None:
    """
    trajectory:   (T, N, 2)
    rssi_history: (T, N, N)  RSSI in dBm  (optional — set None to disable links)
    """
    T, N, _ = trajectory.shape
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = plt.cm.tab10.colors

    half = arena_size / 2.0
    ax.set_xlim(-half, half + arena_size)
    ax.set_ylim(-half, half + arena_size)
    ax.set_aspect("equal")
    ax.set_title("Swarm + wireless links")
    ax.grid(True, alpha=0.3)
    ax.scatter(goal[0], goal[1], color="red", marker="*", s=300,
               edgecolor="black", zorder=5, label="Goal")

    scatters = [ax.scatter([], [], color=colors[i % 10], s=80,
                            edgecolor="black", label=f"Robot {i}") for i in range(N)]
    link_lines: List[plt.Line2D] = []                                   # rebuilt each frame
    collision_circles: List[plt.Circle] = []
    txt = ax.text(-half + 1, half + arena_size - 3, "", fontsize=10)

    ax.legend(loc="lower right", fontsize=8)

    def init():
        for s in scatters:
            s.set_offsets(np.empty((0, 2)))
        return scatters

    def update(frame: int):
        nonlocal link_lines, collision_circles

        for line in link_lines:
            line.remove()
        link_lines = []
        for c in collision_circles:
            c.remove()
        collision_circles = []

        for i in range(N):
            scatters[i].set_offsets(trajectory[frame, i, :])

        # Draw inter-robot communication links — alpha modulated by RSSI strength.
        if rssi_history is not None:
            R = rssi_history[frame]
            for i in range(N):
                for j in range(i + 1, N):
                    rssi_ij = max(R[i, j], R[j, i])
                    if rssi_ij > rssi_threshold_dbm:
                        alpha = float(np.clip((rssi_ij + 100.0) / 50.0, 0.05, 1.0))
                        line, = ax.plot(
                            [trajectory[frame, i, 0], trajectory[frame, j, 0]],
                            [trajectory[frame, i, 1], trajectory[frame, j, 1]],
                            color="green", alpha=alpha, linewidth=1.2)
                        link_lines.append(line)

        # Highlight collisions
        for i in range(N):
            for j in range(i + 1, N):
                d = np.linalg.norm(trajectory[frame, i] - trajectory[frame, j])
                if d < collision_distance:
                    mid = (trajectory[frame, i] + trajectory[frame, j]) / 2.0
                    c = plt.Circle(mid, collision_distance,
                                   color="red", alpha=0.3, zorder=4)
                    ax.add_patch(c)
                    collision_circles.append(c)

        txt.set_text(f"step {frame}/{T-1}")
        return scatters + link_lines + collision_circles + [txt]

    anim = animation.FuncAnimation(fig, update, init_func=init,
                                   frames=T, interval=1000 // fps, blit=False)
    try:
        anim.save(save_path, writer="pillow", fps=fps)
    except Exception as e:
        # Most common failure on minimal installs is missing ffmpeg / pillow extras.
        print(f"[viz] anim.save failed ({e}); falling back to first-frame PNG.")
        update(0)
        fig.savefig(save_path.replace(".gif", ".png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Convenience: write a CSV of episode metrics
# ---------------------------------------------------------------------------
def save_metrics_csv(metrics: Dict[str, Sequence[float]],
                     save_path: str) -> None:
    keys = list(metrics.keys())
    n = len(next(iter(metrics.values())))
    with open(save_path, "w") as f:
        f.write(",".join(["episode"] + keys) + "\n")
        for i in range(n):
            row = [str(i)] + [f"{metrics[k][i]:.6f}" for k in keys]
            f.write(",".join(row) + "\n")
