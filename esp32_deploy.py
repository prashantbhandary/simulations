"""
esp32_deploy.py
---------------
Laptop-side DRL inference loop for the ESP32 wireless testbed.

What this does:
  1. Connects to the ESP32 over USB serial
  2. Reads RSSI every 500 ms (as you physically walk the ESP32 away)
  3. Builds an observation vector compatible with the trained actor
  4. Runs the trained MADDPG actor (agent 0) to pick TX power
  5. Sends the power command back to the ESP32
  6. Logs everything and plots live RSSI vs commanded TX power

Usage:
  pip install pyserial matplotlib
  python esp32_deploy.py                        # auto-detect serial port
  python esp32_deploy.py --port /dev/tty.usbserial-XXXX
  python esp32_deploy.py --port /dev/tty.usbserial-XXXX --model results/maddpg.pt

Finding your port (run BEFORE plugging in ESP32, then after — new port is your ESP32):
  ls /dev/tty.usb*     (Mac)
  ls /dev/ttyUSB*      (Linux)
"""

import argparse
import json
import time
import glob
import sys
import os

import numpy as np
import torch
import serial
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from maddpg import Actor
from config  import default_config


# ---------------------------------------------------------------------------
# Build a 19-dim obs from the real RSSI reading
# Layout must match SwarmMIMOEnv._build_observations() exactly.
# ---------------------------------------------------------------------------
def build_obs(rssi_dbm: float, prev_tx_norm: float, cfg) -> np.ndarray:
    """
    We only have one real measurement (RSSI). Everything else is zeroed
    or given a neutral default.

    Index map (obs_dim = 19 for N=3):
        0,1   own position       → (0, 0)  unknown
        2,3   own velocity       → (0, 0)  stationary
        4,5   goal vector        → (0, 0)  not relevant
        6-10  neighbour-0 feats  → (0, 0, dist_est, |h|=1, rssi_norm)
        11-15 neighbour-1 feats  → all 0  (no second neighbour in real test)
        16    SINR estimate      → derived from RSSI
        17    battery            → 1.0 (full)
        18    prev TX power      → prev_tx_norm
    """
    obs = np.zeros(19, dtype=np.float32)

    # RSSI normalisation (environment uses (rssi + 120) / 120)
    rssi_norm = (rssi_dbm + 120.0) / 120.0

    # Rough distance estimate via path-loss inversion:
    #   RSSI ≈ -PL(d0) - 10*alpha*log10(d)   =>  d = 10^((-rssi - pl_d0) / (10*alpha))
    pl_d0  = cfg.wireless.reference_path_loss_db
    alpha  = cfg.wireless.path_loss_exponent
    try:
        dist_est = 10 ** ((-rssi_dbm - pl_d0) / (10.0 * alpha))
    except Exception:
        dist_est = 1.0
    dist_norm = float(np.clip(dist_est / cfg.world.arena_size, 0.0, 1.0))

    # SINR estimate: noise floor ~ -90 dBm
    noise_floor_dbm = cfg.wireless.noise_power_dbm
    sinr_db = rssi_dbm - noise_floor_dbm
    sinr_norm = sinr_db / 30.0

    # Fill observation vector
    obs[8]  = dist_norm     # distance to "neighbour 0" (the ESP32 peer)
    obs[9]  = 1.0           # |h| unknown → assume 1
    obs[10] = rssi_norm     # RSSI of neighbour 0
    obs[16] = sinr_norm     # own SINR estimate
    obs[17] = 1.0           # battery (assume full for this test)
    obs[18] = prev_tx_norm  # previous TX power

    return obs


# ---------------------------------------------------------------------------
# Auto-detect ESP32 serial port (Mac/Linux)
# ---------------------------------------------------------------------------
def find_esp32_port() -> str:
    candidates = (
        glob.glob("/dev/tty.usbserial-*") +
        glob.glob("/dev/ttyUSB*") +
        glob.glob("/dev/tty.SLAB_USBtoUART*") +
        glob.glob("/dev/tty.wchusbserial*")
    )
    if candidates:
        print(f"[serial] auto-detected port: {candidates[0]}")
        return candidates[0]
    raise RuntimeError(
        "No ESP32 port found. Plug in USB and run:\n"
        "  ls /dev/tty.usb*    (Mac)\n"
        "  ls /dev/ttyUSB*     (Linux)\n"
        "Then pass --port /dev/tty.XXXX"
    )


# ---------------------------------------------------------------------------
# Live plot — updates every reading
# ---------------------------------------------------------------------------
class LivePlot:
    def __init__(self, max_points: int = 120):
        self.max_points = max_points
        self.times:    list = []
        self.rssi:     list = []
        self.tx_power: list = []
        self.dist_est: list = []

        plt.ion()
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(9, 5))
        self.fig.suptitle("ESP32 Real-Time DRL Channel Optimization", fontsize=12)

        self.line_rssi,  = self.ax1.plot([], [], "b-o", ms=4, label="RSSI (dBm)")
        self.line_power, = self.ax1.plot([], [], "r-s", ms=4, label="DRL TX power (dBm)")
        self.ax1.set_ylabel("dBm")
        self.ax1.legend(loc="upper right")
        self.ax1.grid(True, alpha=0.3)
        self.ax1.set_title("Walk ESP32 away → RSSI drops → DRL raises TX power")

        self.line_dist,  = self.ax2.plot([], [], "g-^", ms=4, label="Est. distance (m)")
        self.ax2.set_ylabel("metres")
        self.ax2.set_xlabel("time (s)")
        self.ax2.legend(loc="upper left")
        self.ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def update(self, t: float, rssi: float, tx_power: float, dist: float):
        self.times.append(t)
        self.rssi.append(rssi)
        self.tx_power.append(tx_power)
        self.dist_est.append(dist)

        # Keep only the last N points
        if len(self.times) > self.max_points:
            self.times    = self.times[-self.max_points:]
            self.rssi     = self.rssi[-self.max_points:]
            self.tx_power = self.tx_power[-self.max_points:]
            self.dist_est = self.dist_est[-self.max_points:]

        t0 = self.times[0]
        xs = [t - t0 for t in self.times]

        self.line_rssi.set_data(xs,  self.rssi)
        self.line_power.set_data(xs, self.tx_power)
        self.line_dist.set_data(xs,  self.dist_est)

        for ax in (self.ax1, self.ax2):
            ax.relim()
            ax.autoscale_view()

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def save(self, path: str = "esp32_results.png"):
        plt.ioff()
        self.fig.savefig(path, dpi=130)
        print(f"[plot] saved → {path}")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main(args):
    cfg = default_config()

    # Load trained actor (agent 0 — the power-control policy)
    print(f"[model] loading actor from {args.model}")
    ckpt = torch.load(args.model, map_location="cpu")
    actor = Actor(obs_dim=cfg.train.hidden_dim,  # will be overridden below
                  act_dim=3,
                  hidden=cfg.train.hidden_dim)

    # Infer obs_dim from the saved weight shape
    first_weight = ckpt["agent_0"]["actor"]["net.0.weight"]
    obs_dim_real = first_weight.shape[1]
    actor = Actor(obs_dim=obs_dim_real, act_dim=3, hidden=cfg.train.hidden_dim)
    actor.load_state_dict(ckpt["agent_0"]["actor"])
    actor.eval()
    print(f"[model] actor loaded  (obs_dim={obs_dim_real})")

    # Serial port
    port = args.port if args.port else find_esp32_port()
    print(f"[serial] opening {port} @ 115200 baud")
    ser = serial.Serial(port, 115200, timeout=2)
    time.sleep(2)                                  # let ESP32 boot / flush buffer
    ser.reset_input_buffer()

    # State
    prev_tx_norm = 0.5
    p_min, p_max = cfg.wireless.p_min_dbm, cfg.wireless.p_max_dbm
    t_start = time.time()

    # Live plot
    plot = LivePlot()

    # CSV log
    log_path = "esp32_log.csv"
    log_file = open(log_path, "w")
    log_file.write("time_s,rssi_dbm,commanded_tx_dbm,dist_est_m,sinr_est_db\n")

    print("\n[live] reading from ESP32 — physically walk it away to test channel response")
    print("       Ctrl+C to stop and save plot\n")
    print(f"{'time':>6}  {'RSSI':>8}  {'TX cmd':>8}  {'dist est':>10}  {'SINR est':>10}")
    print("-" * 55)

    try:
        while True:
            raw = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw:
                continue

            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if "rssi" not in data:
                continue                            # skip status/ack lines

            rssi_dbm = float(data["rssi"])
            t_now    = time.time() - t_start

            # Build observation and run actor
            obs = build_obs(rssi_dbm, prev_tx_norm, cfg)
            with torch.no_grad():
                action_raw = actor(torch.from_numpy(obs).unsqueeze(0)).numpy()[0]

            # action[0] from tanh ∈ [-1,1] → normalised power ∈ [0,1]
            tx_norm   = float((action_raw[0] + 1.0) / 2.0)
            tx_dbm    = p_min + tx_norm * (p_max - p_min)

            # Send command to ESP32
            cmd = json.dumps({"set_power": round(tx_dbm, 1)}) + "\n"
            ser.write(cmd.encode())

            # Estimated distance
            try:
                dist_est = 10 ** ((-rssi_dbm - cfg.wireless.reference_path_loss_db) /
                                  (10.0 * cfg.wireless.path_loss_exponent))
            except Exception:
                dist_est = 0.0

            sinr_est = rssi_dbm - cfg.wireless.noise_power_dbm

            prev_tx_norm = tx_norm

            # Console
            print(f"{t_now:>6.1f}s  {rssi_dbm:>6.1f} dBm  {tx_dbm:>6.1f} dBm  "
                  f"{dist_est:>8.2f} m  {sinr_est:>8.1f} dB")

            # Plot + log
            plot.update(t_now, rssi_dbm, tx_dbm, dist_est)
            log_file.write(f"{t_now:.2f},{rssi_dbm:.1f},{tx_dbm:.1f},{dist_est:.2f},{sinr_est:.1f}\n")
            log_file.flush()

    except KeyboardInterrupt:
        print("\n[stop] saving results...")
        plot.save("esp32_results.png")
        log_file.close()
        ser.close()
        print(f"[done] log → esp32_log.csv  |  plot → esp32_results.png")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",  type=str, default=None,
                        help="Serial port, e.g. /dev/tty.usbserial-XXXX")
    parser.add_argument("--model", type=str, default="results-1000/maddpg.pt",
                        help="Path to trained checkpoint")
    args = parser.parse_args()

    # fallback model path
    if not os.path.exists(args.model):
        for fallback in ["results/maddpg.pt", "results-30/maddpg.pt"]:
            if os.path.exists(fallback):
                args.model = fallback
                break

    main(args)
