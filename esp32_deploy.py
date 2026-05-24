"""
esp32_deploy.py
---------------
Laptop-side DRL inference loop for the ESP32 wireless testbed.

Talks to the ESP32 over WiFi HTTP — no USB cable needed between the two laptops.
Both devices must be on the same WiFi network.

What this does every 500 ms:
  1. HTTP GET  http://<esp32-ip>/         → reads real RSSI from ESP32
  2. Builds a 19-dim observation vector
  3. Runs the trained MADDPG actor        → outputs TX power command
  4. HTTP GET  http://<esp32-ip>/power?p=XX → sends power command to ESP32
  5. Logs RSSI / power / distance to esp32_log.csv
  6. Live matplotlib plot updates in real time

Usage:
  python esp32_deploy.py --ip 192.168.x.x           # ← ESP32 IP from its Serial Monitor
  python esp32_deploy.py --ip 192.168.x.x --model results/maddpg.pt

How to find the ESP32 IP:
  Open Serial Monitor on the laptop with USB at 115200 baud.
  On boot it prints:  [wifi] connected!  IP: 192.168.x.x
  Use that IP here.
  OR open your router's device list / use the test URL below.
"""

import argparse
import json
import time
import os

import numpy as np
import torch
import urllib.request
import urllib.error
import matplotlib
matplotlib.use("MacOSX")          # live window on Mac; change to "TkAgg" on Linux
import matplotlib.pyplot as plt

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
# WiFi HTTP helpers
# ---------------------------------------------------------------------------
def http_get(url: str, timeout: float = 2.0) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        return {"error": str(e)}


def esp32_read(base_url: str) -> dict:
    return http_get(f"{base_url}/")


def esp32_set_power(base_url: str, tx_dbm: float) -> None:
    http_get(f"{base_url}/power?p={tx_dbm:.1f}")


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

    # WiFi base URL
    base_url = f"http://{args.ip}"
    print(f"[wifi] connecting to ESP32 at {base_url}")

    # Verify ESP32 is reachable before starting
    test = esp32_read(base_url)
    if "error" in test:
        print(f"[error] can't reach ESP32: {test['error']}")
        print(f"        Check the IP and that both devices are on the same WiFi.")
        return
    print(f"[wifi] ESP32 alive — RSSI={test.get('rssi')} dBm  TX={test.get('tx_dbm')} dBm")

    # State
    prev_tx_norm = 0.5
    p_min, p_max = cfg.wireless.p_min_dbm, cfg.wireless.p_max_dbm
    t_start = time.time()

    # Live plot
    plot = LivePlot()

    # CSV log
    log_file = open("esp32_log.csv", "w")
    log_file.write("time_s,rssi_dbm,commanded_tx_dbm,dist_est_m,sinr_est_db\n")

    print("\n[live] walk the ESP32 away — RSSI drops → DRL raises TX power")
    print("       Ctrl+C to stop and save\n")
    print(f"{'time':>6}  {'RSSI':>8}  {'TX cmd':>8}  {'dist est':>10}  {'SINR est':>10}")
    print("-" * 55)

    try:
        while True:
            data = esp32_read(base_url)

            if "error" in data:
                print(f"[warn] read failed: {data['error']} — retrying...")
                time.sleep(1.0)
                continue

            rssi_dbm = float(data["rssi"])
            t_now    = time.time() - t_start

            # Build observation and run actor
            obs = build_obs(rssi_dbm, prev_tx_norm, cfg)
            with torch.no_grad():
                action_raw = actor(torch.from_numpy(obs).unsqueeze(0)).numpy()[0]

            # tanh ∈ [-1,1] → normalised power ∈ [0,1] → dBm
            tx_norm = float((action_raw[0] + 1.0) / 2.0)
            tx_dbm  = p_min + tx_norm * (p_max - p_min)

            # Send power command to ESP32 over WiFi
            esp32_set_power(base_url, tx_dbm)

            # Distance estimate from path-loss inversion
            try:
                dist_est = 10 ** ((-rssi_dbm - cfg.wireless.reference_path_loss_db) /
                                  (10.0 * cfg.wireless.path_loss_exponent))
            except Exception:
                dist_est = 0.0

            sinr_est     = rssi_dbm - cfg.wireless.noise_power_dbm
            prev_tx_norm = tx_norm

            print(f"{t_now:>6.1f}s  {rssi_dbm:>6.1f} dBm  {tx_dbm:>6.1f} dBm  "
                  f"{dist_est:>8.2f} m  {sinr_est:>8.1f} dB")

            plot.update(t_now, rssi_dbm, tx_dbm, dist_est)
            log_file.write(f"{t_now:.2f},{rssi_dbm:.1f},{tx_dbm:.1f},{dist_est:.2f},{sinr_est:.1f}\n")
            log_file.flush()

            time.sleep(0.5)                         # poll every 500 ms

    except KeyboardInterrupt:
        print("\n[stop] saving...")
        plot.save("esp32_results.png")
        log_file.close()
        print("[done] esp32_log.csv  +  esp32_results.png")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip",    type=str, required=True,
                        help="ESP32 IP address e.g. 192.168.1.45")
    parser.add_argument("--model", type=str, default="results/maddpg.pt",
                        help="Path to trained checkpoint")
    args = parser.parse_args()

    # fallback model path
    if not os.path.exists(args.model):
        for fallback in ["results-1000/maddpg.pt", "results-30/maddpg.pt"]:
            if os.path.exists(fallback):
                args.model = fallback
                break

    main(args)
