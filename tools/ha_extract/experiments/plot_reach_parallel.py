"""Plots of reach_parallel_pid.py: the reachable set of the parallel closed loop (CORA reach) as
bounds over time, with the simulations from points of the initial set.

    python3 tools/ha_extract/experiments/plot_reach_parallel.py RESULT.json [OUT_DIR] [--show]

Writes reach_tubes.png (plant states, findeoms coordinates: room frame z down, ZYX Euler angles)
and reach_controller.png (controller outputs and the width of the sets over time).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

TUBE, BOUND, SIM = "#cfe0f5", "#257de0", "#f47230"


def series(R, name, scale=1.0):
    i = R["names"].index(name)
    vs = R["visits"]
    t = [v["t"] for v in vs]
    lo = [v["lo"][i] * scale for v in vs]
    hi = [v["hi"][i] * scale for v in vs]
    tlo = [v["tube_lo"][i] * scale for v in vs]
    thi = [v["tube_hi"][i] * scale for v in vs]
    return t, lo, hi, tlo, thi, i


def panel(ax, R, name, label, scale=1.0):
    t, lo, hi, tlo, thi, i = series(R, name, scale)
    T = R["T"]
    for k in range(len(t)):                         # hull over the hold after each call
        if tlo[k] == tlo[k]:
            ax.fill_between([t[k], t[k] + T], tlo[k], thi[k], color=TUBE, lw=0, step="pre")
    ax.plot(t, lo, color=BOUND, lw=1.2, label="reach set at each call")
    ax.plot(t, hi, color=BOUND, lw=1.2)
    for s in R["sims"]:
        ax.plot([c["t"] for c in s["calls"]], [c["x"][i] * scale for c in s["calls"]], color=SIM,
                lw=0.6, alpha=0.5)
    ax.set_ylabel(label)
    ax.grid(color="#e3e6ec")


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    src = Path(args[0])
    out = Path(args[1]) if len(args) > 1 else src.parent
    out.mkdir(parents=True, exist_ok=True)
    R = json.loads(src.read_text())
    deg = 180 / math.pi
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    for ax, (nm, lab, sc) in zip(axes.flat, [
            ("plant.o1", "o1 (m)", 1), ("plant.o2", "o2 (m)", 1), ("plant.o3", "o3, down (m)", 1),
            ("plant.hr", "roll hr (deg)", deg), ("plant.hp", "pitch hp (deg)", deg), ("plant.hy", "yaw hy (deg)", deg)]):
        panel(ax, R, nm, lab, sc)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    axes[0, 0].plot([], [], color=SIM, lw=0.8, label=f"{len(R['sims'])} simulations from the initial set")
    axes[0, 0].fill_between([], [], [], color=TUBE, label="hull over each 1 ms hold")
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle(f"Reachable set of the closed loop (CORA reach, {R['calls']} calls); "
                 f"checks {R['checked']}, violations {len(R['violations'])}", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "reach_tubes.png", dpi=150)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for ax, nm in zip(axes.flat[:3], ("control->thrust", "control->roll", "control->pitch")):
        panel(ax, R, nm, nm)
    ax = axes.flat[3]
    vs = R["visits"]
    for nm, col in (("plant.o1", "#257de0"), ("plant.o3", "#00b894"), ("plant.hr", "#f47230")):
        i = R["names"].index(nm)
        ax.plot([v["t"] for v in vs], [(v["hi"][i] - v["lo"][i]) for v in vs], color=col, label=f"width of {nm}")
    ax.set_yscale("log")
    ax.set_ylabel("width of the set")
    ax.legend(fontsize=8)
    ax.grid(color="#e3e6ec")
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out / "reach_controller.png", dpi=150)
    print("wrote", out / "reach_tubes.png", out / "reach_controller.png")
    if "--show" in argv:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1:])
