"""Plots of the closed-loop experiment (closed_loop_pid.py): the original C controller against the
extracted CORA automaton, each flying its own copy of the plant.

Needs only json + matplotlib (any Python), reading the result file:

    python3 tools/ha_extract/experiments/plot_closed_loop.py RESULT.json [OUT_DIR] [--show]

Writes to OUT_DIR (default: next to RESULT.json):
    gap.png          position gap per call, log scale: automaton vs C, automaton + int16 cast vs C,
                     and the ODE solver's own effect (default tolerance vs RelTol 1e-10)
    trajectory.png   x, y, z, yaw of C and the automaton
    axis_gap.png     signed per-axis position difference automaton - C, in micrometres
    outputs.png      |controller output difference| per call (thrust, roll, pitch, yaw), log scale;
                     for the cast run, roll/pitch/yaw after the int16 cast (what its mixer receives)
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

C_BLUE, HA_ORANGE, CAST_AQUA, GREY = "#257de0", "#f47230", "#00b894", "#7b8190"
FLOOR = 1e-17                                   # log plots: zero differences drawn at the floor


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.titlesize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e3e6ec", "grid.linewidth": 0.8, "axes.edgecolor": "#9aa1b0",
        "legend.frameon": False, "lines.linewidth": 1.6})


def events(R) -> list[tuple[float, str]]:
    """Scenario steps after t = 0, labelled by what changes."""
    out = []
    sc = R["scenario"]
    for prev, cur in zip(sc, sc[1:]):
        t, vec, vals = cur
        if vec != prev[1]:
            label = "velocity mode" if vec[0] == "modeVelocity" else "position hold"
        else:
            label = ", ".join(f"{k.split('.')[1]} {v:g}" for k, v in vals.items())
        out.append((t, label))
    return out


def mark_events(ax, R, label=True):
    for t, name in events(R):
        ax.axvline(t, color=GREY, lw=0.8, ls=":", zorder=0)
        if label:
            ax.annotate(name, (t, 1), xycoords=("data", "axes fraction"), xytext=(3, -2),
                        textcoords="offset points", va="top", fontsize=8, color="#5b6170")


def gap(fw, a, b) -> list[float]:
    A, B = fw[a], fw[b]
    return [math.dist([A[f"position.{c}"][k] for c in "xyz"], [B[f"position.{c}"][k] for c in "xyz"])
            for k in range(len(A["t"]))]


def floor(xs):
    return [max(x, FLOOR) for x in xs]


def plot_gap(R, out: Path):
    fw = R["fw"]
    t = fw["C"]["t"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for (a, b), col, ls, name in [
            (("HA", "C"), HA_ORANGE, "-", "automaton vs C"),
            (("HA+cast", "C"), CAST_AQUA, "-", "automaton + int16 cast vs C"),
            (("HA@default", "HA"), GREY, "--", "solver: automaton, default vs 1e-10 tolerance"),
            (("C@default", "C"), GREY, ":", "solver: C loop, default vs 1e-10 tolerance")]:
        ax.plot(t, floor(gap(fw, a, b)), color=col, ls=ls, label=name)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR, 1e-4)
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("position gap (m)")
    ax.set_title("Position gap between the two closed loops, per 1 ms call", loc="left")
    mark_events(ax, R)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "gap.png")
    return fig


def plot_trajectory(R, out: Path):
    fw = R["fw"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for ax, (key, label) in zip(axes.flat, [("position.x", "x (m)"), ("position.y", "y (m)"),
                                            ("position.z", "z (m)"), ("attitude.yaw", "yaw (deg)")]):
        ax.plot(fw["C"]["t"], fw["C"][key], color=C_BLUE, label="C")
        ax.plot(fw["HA"]["t"], fw["HA"][key], color=HA_ORANGE, ls=(0, (4, 3)), label="automaton")
        ax.set_ylabel(label)
        mark_events(ax, R, label=False)
    for ax in axes[1]:
        ax.set_xlabel("time (s)")
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("Flight of the two closed loops (firmware frame); the lines coincide at this scale",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "trajectory.png")
    return fig


def plot_axis_gap(R, out: Path):
    fw = R["fw"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for ax, c in zip(axes, "xyz"):
        for a, col, name in (("HA", HA_ORANGE, "automaton - C"), ("HA+cast", CAST_AQUA, "automaton + cast - C")):
            d = [(p - q) * 1e6 for p, q in zip(fw[a][f"position.{c}"], fw["C"][f"position.{c}"])]
            ax.plot(fw["C"]["t"], d, color=col, label=name)
        ax.axhline(0, color="#9aa1b0", lw=0.8)
        ax.set_ylabel(f"{c} difference (µm)")
        mark_events(ax, R, label=False)
    axes[0].legend(loc="upper left", fontsize=9)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Signed position difference per axis", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "axis_gap.png")
    return fig


def plot_outputs(R, out: Path):
    runs = R["runs"]
    t = [c["t"] for c in runs["C"]]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for ax, r in zip(axes.flat, ("thrust", "roll", "pitch", "yaw")):
        key = f"control->{r}"
        for a, col, name in (("HA", HA_ORANGE, "automaton vs C"), ("HA+cast", CAST_AQUA, "automaton + int16 cast vs C")):
            cast = a == "HA+cast" and r != "thrust"          # the cast acts on the way to the mixer
            d = [abs((math.trunc(p["regs"][key]) if cast else p["regs"][key]) - q["regs"][key])
                 for p, q in zip(runs[a], runs["C"])]
            if cast:            # whole counts, mostly 0: the calls that differ, as points
                hit = [(x, y) for x, y in zip(t, d) if y > 0]
                ax.plot([x for x, _ in hit], [y for _, y in hit], ".", color=col, ms=4,
                        label=f"{name} (calls that differ; others equal)")
            else:
                ax.plot(t, floor(d), color=col, lw=1.0, label=name)
        ax.set_yscale("log")
        ax.set_ylim(1e-14, 30)
        ax.axhline(1, color="#9aa1b0", lw=0.8, ls="--")
        ax.set_title(f"control->{r}", loc="left")
        mark_events(ax, R, label=False)
    for ax in axes[1]:
        ax.set_xlabel("time (s)")
    axes[0, 0].set_ylabel("|difference| (counts)")
    axes[1, 0].set_ylabel("|difference| (counts)")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Controller output difference per call (dashed: one count)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "outputs.png")
    return fig


def main(argv: list[str]) -> None:
    args = [a for a in argv if not a.startswith("--")]
    src = Path(args[0])
    out = Path(args[1]) if len(args) > 1 else src.parent
    out.mkdir(parents=True, exist_ok=True)
    R = json.loads(src.read_text())
    if "fw" not in R:
        raise SystemExit(f"{src} has no firmware-frame series; run closed_loop_pid.py --fw {src}")
    style()
    for f in (plot_gap, plot_trajectory, plot_axis_gap, plot_outputs):
        f(R, out)
    print("wrote", ", ".join(str(out / n) for n in ("gap.png", "trajectory.png", "axis_gap.png", "outputs.png")))
    if "--show" in argv:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1:])
