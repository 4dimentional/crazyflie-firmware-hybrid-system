"""Plot firmware-frame x/y/z bounds and check them against affine propagation."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
import numpy as np


def main(directory: Path):
    result = json.loads((directory / "result.json").read_text())
    reference = np.load(directory / "affine_reference.npz")
    visits = result["visits"]
    indices = [result["names"].index("plant.o" + str(i)) for i in (1, 2, 3)]
    signs = np.array([1, -1, -1])

    def convert(lo, hi):
        a, b = np.asarray(lo)[:, indices] * signs, np.asarray(hi)[:, indices] * signs
        return np.minimum(a, b), np.maximum(a, b)

    times = np.asarray([v["t"] for v in visits])
    end_times = np.asarray(result["end_t"])
    point_lo, point_hi = convert([v["lo"] for v in visits], [v["hi"] for v in visits])
    tube_lo, tube_hi = convert([v["tube_lo"] for v in visits], [v["tube_hi"] for v in visits])
    end_lo, end_hi = convert(result["end_lo"], result["end_hi"])
    duration = result["duration_s"]
    if not np.all(np.isfinite(tube_lo)) or not np.all(np.isfinite(tube_hi)):
        raise ValueError("Reach bounds contain NaN or infinity")
    if abs(np.nanmax(end_times) - duration) > 1e-7:
        raise ValueError(f"Reach run did not end at {duration}: {np.nanmax(end_times)}")
    # CORA records the beginning and endpoint of each visit. The reference
    # retains every initial generator and samples at the same 0.25 ms step.
    reference_lo = np.column_stack([np.interp(times, reference["t"], reference["lo"][:, j]) for j in range(3)])
    reference_hi = np.column_stack([np.interp(times, reference["t"], reference["hi"][:, j]) for j in range(3)])
    excess = np.maximum(point_lo - reference_lo, reference_hi - point_hi)
    finite = np.isfinite(excess)
    outside = np.argwhere(finite & (excess > 1e-7))
    max_excess = float(np.max(excess[finite])) if finite.any() else float("nan")
    tube_index = np.clip(np.searchsorted(times, reference["t"] + 1e-10, side="right") - 1,
                         0, len(times) - 1)
    tube_excess = np.maximum(tube_lo[tube_index] - reference["lo"],
                             reference["hi"] - tube_hi[tube_index])
    tube_outside = np.argwhere(tube_excess > 1e-7)
    violation_times = []
    for message in result["violations"]:
        match = re.search(r"visit (\d+)", message)
        if match:
            i = int(match.group(1)) - 1
            violation_times.append(float(times[i]))
    first_violation = min(violation_times) if violation_times else None
    last = int(np.nanargmax(end_times))
    final_lo, final_hi = end_lo[last], end_hi[last]
    global_lo, global_hi = np.min(tube_lo, axis=0), np.max(tube_hi, axis=0)
    summary = {
        "duration_s": duration, "time_step_s": result.get("reach_time_step_s", result["T"] / 4),
        "reach_seconds": result["reach_time_s"], "time_point_sets": len(visits),
        "nominal_checks": result["checked"], "nominal_violations": len(result["violations"]),
        "first_violation_visit_start_s": first_violation,
        "affine_reference_position_comparisons": int(finite.sum()),
        "affine_reference_outside_count": len(outside), "maximum_reference_excess_m": max_excess,
        "affine_reference_tube_comparisons": int(tube_excess.size),
        "affine_reference_tube_outside_count": len(tube_outside),
        "maximum_reference_tube_excess_m": float(np.max(tube_excess)),
        "position_frame": "firmware x/y/z, z up; metres",
        "final_time_s": float(end_times[last]), "final_lo_m": final_lo.tolist(),
        "final_hi_m": final_hi.tolist(), "whole_horizon_lo_m": global_lo.tolist(),
        "whole_horizon_hi_m": global_hi.tolist(),
        "scope": "CORA enclosure of hover-linearized nominal-branch model; nonlinear and quantization errors excluded",
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    with (directory / "position_bounds.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["t_start_s", "t_end_s", "x_min_m", "x_max_m", "y_min_m", "y_max_m", "z_min_m", "z_max_m"])
        for i in range(len(times)):
            writer.writerow([times[i], min(end_times[i], duration),
                             *[v for j in range(3) for v in (tube_lo[i, j], tube_hi[i, j])]])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.4), sharex=True)
    colors = ["#2563eb", "#0d9488", "#7c3aed"]
    targets = [0, 0, 0.5]
    for j, ax in enumerate(axes):
        vertices = [[(times[i], tube_lo[i, j]), (min(end_times[i], duration), tube_lo[i, j]),
                     (min(end_times[i], duration), tube_hi[i, j]), (times[i], tube_hi[i, j])]
                    for i in range(len(times)) if end_times[i] >= times[i]]
        ax.add_collection(PolyCollection(vertices, facecolors=colors[j], edgecolors="none", alpha=0.23))
        ax.plot(times, point_lo[:, j], color=colors[j], lw=1.2)
        ax.plot(times, point_hi[:, j], color=colors[j], lw=1.2)
        ax.axhline(targets[j], color="#64748b", ls="--", lw=0.9)
        if first_violation is not None:
            ax.axvspan(first_violation, duration, color="#f59e0b", alpha=0.09)
        ax.set_ylabel(f"{'xyz'[j]} (m)")
        pad = max((global_hi[j] - global_lo[j]) * 0.09, 0.004)
        ax.set_ylim(global_lo[j] - pad, global_hi[j] + pad)
        ax.grid(color="#e2e8f0", lw=0.7)
        ax.text(0.985, 0.94, f"t = 3 s: [{final_lo[j]:.5f}, {final_hi[j]:.5f}] m",
                transform=ax.transAxes, ha="right", va="top", fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    axes[-1].set_xlabel("Time (s)")
    axes[-1].set_xlim(0, duration)
    axes[0].legend(handles=[Patch(facecolor=colors[0], alpha=0.23, label="CORA reachable tube"),
                           plt.Line2D([], [], color="#64748b", ls="--", label="Setpoint")],
                   loc="lower right", frameon=False, fontsize=9)
    fig.suptitle("Position reachability over 3 seconds", x=0.09, ha="left", fontsize=17, weight="bold")
    fig.text(0.09, 0.925,
             "Initial box: position ±0.10 m  |  attitude ±1°  |  velocity ±0.10 m/s  |  angular rate ±1°/s\n"
             "Position-hold PID · hover-linearized plant · target (0, 0, 0.5 m) · z up",
             fontsize=10, color="#475569", va="top")
    status = (f"{result['checked']:,} nominal-region checks; no violations."
              if not result["violations"] else
              f"{len(result['violations']):,} nominal-region check violations: shaded times need a broader model.")
    fig.text(0.09, 0.018, status + "  Nonlinear / quantization errors are not included.", fontsize=9, color="#475569")
    fig.subplots_adjust(top=0.845, bottom=0.09, left=0.09, right=0.98, hspace=0.23)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(directory / f"position_reachability.{extension}", dpi=180)
    print(json.dumps(summary, indent=2))
    if len(outside) or len(tube_outside):
        raise RuntimeError("CORA position bounds failed the independent affine enclosure check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
