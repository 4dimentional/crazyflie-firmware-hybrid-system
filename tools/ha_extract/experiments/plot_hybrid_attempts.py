"""Plot generic hybrid reach enclosure growth and compare its saved prefix to MC."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


def summarize(root: Path, attempts: list[Path], mc_dir: Path) -> None:
    mc_info = json.loads((mc_dir / "run.json").read_text())
    count = mc_info["trajectories"]
    positions = np.memmap(mc_dir / "positions.bin", dtype="<f8", mode="r",
                          shape=(count, 6001, 3))
    colors = ["#2171b5", "#d97706", "#8e44ad"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    records = []
    for index, directory in enumerate(attempts):
        result = json.loads((directory / "hybrid.json").read_text())
        config = json.loads((directory / "config.json").read_text())
        data = loadmat(directory / "analysis.mat", simplify_cells=True)
        times = np.atleast_1d(data["entry_time"])
        lo, hi = data["entry_lo"], data["entry_hi"]
        indices = np.rint(times / 0.0005).astype(int)
        if np.max(np.abs(times - indices * 0.0005)) > 1e-8:
            raise ValueError("Visit times do not match the existing MC sampling grid")
        signs = np.array([1, -1, -1])[:, None]
        a, b = lo[92:95] * signs, hi[92:95] * signs
        pos_lo, pos_hi = np.minimum(a, b).T, np.maximum(a, b).T
        samples = positions[:, indices, :]
        excess = np.maximum(pos_lo[None] - samples, samples - pos_hi[None]).max(axis=2)
        outside = excess > 1e-7
        radius = (pos_hi - pos_lo) / 2
        mc_radius = (samples.max(axis=0) - samples.min(axis=0)) / 2
        pitch_radius = (hi[96] - lo[96]) / 2 * 180 / np.pi
        label = f"CORA: step {config['time_step_s'] * 1000:g} ms, order {config['zonotope_order']}"
        color = colors[index % len(colors)]
        axes[0].plot(times * 1000, radius.max(axis=1), color=color, lw=2, label=label)
        axes[1].plot(times * 1000, pitch_radius, color=color, lw=2, label=label)
        axes[0].scatter(times[-1] * 1000, radius[-1].max(), marker="x", s=55, color=color)
        axes[1].scatter(times[-1] * 1000, pitch_radius[-1], marker="x", s=55, color=color)
        if index == 0:
            axes[0].plot(times * 1000, mc_radius.max(axis=1), color="#343a40", lw=2,
                         ls="--", label="MC: 1,000 trajectories (sample spread)")
        record = {
            "directory": str(directory),
            "requested_horizon_s": config["duration_s"],
            "status": result["status"],
            "abort_time_s": result.get("abort_time_s"),
            "last_saved_visit_time_s": float(times[-1]),
            "time_step_s": config["time_step_s"],
            "zonotope_order": config["zonotope_order"],
            "elapsed_seconds": result["elapsed_seconds"],
            "last_position_half_width_m": radius[-1].tolist(),
            "last_MC_position_half_width_m": mc_radius[-1].tolist(),
            "last_pitch_half_width_deg": float(pitch_radius[-1]),
            "checked_MC_sample_points": int(outside.size),
            "outside_MC_sample_points": int(outside.sum()),
            "contained_MC_trajectories_at_saved_visit_times": int((~outside.any(axis=1)).sum()),
            "maximum_MC_coordinate_excess_m": float(max(0, excess.max())),
            "model_checks": result["analysis"],
            "scope": "MC comparison only at saved visit-entry times and against coordinate hulls; not a 3 s or continuous-time containment claim",
        }
        records.append(record)
        np.savetxt(directory / "position_growth.csv",
                   np.column_stack((times, radius, mc_radius, pitch_radius, outside.sum(axis=0))),
                   delimiter=",", comments="",
                   header="time_s,cora_rx_m,cora_ry_m,cora_rz_m,mc_rx_m,mc_ry_m,mc_rz_m,cora_pitch_radius_deg,MC_outside_count")
    for ax in axes:
        ax.set_xlabel("Time (ms)")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("Maximum position half-width (m)")
    axes[1].set_ylabel("Pitch enclosure half-width (deg)")
    axes[0].set_title("Position enclosure grows beyond the MC spread", fontsize=11)
    axes[1].set_title("Attitude enclosure also grows", fontsize=11)
    fig.suptitle("Direct nonlinear hybrid reach: 3 s requested, computation aborted", fontsize=13)
    fig.text(0.5, 0.015,
             "Same 119-state model and PCA guard method; no invariant refresh. Crosses mark the last saved visit.\n"
             "CORA curves are outer enclosures; MC spread is a finite-sample comparison.",
             ha="center", fontsize=9, color="#454545")
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    fig.savefig(root / "hybrid_reach_growth.png", dpi=180)
    fig.savefig(root / "hybrid_reach_growth.pdf")
    report = {"attempts": records, "MC_source": str(mc_dir / "positions.bin"),
              "MC_seed": mc_info["seed"], "complete_3s_result": False}
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--attempts", type=Path, nargs="+", required=True)
    parser.add_argument("--mc", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.root.resolve(), [p.resolve() for p in args.attempts], args.mc.resolve())
