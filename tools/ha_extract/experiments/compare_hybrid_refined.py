"""Validate exported direct-HA coverage and compare the unchanged C simulations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.io import loadmat

from compare_plot_nonlinear import poly_geometry, draw_poly
from plot_mc_reach_3d import BLUE, GREEN, GRAY, RED, configure


def compare(directory: Path, scheduled: Path, baseline: Path, mc: Path) -> None:
    result = json.loads((directory / "hybrid.json").read_text())
    if result["status"] != "completed" or not result["requested_horizon_reached"]:
        raise ValueError("Direct HA computation did not complete")
    if result["controller_calls"] != 3000 or result["guard_identity_count"] != 3000:
        raise ValueError("The three-second run must contain 3,000 certified clock transitions")
    d = loadmat(directory / "position_bounds.mat", simplify_cells=True)
    if not np.all(d["coverage"] > 0) or not np.all(d["tube_coverage"] > 0):
        raise ValueError("Missing time-point or continuous-time tube coverage")
    metadata = json.loads((mc / "run.json").read_text())
    count = metadata["trajectories"]
    positions = np.memmap(mc / "positions.bin", dtype="<f8", mode="r", shape=(count, 6001, 3))
    times = np.arange(6001) * .0005
    indices = np.rint(times / float(d["h"])).astype(int)
    assert np.max(np.abs(d["times"][indices] - times)) < 1e-9
    lo, hi = d["lo"][:, indices].T, d["hi"][:, indices].T
    directions, support = d["directions"], d["support"][:, indices].T
    for axis in range(3):
        e = np.eye(3)[axis]
        pos = np.flatnonzero(np.all(np.isclose(directions, e), axis=1))[0]
        neg = np.flatnonzero(np.all(np.isclose(directions, -e), axis=1))[0]
        assert np.max(np.abs(support[:, pos] - hi[:, axis])) < 1e-9
        assert np.max(np.abs(-support[:, neg] - lo[:, axis])) < 1e-9
    excess = np.full((count, 6001), -np.inf)
    for direction, bound in zip(directions, support.T):
        np.maximum(excess, np.einsum("ntc,c->nt", positions, direction) - bound, out=excess)
    outside = excess > 1e-7
    worst = np.unravel_index(np.argmax(excess), excess.shape)
    with (mc / "positions.bin").open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    old = loadmat(scheduled / "nonlinear_refined.mat", simplify_cells=True)
    old_lo_raw, old_hi_raw = old["lo"][92:95].T, old["hi"][92:95].T
    a, b = old_lo_raw * [1, -1, -1], old_hi_raw * [1, -1, -1]
    scheduled_lo, scheduled_hi = np.minimum(a, b), np.maximum(a, b)
    summary = {
        "duration_s": 3.0, "states": result["states"], "locations": result["locations"],
        "controller_calls": result["controller_calls"], "guard_identity_count": result["guard_identity_count"],
        "checked_constraints": result["checked_constraints"], "CORA_reach_seconds": result["reach_seconds"],
        "initial_uncertainty": "per axis: position +/-0.1 m, attitude +/-1 deg, velocity +/-0.1 m/s, body rate +/-1 deg/s",
        "final_position_lo_m": lo[-1].tolist(), "final_position_hi_m": hi[-1].tolist(),
        "whole_tube_position_lo_m": d["tube_lo"].min(axis=1).tolist(),
        "whole_tube_position_hi_m": d["tube_hi"].max(axis=1).tolist(),
        "scheduled_final_position_lo_m": scheduled_lo[-1].tolist(),
        "scheduled_final_position_hi_m": scheduled_hi[-1].tolist(),
        "MC_source": str(mc / "positions.bin"), "MC_sha256": digest, "MC_seed": metadata["seed"],
        "time_point_comparison": {
            "trajectories": count, "sample_period_s": .0005, "samples_checked": int(outside.size),
            "contained_trajectories": int((~outside.any(axis=1)).sum()),
            "outside_trajectories": int(outside.any(axis=1).sum()), "outside_samples": int(outside.sum()),
            "maximum_support_excess_m": float(max(0, excess.max())),
            "minimum_support_margin_m": float(-excess.max()), "tolerance_m": 1e-7,
            "closest_trajectory_id_1based": int(worst[0] + 1), "closest_time_s": float(times[worst[1]]),
        },
        "set_representation_for_comparison": "26 supporting halfspaces enclosing each direct-HA 3D zonotope projection",
        "finite_MC_is_not_universal_or_continuous_time_proof": True,
        "excluded_errors": ["integer truncation", "float32 rounding"],
    }
    certificate_path = directory / "zonotope_membership.json"
    if certificate_path.exists():
        certificate = json.loads(certificate_path.read_text())
        assert certificate["trajectories"] == count and certificate["duration_s"] == 3
        summary["zonotope_membership_certificate"] = certificate
    (directory / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(directory / "comparison_arrays.npz", times=times, lo=lo, hi=hi,
                        directions=directions, support=support, outside=outside,
                        max_excess=excess.max(axis=0))
    np.savetxt(directory / "containment_by_time.csv", np.column_stack(
        [times, outside.sum(axis=0), np.maximum(excess.max(axis=0), 0)]), delimiter=",", comments="",
        header="time_s,outside_samples,max_support_excess_m")
    plot_growth(directory, baseline, times, lo, hi, scheduled_lo, scheduled_hi, positions)
    plot_3d(directory, summary, times, lo, hi, directions, support, positions, outside)
    interactive(directory, times, lo, hi, directions, support, positions, outside)
    print(json.dumps(summary, indent=2))


def plot_growth(out, baseline, t, lo, hi, old_lo, old_hi, pos):
    previous = np.genfromtxt(baseline / "position_growth.csv", delimiter=",", names=True)
    radius = ((hi - lo) / 2).max(axis=1)
    old_radius = ((old_hi - old_lo) / 2).max(axis=1)
    mc_radius = ((pos.max(axis=0) - pos.min(axis=0)) / 2).max(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    previous_radius = np.maximum.reduce([previous[f"cora_r{a}_m"] for a in "xyz"])
    axes[0].plot(previous["time_s"] * 1000, previous_radius, color="#b44d39", lw=2, label="Previous direct HA")
    mask = t <= .05
    axes[0].plot(t[mask] * 1000, radius[mask], color=GREEN, lw=2, label="Refined direct HA")
    axes[0].plot(t[mask] * 1000, old_radius[mask], color=GRAY, lw=1.4, ls="--", label="Scheduled")
    axes[0].set(xlabel="Time (ms)", ylabel="Maximum position half-width (m)", yscale="log", title="First 50 ms")
    axes[1].plot(t, radius, color=GREEN, lw=2, label="Refined direct HA")
    axes[1].plot(t, old_radius, color=GRAY, lw=1.4, ls="--", label="Scheduled")
    axes[1].plot(t, mc_radius, color=BLUE, lw=1.2, label="1,000 C trajectories: sample spread")
    axes[1].set(xlabel="Time (s)", ylabel="Maximum position half-width (m)", title="Full 3 seconds")
    for ax in axes:
        ax.grid(alpha=.2); ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=8)
    fig.suptitle("Direct hybrid reachability after clock-guard and lifted-state refinement", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .94))
    for extension in ["png", "pdf"]:
        fig.savefig(out / f"direct_ha_growth.{extension}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for j, ax in enumerate(axes):
        ax.fill_between(t, lo[:, j], hi[:, j], color=GREEN, alpha=.2, label="Direct HA enclosure")
        ax.plot(t, old_lo[:, j], color=GRAY, ls="--", lw=.8, label="Scheduled enclosure")
        ax.plot(t, old_hi[:, j], color=GRAY, ls="--", lw=.8)
        ax.plot(t, pos[:, :, j].min(axis=0), color=BLUE, lw=1, label="C Monte Carlo envelope")
        ax.plot(t, pos[:, :, j].max(axis=0), color=BLUE, lw=1)
        ax.set_ylabel(f"{'xyz'[j]} (m)"); ax.grid(alpha=.2)
    axes[0].legend(fontsize=8); axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(); fig.savefig(out / "position_bounds.png", dpi=180); plt.close(fig)


def plot_3d(out, summary, times, lo, hi, D, support, pos, outside):
    centres = (lo + hi) / 2
    fig = plt.figure(figsize=(12, 6))
    left = fig.add_subplot(121, projection="3d"); right = fig.add_subplot(122, projection="3d")
    left.add_collection3d(Line3DCollection(np.asarray(pos[:, ::20]), colors=BLUE, linewidths=.5, alpha=.12))
    for t in [0, .25, .5, 1, 2, 3]:
        k = int(round(t / .0005)); draw_poly(left, D, support[k], centres[k], alpha=.008)
    configure(left, lo.min(axis=0), hi.max(axis=0), "m")
    left.set_title("All 1,000 trajectories and selected reach sets", fontsize=11)
    draw_poly(right, D, support[-1], centres[-1], scale=1000, alpha=.04)
    xyz = pos[:, -1] * 1000; mask = outside[:, -1]
    right.scatter(*xyz[~mask].T, s=7, color=BLUE, alpha=.45, depthshade=False)
    if mask.any(): right.scatter(*xyz[mask].T, s=20, color=RED, depthshade=False)
    configure(right, np.minimum(lo[-1] * 1000, xyz.min(axis=0)), np.maximum(hi[-1] * 1000, xyz.max(axis=0)), "mm")
    right.set_title("Same-time comparison at t = 3.000 s", fontsize=11)
    fig.suptitle("CORA direct hybrid automaton: nonlinear quadrotor + extracted PID", fontsize=14)
    n = summary["time_point_comparison"]["contained_trajectories"]
    certificate = summary.get("zonotope_membership_certificate", {})
    if certificate.get("all_samples_certified"):
        detail = "1,000/1,000 trajectories certified inside CORA zonotopes; 6,001,000 samples at 0.5 ms spacing"
    else:
        detail = f"{n}/1,000 trajectories inside all checked time-point enclosures; 6,001,000 samples at 0.5 ms spacing"
    fig.text(.5, .065, detail, ha="center", fontsize=10)
    fig.text(.5, .025, "Green: 26-plane outer enclosures. Blue: unchanged native C simulations. Finite samples are not a universal proof.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .10, 1, .94))
    for extension in ["png", "pdf"]: fig.savefig(out / f"direct_ha_mc_3d.{extension}", dpi=180)
    plt.close(fig)


def interactive(out, times, lo, hi, D, support, pos, outside):
    centres = (lo + hi) / 2
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                        subplot_titles=["All trajectories, 0–3 s", "Same-time reach set and samples"])
    trails = np.full((len(pos), 152, 3), np.nan); trails[:, :151] = pos[:, ::40]
    flat = trails.reshape(-1, 3)
    fig.add_trace(go.Scatter3d(x=flat[:, 0], y=flat[:, 1], z=flat[:, 2], mode="lines",
                             line={"color": BLUE, "width": 1}, opacity=.15, name="1,000 C trajectories", hoverinfo="skip"), 1, 1)

    def at(k):
        v, faces, edges = poly_geometry(D, support[k], centres[k])
        segments = np.array([p for a, b in edges for p in [v[a], v[b], [np.nan] * 3]])
        xyz = np.round(pos[:, k], 8)
        return [
            go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                      color=GREEN, opacity=.08, hoverinfo="skip", showlegend=False),
            go.Scatter3d(x=segments[:, 0], y=segments[:, 1], z=segments[:, 2], mode="lines",
                         line={"color": GREEN, "width": 3}, name="Direct HA enclosure", hoverinfo="skip"),
            go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers",
                         marker={"size": 3, "color": np.where(outside[:, k], RED, BLUE)}, name="C samples",
                         customdata=np.arange(1, len(pos) + 1), hovertemplate="Run %{customdata}<br>x=%{x:.6f}<br>y=%{y:.6f}<br>z=%{z:.6f}<extra></extra>"),
        ]
    for t in [0, .25, .5, 1, 2, 3]:
        trace = at(int(round(t / .0005)))[1]; trace.showlegend=False; fig.add_trace(trace, 1, 1)
    first = len(fig.data)
    for trace in at(6000): fig.add_trace(trace, 1, 2)
    frames = []
    for k in range(0, 6001, 100):
        traces = at(k)
        for trace in traces: trace.scene="scene2"
        lower=np.minimum(lo[k],pos[:,k].min(axis=0));upper=np.maximum(hi[k],pos[:,k].max(axis=0))
        pad = np.maximum((upper-lower) * .1, .0002)
        scene = {f"{a}axis": {"range": [float(lower[j] - pad[j]), float(upper[j] + pad[j])], "title": f"{a} (m)"} for j, a in enumerate("xyz")}
        frames.append(go.Frame(name=f"{times[k]:.2f}", data=traces, traces=list(range(first, first + 3)), layout={"scene2": scene}))
    fig.frames = frames
    scene = {"aspectmode": "data", "camera": {"eye": {"x": 1.5, "y": -1.8, "z": 1.2}},
             **{f"{a}axis": {"title": f"{a} (m)"} for a in "xyz"}}
    fig.update_layout(template="plotly_white", height=720, title="Direct hybrid reachability and the same 1,000 C trajectories",
                      scene=scene, scene2=scene, margin={"t": 100, "b": 100}, legend={"orientation": "h", "y": -.12},
                      sliders=[{"active": 60, "x": .53, "len": .44, "y": 0, "currentvalue": {"prefix": "Time (s): "},
                                "steps": [{"label": f"{times[k]:.2f}", "method": "animate", "args": [[f"{times[k]:.2f}"],
                                          {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}]} for k in range(0, 6001, 100)]}])
    fig.write_html(out / "direct_ha_mc_3d.html", include_plotlyjs=True, auto_play=False,
                   config={"responsive": True, "displaylogo": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--scheduled", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--mc", type=Path, required=True)
    a = parser.parse_args()
    compare(a.directory.resolve(), a.scheduled.resolve(), a.baseline.resolve(), a.mc.resolve())
