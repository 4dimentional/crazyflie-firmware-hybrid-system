"""Geometric illustration of a full-dimensional PCA box enclosure."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from scipy.spatial import ConvexHull


def draw(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    angle = np.deg2rad(32)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    generators = rotation @ np.array([[1.0, .35, .05], [0, .25, .35]])
    points = np.array(list(itertools.product([-1, 1], repeat=3))) @ generators.T
    hull = ConvexHull(points)
    original = points[hull.vertices]
    basis, _, _ = np.linalg.svd(np.column_stack([generators, -generators]))
    if basis[0, 0] < 0:
        basis[:, 0] *= -1
    if np.linalg.det(basis) < 0:
        basis[:, 1] *= -1
    turned = original @ basis
    lower, upper = turned.min(axis=0), turned.max(axis=0)
    box = np.array([[lower[0], lower[1]], [upper[0], lower[1]],
                    [upper[0], upper[1]], [lower[0], upper[1]]])
    returned = box @ basis.T
    assert np.max(np.abs(basis.T @ basis - np.eye(2))) < 1e-12
    assert np.all(turned >= lower - 1e-12) and np.all(turned <= upper + 1e-12)
    actual_area, box_area = hull.volume, np.prod(upper - lower)
    assert box_area > actual_area
    blue, orange = "#2469a0", "#d37a20"
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.65))
    panels = [(original, None), (turned, box), (original, returned)]
    titles = ["1. Original set", "2. Rotate, then take a box", "3. Rotate the box back"]
    for i, (ax, (shape, envelope)) in enumerate(zip(axes, panels)):
        ax.axhline(0, color="0.75", lw=.7, zorder=0)
        ax.axvline(0, color="0.75", lw=.7, zorder=0)
        if envelope is not None:
            ax.add_patch(Polygon(envelope, closed=True, facecolor=orange, alpha=.18, edgecolor="none"))
            closed = np.vstack([envelope, envelope[0]])
            ax.plot(closed[:, 0], closed[:, 1], color=orange, lw=1.8, ls="--")
        ax.add_patch(Polygon(shape, closed=True, facecolor=blue, alpha=.42, edgecolor=blue, lw=1.4))
        ax.set(xlim=(-1.85, 1.85), ylim=(-1.65, 1.65), aspect="equal")
        ax.set_title(titles[i], fontsize=12, pad=12)
        ax.set_xlabel(r"$y_1$" if i == 1 else r"$x_1$", fontsize=12)
        ax.set_ylabel(r"$y_2$" if i == 1 else r"$x_2$", fontsize=12)
        ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.tick_params(labelsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    for k in range(2):
        v = basis[:, k] * 1.65
        axes[0].annotate("", xy=v, xytext=-v, arrowprops={"arrowstyle": "->", "color": "0.35", "lw": 1})
    axes[1].scatter([upper[0]], [upper[1]], color=orange, marker="x", s=42, zorder=5)
    axes[2].scatter([returned[2, 0]], [returned[2, 1]], color=orange, marker="x", s=42, zorder=5)
    fig.text(.5, .025, "Blue: original possibilities    Orange: added combinations from independent coordinate bounds",
             ha="center", fontsize=11)
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(out / "pca_enclosure.png", dpi=180)
    fig.savefig(out / "pca_enclosure.pdf")
    report = {"scope": "Illustrative 2D geometry, not quadrotor reach data",
              "generator_matrix": generators.tolist(), "pca_basis": basis.tolist(),
              "original_area": float(actual_area), "enclosure_area": float(box_area),
              "area_ratio": float(box_area / actual_area), "no_dimensions_discarded": True}
    (out / "pca_enclosure.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    draw(parser.parse_args().out.resolve())
