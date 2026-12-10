"""Independent affine propagation check for reach_position_batch.py.

Propagate the 12 initial generators without reduction, using scipy.expm for
the same affine hold flow and the extracted reset matrices. This is a numeric
reference for the selected affine model, not an additional nonlinear proof.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from ha_extract import parallel
from reach_position_batch import RADII


def propagate(directory: Path, duration: float):
    with (directory / "model.pkl").open("rb") as stream:
        P, _, _ = pickle.load(stream)
    nc, n = len(P.ctrl), len(P.names)
    F = np.zeros((n + 1, n + 1))
    F[nc:n, nc:n] = P.Ap
    F[nc:n, P.regs] = P.Bp
    F[nc:n, n] = P.cp
    F[P.ctrl.index("c"), n] = 1
    dt = P.net.T / 4
    E = expm(F * dt)
    c = np.r_[parallel.point(P, P.net.plant.hover((0, 0, 0.5))), 1.0]
    G = np.zeros((n + 1, len(RADII)))
    for j, (name, radius) in enumerate(RADII.items()):
        G[P.names.index("plant." + name), j] = radius
    resets = {}
    outgoing = {}
    for i, tr in enumerate(P.trans):
        outgoing.setdefault(tr.src, []).append(i)
        R = np.eye(n + 1)
        for row, coeffs in tr.A.items():
            R[row, :] = 0
            for col, value in coeffs.items():
                R[row, col] = value
            for col, value in tr.B.get(row, {}).items():
                R[row, nc + col] = value
            R[row, n] = tr.r.get(row, 0)
        resets[i] = R
    if any(len(v) != 1 for v in outgoing.values()):
        raise ValueError("Reference requires one refined transition per location")
    pos = [P.names.index("plant.o" + str(i)) for i in (1, 2, 3)]
    sign = np.array([1, -1, -1])
    times, lower, upper, centres = [], [], [], []
    call_times, call_lo, call_hi = [], [], []
    violations = []
    checked = 0
    max_excess = -np.inf
    M = np.zeros((4, n + 1))
    M[:, P.regs] = P.net.actuator["mixer"]
    motor_min = np.full(4, np.inf)
    motor_max = np.full(4, -np.inf)

    def record(t):
        pc = sign * c[pos]
        radius = np.abs(G[pos]).sum(axis=1)
        times.append(t); centres.append(pc); lower.append(pc - radius); upper.append(pc + radius)

    def record_call(t):
        radius = np.abs(G[:n]).sum(axis=1)
        call_times.append(t); call_lo.append(c[:n] - radius); call_hi.append(c[:n] + radius)

    def excess(con):
        row = np.zeros(n + 1)
        for col, value in con.row.items():
            row[col] = value
        return row @ c + np.abs(row @ G).sum() + con.off

    loc = P.start
    record(0); record_call(0)
    steps = round(duration / dt)
    for step in range(1, steps + 1):
        c, G = E @ c, E @ G
        now = step * dt
        if step % 4 == 2:  # initial clock T/2, then one jump every T
            ti = outgoing[loc][0]
            tr = P.trans[ti]
            if not any(all(excess(con) <= 1e-8 for con in region) for region in tr.regions):
                violations.append({"t": now, "kind": "region", "label": tr.label})
            for con in tr.checks:
                checked += 1
                value = excess(con)
                max_excess = max(max_excess, value)
                if value > 1e-8:
                    violations.append({"t": now, "kind": "site", "label": con.text, "excess": value})
            c, G = resets[ti] @ c, resets[ti] @ G
            loc = tr.dst
            record_call(now)
            mc, mr = M @ c, np.abs(M @ G).sum(axis=1)
            mlo, mhi = mc - mr, mc + mr
            motor_min = np.minimum(motor_min, mlo)
            motor_max = np.maximum(motor_max, mhi)
            for motor in range(4):
                checked += 1
                off = abs(mlo[motor]) <= 1e-10 and abs(mhi[motor]) <= 1e-10
                if not off and (mlo[motor] < P.net.actuator["lo"] - 1e-8
                                or mhi[motor] > P.net.actuator["hi"] + 1e-8):
                    violations.append({"t": now, "kind": "motor", "motor": motor,
                                       "lo": mlo[motor], "hi": mhi[motor]})
        record(now)
    record_call(duration)
    np.savez_compressed(directory / "affine_reference.npz", t=times, lo=lower, hi=upper,
                        centre=centres, call_t=call_times, call_lo=call_lo, call_hi=call_hi)
    summary = {"duration_s": duration, "initial_generators": len(RADII),
               "checked": checked, "violations": violations,
               "maximum_site_excess": float(max_excess),
               "motor_min": motor_min.tolist(), "motor_max": motor_max.tolist(),
               "motor_valid_range": [P.net.actuator["lo"], P.net.actuator["hi"]],
               "final_position_lo": lower[-1].tolist(), "final_position_hi": upper[-1].tolist(),
               "max_position_radius": np.max((np.asarray(upper) - lower) / 2, axis=0).tolist(),
               "method": "unreduced affine generator propagation; double precision; same nominal model"}
    (directory / "affine_validation.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "violations"}, indent=2))
    print("Violations:", len(violations), violations[:5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--duration", type=float, default=3.0)
    args = parser.parse_args()
    propagate(args.directory, args.duration)
