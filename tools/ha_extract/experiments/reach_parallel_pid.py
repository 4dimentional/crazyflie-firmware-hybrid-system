"""Reachable set of the closed loop built in CORA as a parallel composition: the controllerPid
automaton (position hold, sites on their nominal side) and the quadrotor linearized at hover
(parallel.py), by CORA's set propagation (reach), with the checks of parallel.run and a
comparison with simulations of the same composition from points of the initial set.

    tools/ha_extract/.venv/bin/python tools/ha_extract/experiments/reach_parallel_pid.py OUT.json [calls]
"""
from __future__ import annotations

import json
import math
import random
import sys
import time

from ha_extract import api, parallel as par, plant as pl, reach

PID = "src/modules/src/controller/controller_pid.c"
HOLD = ("modeAbs", "modeAbs", "modeAbs", "modeDisable", "modeDisable", "modeAbs", "modeDisable", "false")
SETPOINT = {"setpoint->position.x": 0.0, "setpoint->position.y": 0.0, "setpoint->position.z": 0.5,
            "setpoint->attitude.yaw": 0.0}
DEG = math.pi / 180
RADIUS = {"o1": 0.01, "o2": 0.01, "o3": 0.01, "hy": DEG, "hp": DEG, "hr": DEG, "v1": 0.01, "v2": 0.01, "v3": 0.01}


def main(out: str, calls: int = 100, samples: int = 30) -> None:
    t0 = time.time()
    p = pl.target_plant()
    ha = api.extract_controller(PID, entry="controllerPid", input_arg="setpoint", plant=p, checks=0)
    mv = api.mode_numbers(ha)
    net = reach.build(ha.lti, mv, p, HOLD, SETPOINT, linear_at=reach.hover_point(p))
    P = par.refine(ha.eng, par.split(net))
    var = par.cora(ha.eng, P)
    print("built", round(time.time() - t0), "s;", P.notes, flush=True)
    xc = p.hover((0.0, 0.0, 0.5))
    centre = par.point(P, xc)
    gens = []
    for x, r in RADIUS.items():
        g = [0.0] * len(P.names)
        g[P.names.index(f"plant.{x}")] = r
        gens.append(g)
    rr = par.run(ha.eng, var, P, centre, gens, calls, guard="hyperplaneMap")
    print(f"reach: {rr.time_s:.0f} s, {len(rr.visits)} sets, {rr.checked} checks, "
          f"{len(rr.violations)} violations", flush=True)
    # simulations of the same composition from points of the initial box
    rng = random.Random(4)
    keys = list(RADIUS)
    pts = [[0.0] * len(keys)]
    pts += [[rng.choice((-1.0, 1.0)) for _ in keys] for _ in range(samples // 2)]
    pts += [[rng.uniform(-1, 1) for _ in keys] for _ in range(samples - len(pts))]
    sims, outside = [], []
    for z in pts:
        xp = list(xc)
        for k, s in zip(keys, z):
            xp[p.states.index(k)] += s * RADIUS[k]
        tr = par.simulate(ha.eng, var, P, par.point(P, xp), calls)
        sims.append({"xi": z, "calls": [{"t": c["t"], "x": c["x"]} for c in tr]})
        for k, c in enumerate(tr):                       # after call k+1 <-> set k+1
            v = rr.visits[k + 1]
            for i, x in enumerate(c["x"]):
                lo, hi = v["lo"][i], v["hi"][i]
                tol = 1e-9 * max(1.0, abs(x))
                if lo == lo and not (lo - tol <= x <= hi + tol):
                    outside.append((k + 1, P.names[i], x, lo, hi))
    print(f"simulations: {len(sims)}, states outside the reach bounds: {len(outside)}", outside[:5], flush=True)
    with open(out, "w") as f:
        json.dump({"names": P.names, "locs": P.locs, "notes": P.notes, "T": P.net.T, "calls": calls,
                   "radius": RADIUS, "reach_time_s": rr.time_s, "checked": rr.checked,
                   "violations": rr.violations, "visits": rr.visits, "sims": sims,
                   "outside": outside[:200], "build": p.build.record()}, f)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100)
