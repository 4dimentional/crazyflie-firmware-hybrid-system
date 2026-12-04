"""Closed-loop experiment: controllerPid as the original C code and as the extracted CORA hybrid
automaton, each driving its own copy of the plant (plant.target_plant) from the same initial
state with the same setpoint sequence.

Runs (same scenario):
  C          the compiled C controller in the loop                          (RelTol 1e-10)
  HA         the extracted automaton, run by CORA's simulate                 (RelTol 1e-10)
  HA+cast    HA with control_t's int16 cast applied to roll/pitch/yaw before the mixer
  tolerance  C and HA again at RelTol 1e-6 and at ode45's defaults (1e-3 / 1e-6)

    tools/ha_extract/.venv/bin/python tools/ha_extract/experiments/closed_loop_pid.py OUT.json [seconds]
    tools/ha_extract/.venv/bin/python tools/ha_extract/experiments/closed_loop_pid.py --fw OUT.json
        (adds the firmware-frame series to a result written before they were part of it)

The result holds, per run, the firmware-frame states the controller reads ("fw": state->position,
velocity, attitude, unfiltered gyro; plant.sensor_map), so plot_closed_loop.py needs no plant
conventions of its own.
"""
from __future__ import annotations

import json
import math
import sys
import time

from ha_extract import api, closed_loop as cl, plant as pl

PID = "src/modules/src/controller/controller_pid.c"
FIELDS = ("x", "y", "z", "roll", "pitch", "yaw", "quat", "velocity_body")


def vector(**kw) -> tuple:
    d = {"roll": "modeDisable", "pitch": "modeDisable", "quat": "modeDisable", "velocity_body": "false"}
    d.update(kw)
    return tuple(d[f] for f in FIELDS)


HOLD = vector(x="modeAbs", y="modeAbs", z="modeAbs", yaw="modeAbs")
VEL = vector(x="modeVelocity", y="modeVelocity", z="modeAbs", yaw="modeVelocity", velocity_body="true")
SCENARIO = [                                   # (physical time s, mode vector, setpoint values)
    (0.0, HOLD, {"position.x": 0.0, "position.y": 0.0, "position.z": 0.5, "attitude.yaw": 0.0}),
    (0.3, HOLD, {"position.x": 0.3}),
    (1.0, HOLD, {"position.y": 0.2, "position.z": 0.7}),
    (1.6, HOLD, {"attitude.yaw": 30.0}),
    (2.0, VEL, {"velocity.x": 0.2, "velocity.y": -0.1, "attitudeRate.yaw": 10.0}),   # body frame
    (2.5, HOLD, {"position.x": 0.4, "position.y": 0.15}),
]


def segments(ha) -> list[tuple[float, dict]]:
    a = ha.lti.automaton
    reachable = {v for q in a.product for v in q.vectors}
    mv = api.mode_numbers(ha)
    paths = a.domain.c_paths()
    out = []
    for t, vec, vals in SCENARIO:
        if vec not in reachable:
            raise SystemExit(f"mode vector {vec} is not reachable; reachable: {sorted(reachable)}")
        d = {p: mv[p][x] for p, x in zip(paths, vec)}
        d.update({f"setpoint->{k}": v for k, v in vals.items()})
        out.append((t, d))
    return out


def fw_state(p: pl.Plant, xp: list[float]) -> dict:
    s = p.sensor_values(xp)                    # firmware frame: m, m/s, deg, deg/s (unfiltered)
    return {k.split("->")[1]: v for k, v in s.items() if k.startswith("state->")}


def firmware_frame(runs: dict) -> dict:
    """Per run: t and the firmware-frame values of every sensor-map path, per call."""
    import sympy as sp
    smap = pl.sensor_map()
    paths = sorted(smap)
    f = sp.lambdify(sp.symbols(pl.STATES, real=True), [smap[k] for k in paths], "math")
    out = {}
    for name, calls in runs.items():
        vals = [f(*c["plant"]) for c in calls]
        out[name] = {"t": [c["t"] for c in calls],
                     **{k.split("->")[1] if k.startswith("state->") else k.replace("sensors->", ""):
                        [v[i] for v in vals] for i, k in enumerate(paths)}}
    return out


def compare(p: pl.Plant, A: list[dict], B: list[dict]) -> dict:
    """Largest and final differences of position [m], attitude [deg], velocity [m/s] and of the
    controller outputs, and the call where the position difference first exceeds 1 um / 1 mm."""
    out = {"pos": [], "att": [], "vel": []}
    regs = {r: 0.0 for r in p.registers}
    for a, b in zip(A, B):
        sa, sb = fw_state(p, a["plant"]), fw_state(p, b["plant"])
        out["pos"].append(math.dist([sa[f"position.{c}"] for c in "xyz"], [sb[f"position.{c}"] for c in "xyz"]))
        out["att"].append(max(abs(sa[f"attitude.{c}"] - sb[f"attitude.{c}"]) for c in ("roll", "pitch", "yaw")))
        out["vel"].append(math.dist([sa[f"velocity.{c}"] for c in "xyz"], [sb[f"velocity.{c}"] for c in "xyz"]))
        for r in regs:
            regs[r] = max(regs[r], abs(a["regs"][r] - b["regs"][r]))
    first = lambda xs, lim: next((k + 1 for k, x in enumerate(xs) if x > lim), None)
    return {"max_pos_m": max(out["pos"]), "final_pos_m": out["pos"][-1],
            "max_att_deg": max(out["att"]), "max_vel_mps": max(out["vel"]),
            "first_call_pos_gt_1um": first(out["pos"], 1e-6), "first_call_pos_gt_1mm": first(out["pos"], 1e-3),
            "max_reg_diff": regs, "series_pos_m": out["pos"], "series_att_deg": out["att"]}


def switches(run: list[dict]) -> dict:
    """Calls where the hold location changes, and where an int16 output enters/leaves its limit."""
    loc = [(c["k"], c["location"]) for i, c in enumerate(run)
           if "location" in c and (i == 0 or c["location"] != run[i - 1]["location"])]
    sat = {}
    for r in ("control->roll", "control->pitch", "control->yaw"):
        on, ev = False, []
        for c in run:
            s = abs(c["regs"][r]) >= 32766.5
            if s != on:
                ev.append(c["k"])
                on = s
        sat[r] = ev
    return {"location": loc, "saturation": sat}


def main(out_path: str, seconds: float = 3.0) -> None:
    t0 = time.time()
    p = pl.target_plant()
    ha = api.extract_controller(PID, entry="controllerPid", input_arg="setpoint", plant=p)
    ses = cl.PlantSession.open(ha.eng, p)
    N = int(round(seconds / ha.T))
    seq = cl.schedule(segments(ha), N, ha.T)
    x0 = p.hover((0.0, 0.0, 0.5))
    log = {"build_s": time.time() - t0}
    runs, timing = {}, {}
    plan = [("C", "c", 1e-10, False), ("HA", "ha", 1e-10, False), ("HA+cast", "ha", 1e-10, True),
            ("C@1e-6", "c", 1e-6, False), ("HA@1e-6", "ha", 1e-6, False),
            ("C@default", "c", None, False), ("HA@default", "ha", None, False)]
    for name, arm, tol, cast in plan:
        t = time.time()
        if arm == "c":
            runs[name] = api.c_closed_loop(ha, ses, x0, seq, rel_tol=tol)
        else:
            tr = api.simulate_closed_loop(ha, ses, x0, seq, rel_tol=tol, cast=cast)
            if len(tr.calls) != N or tr.held_change != 0.0:
                raise SystemExit(f"{name}: {len(tr.calls)} calls, held change {tr.held_change}\n{tr.log[-2000:]}")
            runs[name] = tr.calls
        timing[name] = time.time() - t
        print(f"{name}: {timing[name]:.0f} s", flush=True)
    pairs = [("HA", "C"), ("HA+cast", "C"), ("HA", "HA+cast"),
             ("C@1e-6", "C"), ("C@default", "C"), ("HA@1e-6", "HA"), ("HA@default", "HA"),
             ("HA@default", "C@default")]
    result = {
        "build": p.build.record(), "ae483": pl.AE483, "parameters": pl.parameter_table(p),
        "gyro_filter": p.filters.get("sensors->gyro.x"), "T": ha.T, "calls": N,
        "network": ha.source, "scenario": [(t, list(v), d) for t, v, d in SCENARIO],
        "timing_s": {**log, **timing},
        "compare": {f"{a} vs {b}": compare(p, runs[a], runs[b]) for a, b in pairs},
        "switches": {n: switches(r) for n, r in runs.items()},
        "runs": {n: [{"k": c["k"], "t": c["t"], "location": c.get("location"), "plant": c["plant"],
                      "regs": c["regs"]} for c in r] for n, r in runs.items()},
        "fw": firmware_frame(runs),
    }
    with open(out_path, "w") as f:
        json.dump(result, f)
    for k, v in result["compare"].items():
        print(k, {x: v[x] for x in v if not x.startswith("series")})


def add_firmware_frame(path: str) -> None:
    with open(path) as f:
        result = json.load(f)
    result["fw"] = firmware_frame(result["runs"])
    with open(path, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    if sys.argv[1] == "--fw":
        add_firmware_frame(sys.argv[2])
    else:
        main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 3.0)
