"""Closed loop: the controller and a plant (plant.py), with the controller as the original C code
(run_c) or as the extracted CORA hybrid automaton (api.simulate_closed_loop).

Sample/update convention, the same in both: the plant evolves for 1 ms of physical time with the
controller's outputs held; at the end of it the sensors are latched (ideal estimator, plant.
sensor_map), the step function runs once (stabilizerStep k), its outputs go through the
firmware's actuator chain to the motors for the next 1 ms. Before the first call the plant
evolves for T/2 with the outputs' initial values.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from ha_extract import plant as pl
from ha_extract.parse import TOOL_ROOT

M_DIR = TOOL_ROOT / "out" / "_plant" / "m"


@dataclass
class PlantSession:
    """The plant's MATLAB functions and parameters in one engine session."""
    eng: object
    plant: pl.Plant
    rhs: str                                # name of the generated findeoms function
    cfg: str                                # workspace name of the parameter struct

    @classmethod
    def open(cls, eng, plant: pl.Plant) -> "PlantSession":
        import matlab
        M_DIR.mkdir(parents=True, exist_ok=True)
        probe = pl.matlab_rhs(plant, "NAME")
        name = "cf_findeoms_" + hashlib.sha1(probe.encode()).hexdigest()[:10]
        f = M_DIR / f"{name}.m"
        if not f.exists():
            f.write_text(probe.replace("NAME", name))
        eng.addpath(str(pl.MATLAB_DIR), nargout=0)
        eng.addpath(str(M_DIR), nargout=0)
        eng.eval("rehash;", nargout=0)
        cfg = f"{name}_cfg"
        eng.workspace[cfg + "_K"] = plant.actuator_constants()
        eng.workspace[cfg + "_W"] = matlab.double(plant.wrench_matrix())
        eng.workspace[cfg + "_G"] = matlab.double(pl.linear_actuator(plant)["G"])
        eng.eval(f"{cfg} = struct('K', {cfg}_K, 'W', {cfg}_W, 'G', {cfg}_G, 'cast', false, "
                 f"'linear', false, 'rhs', @{name}, 'win', @(w) {pl.matlab_wrench_to_inputs(plant)}, "
                 f"'RelTol', 1e-10, 'AbsTol', 1e-12); clear {cfg}_K {cfg}_W {cfg}_G; cf_plant_cfg({cfg});",
                 nargout=0)
        return cls(eng, plant, name, cfg)

    def set(self, rel_tol: float | None, cast: bool, linear: bool = False) -> None:
        """ODE tolerances (AbsTol = RelTol / 100; None: ode45's defaults 1e-3 / 1e-6), whether
        the int16 cast of control_t's roll/pitch/yaw is applied before the mixer, and whether the
        actuator is the linear map of plant.linear_actuator instead of the firmware chain; also
        for the hold flow of the CORA network."""
        rel, abs_ = tolerances(rel_tol)
        tf = lambda b: "true" if b else "false"
        self.eng.eval(f"{self.cfg}.RelTol = {rel!r}; {self.cfg}.AbsTol = {abs_!r}; "
                      f"{self.cfg}.cast = {tf(cast)}; {self.cfg}.linear = {tf(linear)}; "
                      f"cf_plant_cfg({self.cfg});", nargout=0)

    def step(self, xp: list[float], regs: list[float], dt: float) -> list[float]:
        import matlab
        out = self.eng.cf_plant_step(matlab.double([[x] for x in xp]), matlab.double([[r] for r in regs]),
                                     float(dt), self.eng.workspace[self.cfg])
        return [r[0] for r in out]


def tolerances(rel_tol: float | None) -> tuple[float, float]:
    """(RelTol, AbsTol): AbsTol = RelTol / 100; None means ode45's defaults."""
    return (1e-3, 1e-6) if rel_tol is None else (rel_tol, rel_tol * 1e-2)


def schedule(segments: list[tuple[float, dict]], n_calls: int, T: float) -> list[dict]:
    """Per call k = 1..n the exogenous inputs: the last segment whose start time (physical, s)
    is <= the call's time (k - 1/2) T. Each segment's dict holds every exogenous input it sets;
    later segments start from the previous one's values."""
    out, cur, j = [], {}, 0
    segs = sorted(segments, key=lambda s: s[0])
    for k in range(1, n_calls + 1):
        t = (k - 0.5) * T
        while j < len(segs) and segs[j][0] <= t:
            cur = {**cur, **segs[j][1]}
            j += 1
        out.append(dict(cur))
    return out


def run_c(fn, files: list[str], index, memory: list[str], x0_memory: list[float],
          inputs: list[str], session: PlantSession, x0_plant: list[float], setpoints: list[dict],
          T: float, rel_tol: float | None = 1e-10, linear: bool = False) -> list[dict]:
    """The original C controller in the loop. Returns per call: physical time of the sample,
    the plant state latched for it, and the controller outputs after it."""
    from ha_extract.harness import Harness
    p = session.plant
    regs = list(p.registers)
    outputs = regs + ["control->controlMode"]
    run = Harness(fn, files, index).live(memory, inputs, outputs)
    run.start(x0_memory)
    session.set(rel_tol, cast=False, linear=linear)       # C's control_t is int16 already
    xp = session.step(list(x0_plant), [0.0] * len(regs), T / 2)
    filt = {u: pl.Lpf2p(c) for u, c in p.filters.items()}
    calls = []
    try:
        for k, sp_k in enumerate(setpoints, 1):
            sens = p.sensor_values(xp)
            sens.update({u: f.apply(sens[u]) for u, f in filt.items()})
            vals = [sens[u] if u in sens else float(sp_k.get(u, 0.0)) for u in inputs]
            out = run.call(k, vals)
            calls.append({"k": k, "t": T / 2 + (k - 1) * T, "plant": list(xp),
                          "regs": dict(zip(outputs, out))})
            xp = session.step(xp, out[:len(regs)], T)
    finally:
        run.close()
    return calls
