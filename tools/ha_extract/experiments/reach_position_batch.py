"""Run the existing parallel CORA model with MATLAB's batch interface.

This also works when Python runs in WSL and MATLAB runs on Windows. The
controller equations, parallel composition, reach call and set checks come
from ha_extract. MATLAB executes CORA; SciPy is used only for the preparatory
LPs in parallel.refine, and MATLAB independently checks those LP decisions.

Example (from the firmware repository):
  tools/ha_extract/.venv/bin/python tools/ha_extract/experiments/reach_position_batch.py ...
Use --help for paths. Output directories contain the generated MATLAB job,
numeric model, provenance, reach bounds and a reusable Python model snapshot.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import pickle
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
from scipy.optimize import linprog

from ha_extract import api, automaton, lti, parallel, plant, reach
from ha_extract.cdg import function_definitions
from ha_extract.parse import REPO_ROOT, parse_file

HOLD = ("modeAbs", "modeAbs", "modeAbs", "modeDisable", "modeDisable",
        "modeAbs", "modeDisable", "false")
SETPOINT = {"setpoint->position.x": 0.0, "setpoint->position.y": 0.0,
            "setpoint->position.z": 0.5, "setpoint->attitude.yaw": 0.0}
RADII = {**{s: 0.1 for s in ("o1", "o2", "o3", "v1", "v2", "v3")},
         **{s: math.pi / 180 for s in ("hy", "hp", "hr", "w1", "w2", "w3")}}


def matlab_double(value=None, *, size=None):
    """Numeric transport only; all MATLAB computations run in MATLAB."""
    if size is not None:
        return np.zeros(size)
    return np.atleast_2d(np.asarray(value, dtype=float))


def matlab_path(path: Path, windows: bool) -> str:
    if windows:
        return subprocess.check_output(["wslpath", "-w", str(path.resolve())], text=True).strip()
    return str(path.resolve())


def quoted(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class BatchSession:
    """Collect the existing exporter calls and execute build + reach together."""

    def __init__(self, directory: Path, executable: str, cora: Path):
        self.workspace = {}
        self.build_commands = []
        self.lp_checks = []
        self.directory, self.executable, self.cora = directory, executable, cora
        self.windows = executable.lower().endswith(".exe")
        self.extra = {}

    def eval(self, code, **kwargs):
        if "rf_f] = linprog" in code:
            A = np.asarray(self.workspace["rf_A"])
            b = np.asarray(self.workspace["rf_b"]).reshape(-1)
            solution = linprog(np.zeros(A.shape[1]), A_ub=A, b_ub=b,
                               bounds=[(None, None)] * A.shape[1], method="highs")
            if solution.status not in (0, 2):
                raise RuntimeError(f"Refinement LP failed: {solution.message}")
            flag = 1 if solution.status == 0 else -2
            self.workspace["rf_f"] = flag
            self.lp_checks.append((A.copy(), b.copy(), flag))
        elif "CORA reach failed" not in code:
            self.build_commands.append(code)
        else:
            self.execute(code)

    def execute(self, reach_command):
        attempt = 1
        while (self.directory / f"matlab_attempt_{attempt:02d}").exists():
            attempt += 1
        job = self.directory / f"matlab_attempt_{attempt:02d}"
        job.mkdir()
        payload = dict(self.workspace)
        for name, value in list(payload.items()):
            if isinstance(value, list) and value and isinstance(value[0], str):
                payload[name] = np.asarray(value, dtype=object)
        for i, (A, b, flag) in enumerate(self.lp_checks):
            payload[f"lp_A_{i}"] = A
            payload[f"lp_b_{i}"] = b.reshape(-1, 1)
            payload[f"lp_flag_{i}"] = flag
        savemat(job / "input.mat", payload, do_compression=True, oned_as="row")
        lp_code = []
        for i in range(len(self.lp_checks)):
            lp_code.append(
                f"[~,~,flag] = linprog(zeros(size(lp_A_{i},2),1),lp_A_{i},lp_b_{i},"
                "[],[],[],[],optimoptions('linprog','Display','none'));\n"
                f"assert(flag == lp_flag_{i}, 'Refinement LP {i} disagrees');")
        # The existing exporter uses this fixed prefix; preserve its actual
        # MATLAB reach call and all support-function checks without alteration.
        p = "pl_PHA_r"
        extra_code = f"""
% End-of-visit bounds, including the actual final time (not the last jump).
{p}end_t = nan(1,{p}nv); {p}end_lo = nan(size({p}lo)); {p}end_hi = nan(size({p}hi));
for visit = 1:{p}nv
    pointSets = {p}R(visit).timePoint.set;
    pointTimes = {p}R(visit).timePoint.time;
    for kk = numel(pointSets):-1:1
        II = interval(pointSets{{kk}});
        if numel(infimum(II)) == size({p}lo,1)
            tt = pointTimes{{kk}};
            if isa(tt,'interval'), tt = supremum(tt); end
            {p}end_t(visit) = tt;
            {p}end_lo(:,visit) = infimum(II); {p}end_hi(:,visit) = supremum(II);
            break
        end
    end
end
fprintf('CORA completed: %.3f s; %d visits; final recorded time %.12g s\\n', ...
    {p}time,{p}nv,max({p}end_t));
matlab_version = version;
save('output.mat', 'matlab_version', '{p}time', '{p}nv', '{p}loc', '{p}par', ...
    '{p}t0', '{p}lo', '{p}hi', '{p}tlo', '{p}thi', '{p}sup', '{p}msup', ...
    '{p}minf', '{p}end_t', '{p}end_lo', '{p}end_hi', '-v7');
"""
        source = (
            # Use MATLAB's Optimization Toolbox rather than unrelated solvers
            # inherited from the desktop's startup path (e.g. unlicensed MOSEK).
            "restoredefaultpath;\n"
            f"addpath(genpath({quoted(matlab_path(self.cora, self.windows))}));\n"
            "load('input.mat');\n"
            + "\n".join(lp_code)
            + f"\nfprintf('Verified {len(self.lp_checks)} refinement LPs in MATLAB.\\n');\n"
            + "\n".join(self.build_commands)
            + "\nfprintf('Starting CORA reach.\\n');\n"
            + reach_command + extra_code
        )
        (job / "run_reach.m").write_text(source)
        command = f"cd({quoted(matlab_path(job, self.windows))}); run('run_reach.m');"
        print(f"MATLAB job: {job}", flush=True)
        with (job / "matlab.log").open("w") as log:
            process = subprocess.Popen([self.executable, "-batch", command],
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, errors="replace")
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            status = process.wait()
        if status:
            raise RuntimeError(f"MATLAB exited with {status}; see {job / 'matlab.log'}")
        data = loadmat(job / "output.mat")
        self.workspace.update({k: v for k, v in data.items() if not k.startswith("__")})
        self.extra = {"end_t": data[p + "end_t"].ravel().tolist(),
                      "end_lo": data[p + "end_lo"].T.tolist(),
                      "end_hi": data[p + "end_hi"].T.tolist(),
                      "matlab_version": str(data["matlab_version"].ravel()[0]),
                      "matlab_job": str(job)}


def build_model(session, directory):
    started = time.time()
    p = plant.target_plant()
    parsed = parse_file("src/modules/src/controller/controller_pid.c")
    if not parsed.ok:
        raise RuntimeError([str(d) for d in parsed.errors])
    fn = next(c for c in function_definitions(parsed.tu) if c.spelling == "controllerPid")
    # The experiment fixes the mode, so extraction only needs this mode's
    # locations. Both thrust-zero and thrust-nonzero paths remain available.
    a, _ = automaton.automaton_for(parsed.tu, fn, modes={HOLD: ["fixed hover experiment"]})
    print(f"Extracted {len(a.product)} locations for position hold.", flush=True)
    models = lti.build(parsed.tu, fn, a=a, phases=True, check=True, trials=40, workers=1)
    failed = [dataclasses.asdict(c) for c in models.checks if not c.ok]
    checks = [dataclasses.asdict(c) for c in models.checks]
    (directory / "controller_validation.json").write_text(json.dumps(checks, indent=2))
    if failed:
        raise RuntimeError(f"Controller/C validation failed: {failed}")
    print(f"Validated {len(checks)} location/phase maps against compiled C.", flush=True)
    modes = api._mode_values(fn, a, models)
    net = reach.build(models, modes, p, HOLD, SETPOINT, linear_at=reach.hover_point(p))
    P = parallel.refine(session, parallel.split(net))
    provenance = {
        "firmware": p.build.record(), "plant_parameters": p.params,
        "mode": HOLD, "setpoint": SETPOINT, "radius": RADII,
        "initial_position_firmware_m": [0, 0, 0.5],
        "initial_controller": "firmware Init; first-call mode reset; gyro filter delays zero",
        "clock_initial_s": net.x0[net.col("c")], "period_s": net.T,
        "scope": "hover-linearized plant and sensor expressions; nominal controller sites; linear actuator",
        "excluded_errors": ["nonlinear plant/sensor Taylor remainder", "integer truncation", "float32 rounding"],
        "names": P.names, "notes": P.notes, "build_seconds": time.time() - started,
        "source_sha256": {str(q.relative_to(REPO_ROOT)): hashlib.sha256(q.read_bytes()).hexdigest()
                          for q in [Path(__file__).resolve(), *sorted((REPO_ROOT / "tools/ha_extract/ha_extract").glob("*.py"))]},
    }
    with (directory / "model.pkl").open("wb") as stream:
        pickle.dump((P, session.lp_checks, provenance), stream)
    (directory / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print("Model built:", P.notes, flush=True)
    return P, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matlab", required=True)
    parser.add_argument("--cora", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--resume", action="store_true", help="reuse this run's local model snapshot")
    parser.add_argument("--prepare-only", action="store_true",
                        help="extract and validate the model for reach_position_scheduled.py")
    args = parser.parse_args()
    directory = args.out.resolve()
    directory.mkdir(parents=True, exist_ok=args.resume)
    if (directory / "result.json").exists():
        raise FileExistsError(directory / "result.json")
    # The existing exporter expects matlab.double containers, but no Engine
    # library is needed to transport its numeric tables into a batch job.
    sys.modules["matlab"] = types.SimpleNamespace(double=matlab_double)
    session = BatchSession(directory, args.matlab, args.cora.resolve())
    if args.resume and (directory / "model.pkl").exists():
        with (directory / "model.pkl").open("rb") as stream:
            P, session.lp_checks, provenance = pickle.load(stream)
        print("Resumed local model:", P.notes, flush=True)
    else:
        P, provenance = build_model(session, directory)
    if args.prepare_only:
        print(f"Prepared model: {directory / 'model.pkl'}", flush=True)
        return
    calls = round(args.duration / P.net.T)
    if calls < 1 or abs(calls * P.net.T - args.duration) > 1e-10:
        raise ValueError("duration must be a positive whole number of controller periods")
    var = parallel.cora(session, P)
    centre = parallel.point(P, P.net.plant.hover((0, 0, 0.5)))
    generators = []
    for name, radius in RADII.items():
        g = [0.0] * len(P.names)
        g[P.names.index("plant." + name)] = radius
        generators.append(g)
    result = parallel.run(session, var, P, centre, generators, calls, guard="hyperplaneMap")
    data = {"names": P.names, "locs": P.locs, "notes": P.notes, "T": P.net.T,
            "calls": calls, "duration_s": args.duration, "radius": RADII,
            "reach_time_s": result.time_s, "checked": result.checked,
            "violations": result.violations, "visits": result.visits,
            "sims": [], "build": provenance["firmware"], **session.extra}
    (directory / "result.json").write_text(json.dumps(data))
    print(f"Saved {directory / 'result.json'}; {result.checked} checks; "
          f"{len(result.violations)} violations.", flush=True)
    if result.violations:
        print("First violations:", *result.violations[:10], sep="\n", flush=True)


if __name__ == "__main__":
    main()
