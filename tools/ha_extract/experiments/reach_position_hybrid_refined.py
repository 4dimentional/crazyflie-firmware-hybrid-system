"""Run CORA's full hybridAutomaton/reach with clock and invariant refinements.

Requires the isolated CORA checkout with the opt-in hybridExtension patch.
No external scheduling loop advances the controller. Propagation uses the
119-state model, or its exact 71-state projection after unused-coordinate
elimination. All active PID, plant, held-output, filter and clock states remain.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from reach_position_batch import matlab_path, quoted


def run(out: Path, duration: float, step: float, order: int, refresh: bool,
        cora: Path, matlab: str, tests: bool, compact: bool) -> None:
    root = Path(__file__).resolve().parents[1]
    model = root / "artifacts/position_reach_nonlinear_3s_10cm"
    out.mkdir(parents=True, exist_ok=False)
    changed = [cora / "hybridDynamics" / folder / name for folder, name in [
        ("@hybridAutomaton", "reach.m"), ("@location", "reach.m"),
        ("@location", "guardIntersect.m")]]
    changed.append(cora / "contDynamics/@contDynamics/reach.m")
    sources = [Path(__file__), root / "experiments/run_hybrid_refined.m",
               root / "experiments/export_hybrid_positions.m",
               root / "experiments/test_hybrid_clock_refinement.m",
               model / "input.mat", model / "cf_nonlinear_scaled.m",
               model / "cf_refresh_scaled.m", *changed]
    patch = subprocess.check_output(["git", "-C", str(cora), "diff", "--no-ext-diff"])
    (out / "cora_refinement.patch").write_bytes(patch)
    config = {
        "duration_s": duration, "time_step_s": step, "zonotope_order": order,
        "states": 71 if compact else 119, "original_states": 119,
        "exact_unused_coordinate_elimination": compact, "locations": 11, "transitions": 32,
        "algorithm": "CORA reach(hybridAutomaton), nonlinearSys, alg=lin",
        "contained_time_point_identity": True,
        "refresh_exact_lifted_invariants": refresh,
        "reuse_prepared_flow_derivatives": True,
        "full_state_propagation": True, "stored_output": "firmware position xyz",
        "CORA": str(cora), "CORA_base_commit": subprocess.check_output(
            ["git", "-C", str(cora), "rev-parse", "HEAD"], text=True).strip(),
        "matlab": matlab, "regression_checks_requested": tests,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "model_scope": json.loads((model / "model.json").read_text()),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    script = "restoredefaultpath;\n"
    script += f"addpath(genpath({quoted(matlab_path(cora, True))}));\n"
    script += f"addpath({quoted(matlab_path(root / 'experiments', True))});\n"
    script += "maxNumCompThreads(1);\n"
    if tests:
        script += "test_hybrid_clock_refinement;\n"
    script += (f"run_hybrid_refined({quoted(matlab_path(model, True))},"
               f"{quoted(matlab_path(out, True))},{duration:.17g},{step:.17g},"
               f"{order},{str(refresh).lower()},{str(compact).lower()});\n")
    launcher = out / "run.m"
    launcher.write_text(script)
    command = f"run({quoted(matlab_path(launcher, True))});"
    started = time.monotonic()
    aborted = False
    with (out / "matlab.log").open("w") as log:
        proc = subprocess.Popen([matlab, "-batch", command], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace")
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line); log.flush()
            print(f"[{time.monotonic()-started:.1f}s] {line}", end="", flush=True)
            aborted |= "Abort analysis" in line
        code = proc.wait()
    result_path = out / "hybrid.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if aborted:
            result.update(status="incomplete", requested_horizon_reached=False,
                          reach_abort_detected=True)
            result_path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        if result["status"] != "completed":
            raise RuntimeError(f"Reach did not complete: {result_path}")
    if code or not result_path.exists():
        raise RuntimeError(f"MATLAB exit {code}; see {out / 'matlab.log'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=3)
    parser.add_argument("--time-step", type=float, default=.00025)
    parser.add_argument("--order", type=int, default=20)
    parser.add_argument("--no-refresh", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--compact", action="store_true", help="Eliminate only provably unused fixed coordinates")
    parser.add_argument("--cora", type=Path,
                        default=Path("/home/mhcho/.codex/worktrees/cora-clock-reach/CORA"))
    parser.add_argument("--matlab", default="/mnt/c/Program Files/MATLAB/R2025a/bin/matlab.exe")
    args = parser.parse_args()
    run(args.out.resolve(), args.duration, args.time_step, args.order, not args.no_refresh,
        args.cora.resolve(), args.matlab, not args.skip_tests, args.compact)
