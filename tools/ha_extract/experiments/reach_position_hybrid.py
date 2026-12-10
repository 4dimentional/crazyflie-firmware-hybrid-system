"""Run the existing 119-state nonlinear hybrid automaton through CORA/reach.

The dynamics, initial set, guards and resets are the same as the successful
12 ms diagnostic. The controller is not scheduled by an external loop, and
there is no lifted-invariant refresh. All original result files are preserved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

from reach_position_batch import matlab_path, quoted


def run(out: Path, duration: float, matlab: str, cora: Path,
        time_step: float = 0.00025, order: int = 20) -> None:
    root = Path(__file__).resolve().parents[1]
    source_path = root / "artifacts/nonlinear_hybrid_diagnostic/probe_quadrotor.m"
    model_dir = root / "artifacts/position_reach_nonlinear_3s_10cm"
    out.mkdir(parents=True, exist_ok=False)
    source = source_path.read_text()
    source = source.replace(
        "% This is a short diagnostic, not the branch-validated 3 s result.",
        "% Direct 3 s experiment; nominal-branch validation is a separate check.",
    )
    source = source.replace("'tFinal',0.012", f"'tFinal',{duration:.17g}")
    source = source.replace("'timeStep',0.00025", f"'timeStep',{time_step:.17g}")
    source = source.replace("'zonotopeOrder',20", f"'zonotopeOrder',{order}")
    source = source.replace(
        "dataDir = fullfile(here,'..','position_reach_nonlinear_3s_10cm');",
        f"dataDir = {quoted(matlab_path(model_dir, True))};",
    )
    source = source.replace("R = reach(HA,params,options);",
                            "[R,reach_ok] = reach(HA,params,options);")
    source = source.replace("result.status = 'success';", "result.status = 'returned';\n    result.cora_specification_flag = reach_ok;")
    source = source.replace(
        "save(fullfile(here,[diagnostic_label,'.mat']),'R','params','options','-v7');",
        "result.requested_horizon_reached = result.maximum_time >= params.tFinal-1e-10;\n"
        "    if result.requested_horizon_reached, result.status='computed_horizon'; else, result.status='incomplete'; end\n"
        "    analysis = analyze_position_hybrid(R,d,here);\n"
        "    result.analysis = analysis;\n"
        "    temporaryMat = [tempname,'.mat'];\n"
        "    save(temporaryMat,'R','params','options','-v7.3');\n"
        "    [saved,message] = movefile(temporaryMat,fullfile(here,[diagnostic_label,'.mat']));\n"
        "    assert(saved,message);",
    )
    source = source.replace(
        "Direct nonlinear reach-view HA; no invariant refresh; diagnostic only",
        "Direct nonlinear reach-view HA; fixed hover mode; no invariant refresh; nominal-site checks pending",
    )
    source = (
        "restoredefaultpath;\n"
        f"addpath(genpath({quoted(matlab_path(cora, True))}));\n"
        f"addpath({quoted(matlab_path(root / 'experiments', True))});\n"
        "maxNumCompThreads(1);\n"
        "diagnostic_enclose={'pca'}; diagnostic_label='hybrid';\n"
        + source
    )
    script = out / "run_hybrid.m"
    script.write_text(source)
    config = {
        "duration_s": duration,
        "time_step_s": time_step,
        "states": 119,
        "locations": 11,
        "transitions": 32,
        "algorithm": "CORA reach(hybridAutomaton), nonlinearSys, alg=lin",
        "guard_intersection": "zonoGirard",
        "guard_enclosure": ["pca"],
        "zonotope_order": order,
        "tensor_order": 2,
        "taylor_terms": 4,
        "refresh_exact_lifted_invariants": False,
        "model_directory": str(model_dir),
        "CORA": str(cora),
        "CORA_commit": "904a4442e68b1dc149a34e917dd63a7d3fb49a3a",
        "matlab": matlab,
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (source_path, script, model_dir / "input.mat", model_dir / "cf_nonlinear_scaled.m")
        },
        "scope": json.loads((model_dir / "model.json").read_text()),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    command = f"cd({quoted(matlab_path(out, True))}); run('run_hybrid.m');"
    started = time.monotonic()
    progress = {"status": "starting", "requested_horizon_s": duration, "lines": 0,
                "last_transition_time_s": 0.0, "elapsed_seconds": 0.0}
    with (out / "matlab.log").open("w") as log:
        proc = subprocess.Popen([matlab, "-batch", command], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in proc.stdout:
            log.write(line)
            log.flush()
            progress["lines"] += 1
            progress["elapsed_seconds"] = time.monotonic() - started
            progress["last_line"] = line.strip()
            match = re.search(r"transition:.*time: \[([^,]+),([^\]]+)\]", line)
            if match:
                progress["status"] = "running"
                progress["last_transition_time_s"] = float(match.group(2))
            if "Abort analysis" in line:
                progress["reach_abort"] = line.strip()
            aborted = re.search(r"Step \d+ at time t=([0-9.eE+-]+)", line)
            if aborted:
                progress["abort_time_s"] = float(aborted.group(1))
            if progress["lines"] <= 5 or progress["lines"] % 100 == 0 or "Error" in line or "failed" in line or "Abort" in line:
                print(f"[{progress['elapsed_seconds']:.1f}s] {line}", end="", flush=True)
            (out / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
        code = proc.wait()
    progress.update(status="process_finished", exit_code=code,
                    elapsed_seconds=time.monotonic() - started)
    (out / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
    print(json.dumps(progress, indent=2), flush=True)
    result_path = out / "hybrid.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if "reach_abort" in progress:
            result.update(status="incomplete", requested_horizon_reached=False,
                          reach_abort=progress["reach_abort"], abort_time_s=progress.get("abort_time_s"))
            result_path.write_text(json.dumps(result, indent=2) + "\n")
        print(result_path.read_text(), flush=True)
    if code:
        raise RuntimeError(f"MATLAB exited {code}; see {out / 'matlab.log'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--time-step", type=float, default=0.00025)
    parser.add_argument("--order", type=int, default=20)
    parser.add_argument("--matlab", default="/mnt/c/Program Files/MATLAB/R2025a/bin/matlab.exe")
    parser.add_argument("--cora", type=Path,
                        default=Path("/mnt/c/Users/mhcho/AppData/Local/ha_extract/CORA-v2026.1.0"))
    args = parser.parse_args()
    run(args.out.resolve(), args.duration, args.matlab, args.cora.resolve(), args.time_step, args.order)
