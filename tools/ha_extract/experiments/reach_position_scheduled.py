"""CORA reach for the same fixed-mode model, exploiting its known jump times.

At integer milliseconds the call clock is T/2. One step is therefore exactly
hold(T/2), extracted reset, hold(T/2). The affine augmented hold matrix is
nilpotent, so its exponential is a finite polynomial. CORA's linearSysDT
reach propagates these time-varying maps. Interval bounds on that polynomial
enclose both half-periods, including every time between the samples.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from ha_extract import parallel
from reach_position_batch import RADII, matlab_path, quoted


def main(directory: Path, executable: str, cora: Path):
    with (directory / "model.pkl").open("rb") as stream:
        P, _, provenance = pickle.load(stream)
    out = directory / "scheduled"
    out.mkdir()
    n, nc = len(P.names), len(P.ctrl)
    calls, T = 3000, P.net.T
    F = np.zeros((n + 1, n + 1))
    F[nc:n, nc:n] = P.Ap
    F[nc:n, P.regs] = P.Bp
    F[nc:n, n] = P.cp
    F[P.ctrl.index("c"), n] = 1
    powers = []
    power = np.eye(n + 1)
    for k in range(1, 10):
        power = power @ F
        if np.count_nonzero(power) == 0:
            break
        powers.append(power / math.factorial(k))
    else:
        raise ValueError("Hold matrix is not nilpotent; no unbounded Taylor truncation is allowed")
    E = np.eye(n + 1) + sum((T / 2) ** k * A for k, A in enumerate(powers, 1))
    resets = []
    outgoing = {}
    for i, tr in enumerate(P.trans):
        outgoing.setdefault(tr.src, []).append(i)
        R = np.eye(n + 1)
        for row, coeffs in tr.A.items():
            R[row, :] = 0
            for col, value in coeffs.items(): R[row, col] = value
            for col, value in tr.B.get(row, {}).items(): R[row, nc + col] = value
            R[row, n] = tr.r.get(row, 0)
        resets.append(R)
    if any(len(ts) != 1 for ts in outgoing.values()):
        raise ValueError("A fixed schedule requires exactly one refined transition per location")
    loc, sequence, locations = P.start, [], [P.start]
    for _ in range(calls):
        ti = outgoing[loc][0]
        sequence.append(ti)
        loc = P.trans[ti].dst
        locations.append(loc)
    c = np.r_[parallel.point(P, P.net.plant.hover((0, 0, 0.5))), 1.0]
    G = np.zeros((n + 1, len(RADII)))
    for j, (name, radius) in enumerate(RADII.items()):
        G[P.names.index("plant." + name), j] = radius
    rows, meta = [], []
    for ti, tr in enumerate(P.trans):
        for gi, region in enumerate(tr.regions):
            for con in region:
                rows.append([con.row.get(i, 0) for i in range(n)] + [con.off])
                meta.append((ti, "region", gi, con.text))
        for con in tr.checks:
            rows.append([con.row.get(i, 0) for i in range(n)] + [con.off])
            meta.append((ti, "site", 0, con.text))
    motor = np.zeros((4, n + 1))
    motor[:, P.regs] = P.net.actuator["mixer"]
    def cells(values):
        result = np.empty((1, len(values)), dtype=object)
        for i, value in enumerate(values): result[0, i] = value
        return result
    savemat(out / "input.mat", {"E": E, "reset_maps": cells(resets),
            "flow_powers": cells(powers), "seq": np.asarray(sequence, dtype=float)[None, :] + 1,
            "centre0": c[:, None], "generators0": G, "H": np.asarray(rows), "motor": motor,
            "T": T, "calls": float(calls), "n": float(n)}, do_compression=True)
    windows = executable.lower().endswith(".exe")
    code = f"""restoredefaultpath;
addpath(genpath({quoted(matlab_path(cora, windows))}));
load('input.mat');
naug = n+1;
Ac = cell(1,calls); Bc = cell(1,calls); Cc = cell(1,calls); Dc = cell(1,calls);
for i = 1:calls
    Ac{{i}} = E * reset_maps{{seq(i)}} * E;
    Bc{{i}} = zeros(naug,1); Cc{{i}} = eye(naug); Dc{{i}} = zeros(naug,1);
end
for j = 1:numel(flow_powers), flow_powers{{j}} = sparse(flow_powers{{j}}); end
sys = linearSysDT('scheduled_PID',Ac,Bc,[],Cc,Dc,T);
params = struct('R0',zonotope(centre0,generators0),'U',zonotope(0),'tFinal',calls*T);
options = struct('zonotopeOrder',200,'verbose',false);
started = tic;
R = reach(sys,params,options);
reach_seconds = toc(started);
fprintf('CORA linearSysDT reach: %.3f s, %d time-point sets.\\n',reach_seconds,numel(R.timePoint.set));
lo = zeros(n,calls+1); hi = lo; tube_lo = lo; tube_hi = lo;
sup_rows = zeros(size(H,1),calls); motor_lo = zeros(4,calls); motor_hi = motor_lo;
max_generator_count = 0;
for i = 1:calls+1
    Z = R.timePoint.set{{i}};
    II = interval(Z); lo(:,i) = infimum(II(1:n)); hi(:,i) = supremum(II(1:n));
    max_generator_count = max(max_generator_count,size(generators(Z),2));
    if i <= calls
        Zpre = E*Z;
        sup_rows(:,i) = H*center(Zpre) + sum(abs(H*generators(Zpre)),2);
        Zpost = reset_maps{{seq(i)}}*Zpre;
        mc = motor*center(Zpost); mr = sum(abs(motor*generators(Zpost)),2);
        motor_lo(:,i) = mc-mr; motor_hi(:,i) = mc+mr;
        first = half_tube(Z,flow_powers,T/2);
        second = half_tube(Zpost,flow_powers,T/2);
        all_times = first | second;
        tube_lo(:,i) = infimum(all_times(1:n)); tube_hi(:,i) = supremum(all_times(1:n));
    else
        tube_lo(:,i) = lo(:,i); tube_hi(:,i) = hi(:,i);
    end
    if mod(i,500)==0, fprintf('Enclosed and checked %d / %d periods.\\n',i,calls); end
end
elapsed_seconds = toc(started); matlab_version = version;
save('output.mat','lo','hi','tube_lo','tube_hi','sup_rows','motor_lo','motor_hi', ...
    'reach_seconds','elapsed_seconds','max_generator_count','matlab_version','-v7');
fprintf('Scheduled calculation complete: %.3f s.\\n',elapsed_seconds);

function I = half_tube(Z,powers,h)
% Exact finite polynomial for the hold flow, enclosing each scalar time
% factor in [0,h^j]. Minkowski interval sums conservatively drop dependence.
    I = interval(Z);
    for j = 1:numel(powers)
        D = interval(powers{{j}}*Z);
        I = I + interval(min(0,h^j*infimum(D)),max(0,h^j*supremum(D)));
    end
end
"""
    (out / "run_scheduled.m").write_text(code)
    command = f"cd({quoted(matlab_path(out, windows))}); run('run_scheduled.m');"
    print("Starting scheduled CORA calculation", flush=True)
    with (out / "matlab.log").open("w") as log:
        process = subprocess.Popen([executable, "-batch", command], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in process.stdout:
            log.write(line); log.flush(); print(line, end="", flush=True)
        status = process.wait()
    if status: raise RuntimeError(f"MATLAB failed with {status}: {out / 'matlab.log'}")
    data = loadmat(out / "output.mat")
    sup = data["sup_rows"]
    violations, checked = [], 0
    for k, ti in enumerate(sequence):
        tr = P.trans[ti]
        inside = any(all(sup[r,k] <= 1e-9 for r,(t,kind,g,_) in enumerate(meta)
                         if t==ti and kind=="region" and g==gi) for gi in range(len(tr.regions)))
        if not inside: violations.append(f"visit {k+1}: set is outside the selected location region")
        for r,(t,kind,_,label) in enumerate(meta):
            if t==ti and kind=="site":
                checked += 1
                if sup[r,k]>1e-9: violations.append(f"visit {k+1}: {label} (by {sup[r,k]:.6g})")
        for m in range(4):
            checked += 1
            low, high = data['motor_lo'][m,k], data['motor_hi'][m,k]
            off = abs(low)<=1e-10 and abs(high)<=1e-10
            if not off and (low<P.net.actuator['lo']-1e-9 or high>P.net.actuator['hi']+1e-9):
                violations.append(f"visit {k+1}: motor {m+1} in [{low},{high}]")
    times = np.arange(calls+1)*T
    visits = [{"i":i,"loc":P.locs[locations[i]],"parent":i,"t":float(times[i]),
               "lo":data['lo'][:,i].tolist(),"hi":data['hi'][:,i].tolist(),
               "tube_lo":data['tube_lo'][:,i].tolist(),"tube_hi":data['tube_hi'][:,i].tolist()}
              for i in range(calls+1)]
    end_times = np.r_[times[1:],times[-1]]
    result = {"names":P.names,"locs":P.locs,"notes":P.notes,"T":T,"calls":calls,
              "duration_s":calls*T,"radius":RADII,"reach_time_step_s":T,
              "tube_segment_s":T/2,"reach_time_s":float(data['reach_seconds'].item()),
              "total_enclosure_time_s":float(data['elapsed_seconds'].item()),
              "checked":checked,"violations":violations,"visits":visits,"sims":[],
              "build":provenance['firmware'],"end_t":end_times.tolist(),
              "end_lo":np.column_stack([data['lo'][:,1:],data['lo'][:,-1]]).T.tolist(),
              "end_hi":np.column_stack([data['hi'][:,1:],data['hi'][:,-1]]).T.tolist(),
              "method":"CORA linearSysDT/reach on exactly scheduled affine maps",
              "continuous_tube":"interval enclosure of finite nilpotent hold polynomial on both half-periods",
              "hold_polynomial_degree":len(powers),
              "max_generator_count":int(data['max_generator_count'].item()),
              "matlab_version":str(data['matlab_version'].ravel()[0])}
    (out/'result.json').write_text(json.dumps(result))
    # Use the same independent reference without duplicating its binary data.
    (out/'affine_reference.npz').symlink_to('../affine_reference.npz')
    print(f"Saved scheduled result; {checked} checks; {len(violations)} violations.",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--matlab',required=True)
    parser.add_argument('--cora',type=Path,required=True)
    args=parser.parse_args()
    main(args.directory.resolve(),args.matlab,args.cora.resolve())
