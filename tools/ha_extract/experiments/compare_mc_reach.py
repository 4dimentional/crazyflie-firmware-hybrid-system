"""Time-aligned Monte Carlo comparison with the saved CORA position sets.

Also propagate precisely the same initial samples through the affine model.
The position projection is checked to be a box, rather than assuming that
coordinate interval membership implies membership in a general zonotope.
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def metrics(positions, lo, hi, dt, tolerance):
    excess = np.maximum(lo[None, :, :] - positions, positions - hi[None, :, :])
    outside = (excess > tolerance).any(axis=2)
    trajectory, sample, axis = map(int, np.unravel_index(excess.argmax(), excess.shape))
    outside_times = np.flatnonzero(outside.any(axis=0))
    return {
        "trajectories": len(positions),
        "contained_trajectories": int((~outside.any(axis=1)).sum()),
        "outside_trajectories": int(outside.any(axis=1).sum()),
        "outside_samples": int(outside.sum()),
        "samples_checked": int(outside.size),
        "sample_period_s": dt,
        "tolerance_m": tolerance,
        "first_outside_time_s": float(outside_times[0]*dt) if len(outside_times) else None,
        "maximum_coordinate_excess_m": float(max(0, excess.max())),
        "worst": {"trajectory_id_1based": trajectory+1, "time_s": sample*dt,
                  "axis": "xyz"[axis], "value_m": float(positions[trajectory,sample,axis]),
                  "lo_m": float(lo[sample,axis]), "hi_m": float(hi[sample,axis])},
        "outside_at_final_time": int(outside[:,-1].sum()),
    }, outside, np.maximum(excess, 0).max(axis=(0,2))


def main(reach_dir, mc_dir):
    run=json.loads((mc_dir/'run.json').read_text())
    count=run['trajectories']; sample_count=6001; tolerance=1e-7
    with (reach_dir/'model.pkl').open('rb') as stream:P,_,_=pickle.load(stream)
    rows=[P.names.index('plant.o'+str(i)) for i in (1,2,3)]
    signs=np.array([1,-1,-1])
    output=loadmat(reach_dir/'scheduled/output.mat')
    def convert(key):
        a=output[key+'lo'][rows,:].T*signs
        b=output[key+'hi'][rows,:].T*signs
        return np.minimum(a,b),np.maximum(a,b)
    point_lo,point_hi=convert('')
    tube_lo,tube_hi=convert('tube_')
    times=np.arange(sample_count)*0.0005
    tube_indices=np.arange(sample_count)//2
    positions=np.memmap(mc_dir/'positions.bin',dtype='<f8',mode='r',shape=(count,sample_count,3))
    point_result,point_outside,point_excess=metrics(positions[:,::2],point_lo,point_hi,0.001,tolerance)
    tube_result,tube_outside,tube_excess=metrics(positions,tube_lo[tube_indices],tube_hi[tube_indices],0.0005,tolerance)

    inp=loadmat(reach_dir/'scheduled/input.mat')
    E=inp['E']; resets=list(inp['reset_maps'].ravel());seq=inp['seq'].ravel().astype(int)-1
    Z=np.column_stack((inp['centre0'].ravel(),inp['generators0']))
    initial=np.load(mc_dir/'initial_plant.npy')
    beta=np.zeros((Z.shape[1]-1,count))
    for j in range(beta.shape[0]):
        row=np.flatnonzero(Z[:,j+1])
        if len(row)!=1:raise ValueError('Expected one independent plant uncertainty per initial generator')
        row=int(row[0]); state=P.names[row].removeprefix('plant.')
        beta[j]=(initial[:,P.net.plant.states.index(state)]-Z[row,0])/Z[row,j+1]
    if np.max(np.abs(beta))>1+1e-12:raise ValueError('Samples do not belong to the initial box')
    affine=np.memmap(mc_dir/'affine_positions.bin',dtype='<f8',mode='w+',shape=(count,sample_count,3))
    max_projection_cross_axis=0.0;max_cora_difference=0.0
    def save(k,Z):
        nonlocal max_projection_cross_axis,max_cora_difference
        C=Z[rows,0]*signs;G=Z[rows,1:]*signs[:,None]
        # A generator that affects two axes would make the projection non-box.
        max_projection_cross_axis=max(max_projection_cross_axis,float(np.sort(abs(G),axis=0)[-2].max()))
        affine[:,k,:]=(C[:,None]+G@beta).T
        if k%2==0:
            lower=C-np.abs(G).sum(axis=1);upper=C+np.abs(G).sum(axis=1)
            max_cora_difference=max(max_cora_difference,float(np.max(np.abs(lower-point_lo[k//2]))),
                                    float(np.max(np.abs(upper-point_hi[k//2]))))
    save(0,Z)
    for k,ti in enumerate(seq):
        Z=E@Z;save(2*k+1,Z)
        Z=E@(resets[ti]@Z);save(2*k+2,Z)
    affine.flush()
    if max_projection_cross_axis>1e-13:
        raise AssertionError('The exact position projection is not a box; interval membership alone is insufficient')
    if max_cora_difference>1e-10:raise AssertionError('Affine propagation disagrees with CORA point sets')
    affine_points,_,_=metrics(affine[:,::2],point_lo,point_hi,0.001,tolerance)
    affine_tube,_,_=metrics(affine,tube_lo[tube_indices],tube_hi[tube_indices],0.0005,tolerance)
    if affine_points['outside_trajectories'] or affine_tube['outside_trajectories']:
        raise AssertionError('Same-model Monte Carlo is not contained')
    summary={
        'experiment':run,
        'nonlinear_C_vs_CORA_time_points':point_result,
        'nonlinear_C_vs_CORA_continuous_tube':tube_result,
        'affine_MC_vs_CORA_time_points':affine_points,
        'affine_MC_vs_CORA_continuous_tube':affine_tube,
        'projection_validation':{'position_projection_is_axis_aligned_box':True,
                                 'max_second_axis_generator_component_m':max_projection_cross_axis,
                                 'max_CORA_vs_affine_box_difference_m':max_cora_difference},
        'C_vs_affine_max_position_difference_m':float(np.max(np.abs(positions-affine))),
        'C_final_position_lo_m':positions[:,-1].min(axis=0).tolist(),
        'C_final_position_hi_m':positions[:,-1].max(axis=0).tolist(),
        'CORA_final_position_lo_m':point_lo[-1].tolist(),
        'CORA_final_position_hi_m':point_hi[-1].tolist(),
        'interpretation':'The previous CORA result encloses the fixed-branch hover-linearized model. '
                         'It excludes nonlinear plant/sensor remainders, firmware quantization and nonlinear actuator errors. '
                         'Finite Monte Carlo sampling is a consistency check, not a proof for every initial state or continuous time.',
    }
    (mc_dir/'comparison.json').write_text(json.dumps(summary,indent=2))
    np.savez_compressed(mc_dir/'comparison_arrays.npz',time=times,point_lo=point_lo,point_hi=point_hi,
                        tube_lo=tube_lo,tube_hi=tube_hi,point_outside=point_outside,tube_outside=tube_outside,
                        point_excess=point_excess,tube_excess=tube_excess)
    with (mc_dir/'containment_by_time.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['time_s','tube_outside_trajectories','tube_max_excess_m',
                         'point_outside_trajectories','point_max_excess_m'])
        for k,t in enumerate(times):
            writer.writerow([t,int(tube_outside[:,k].sum()),tube_excess[k],
                             int(point_outside[:,k//2].sum()) if k%2==0 else '',
                             point_excess[k//2] if k%2==0 else ''])
    print(json.dumps({k:v for k,v in summary.items() if k!='experiment'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reach-dir',type=Path,required=True)
    parser.add_argument('--mc-dir',type=Path,required=True)
    args=parser.parse_args()
    main(args.reach_dir.resolve(),args.mc_dir.resolve())
