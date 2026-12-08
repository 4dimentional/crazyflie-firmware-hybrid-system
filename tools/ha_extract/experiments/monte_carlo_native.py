"""Monte Carlo controller-in-the-loop runs using the repository's original C.

The loop matches closed_loop.run_c: an ideal estimator, double-precision gyro
filter with firmware coefficients, controllerPid at (k-1/2) ms, the compiled
firmware actuator chain, and plant.findeoms. Native RK4 replaces per-tick
MATLAB Engine calls. Every trajectory runs in a fresh fork from a parent
that has never initialized the controller, preserving file/function statics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np
import sympy as sp

from ha_extract import automaton, plant as pl
from ha_extract.cdg import function_definitions
from ha_extract.harness import Harness
from ha_extract.parse import REPO_ROOT, parse_file
from ha_extract.project import ProjectIndex
from reach_position_batch import HOLD, RADII, SETPOINT


DRIVER = r'''
#include <sys/mman.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
void mc_init(void);
void mc_step(unsigned tick, const double *inputs, double *regs);
void mc_actuator(const double *regs, double *u);
void mc_rhs(const double *x, const double *u, double *dx);
void mc_inputs(const double *x, double *d1, double *d2, double *inputs);
#define NINPUTS @NINPUTS@
static void advance(double *x, const double *u, int substeps) {
    double h = 0.0005/substeps, a[12],b[12],c[12],d[12],tmp[12];
    for(int sub=0;sub<substeps;sub++) {
        mc_rhs(x,u,a);
        for(int j=0;j<12;j++) tmp[j]=x[j]+h*a[j]/2;
        mc_rhs(tmp,u,b);
        for(int j=0;j<12;j++) tmp[j]=x[j]+h*b[j]/2;
        mc_rhs(tmp,u,c);
        for(int j=0;j<12;j++) tmp[j]=x[j]+h*c[j];
        mc_rhs(tmp,u,d);
        for(int j=0;j<12;j++) x[j]+=h*(a[j]+2*b[j]+2*c[j]+d[j])/6;
    }
}
static void store_position(double *dest,const double *x) {
    dest[0]=x[0]; dest[1]=-x[1]; dest[2]=-x[2];
}
static int run_one(const double *initial,double *output,int calls,int substeps,const char *trace) {
    double x[12],u[4]={0},regs[4]={0},d1[3]={0},d2[3]={0},inputs[NINPUTS];
    memcpy(x,initial,12*sizeof(double));
    FILE *log = trace ? fopen(trace,"w") : NULL;
    if(trace && !log) return 3;
    mc_init(); store_position(output,x);
    for(unsigned k=1;k<=(unsigned)calls;k++) {
        advance(x,u,substeps);
        store_position(output+(2*k-1)*3,x);
        mc_inputs(x,d1,d2,inputs);
        mc_step(k,inputs,regs);
        if(log) {
            fprintf(log,"%u",k);
            for(int j=0;j<NINPUTS;j++) fprintf(log,",%.17g",inputs[j]);
            for(int j=0;j<4;j++) fprintf(log,",%.17g",regs[j]);
            fprintf(log,"\n");
        }
        mc_actuator(regs,u);
        advance(x,u,substeps);
        store_position(output+2*k*3,x);
        for(int j=0;j<12;j++) if(!isfinite(x[j])) return 4;
    }
    if(log) fclose(log);
    return 0;
}
int main(int argc,char **argv) {
    if(argc<8) return 2;
    int count=atoi(argv[3]),calls=atoi(argv[4]),workers=atoi(argv[5]),substeps=atoi(argv[6]);
    const char *trace=strcmp(argv[7],"-")==0 ? NULL : argv[7];
    if(count<1 || calls<1 || workers<1 || substeps<1 || (trace && count!=1)) return 2;
    FILE *in=fopen(argv[1],"rb"); if(!in) return 2;
    double *initial=malloc((size_t)count*12*sizeof(double));
    if(fread(initial,sizeof(double),(size_t)count*12,in)!=(size_t)count*12) return 2;
    fclose(in);
    size_t stride=(size_t)(2*calls+1)*3, bytes=(size_t)count*stride*sizeof(double);
    int fd=open(argv[2],O_RDWR|O_CREAT|O_EXCL,0600); if(fd<0) {perror("output"); return 2;}
    if(ftruncate(fd,bytes)) return 2;
    double *output=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    if(output==MAP_FAILED) return 2;
    int active=0,completed=0,failed=0;
    for(int i=0;i<count;i++) {
        if(active>=workers) {
            int status; if(wait(&status)<0) return 2; active--;completed++;
            if(!WIFEXITED(status)||WEXITSTATUS(status)) failed++;
        }
        pid_t pid=fork(); if(pid<0) return 2;
        if(pid==0) _exit(run_one(initial+12*i,output+stride*i,calls,substeps,trace));
        active++;
        if((i+1)%100==0) {printf("Launched %d/%d trajectories\n",i+1,count);fflush(stdout);}
    }
    while(active) {
        int status; if(wait(&status)<0) return 2; active--;completed++;
        if(!WIFEXITED(status)||WEXITSTATUS(status)) failed++;
    }
    msync(output,bytes,MS_SYNC);munmap(output,bytes);close(fd);free(initial);
    printf("Completed %d trajectories, %d failures\n",completed,failed);
    return failed ? 1 : 0;
}
'''


def expression_c(e, names):
    return sp.ccode(sp.sympify(e).xreplace({s:sp.Symbol(t) for s,t in names.items()}))


def build(directory, P):
    p=P.net.plant
    parsed=parse_file('src/modules/src/controller/controller_pid.c')
    if not parsed.ok: raise RuntimeError([str(d) for d in parsed.errors])
    fn=next(f for f in function_definitions(parsed.tu) if f.spelling=='controllerPid')
    a,_=automaton.automaton_for(parsed.tu,fn,modes={HOLD:['Monte Carlo position hold']})
    h=Harness(fn,[fn.location.file.name]+a.callee_files,ProjectIndex(parsed.tu))
    numbers=h.constants(['modeAbs','modeDisable','modeVelocity'])
    # The extractor treats constrain as a primitive. Include its original C
    # implementation explicitly (a cached constants harness does not update files).
    numeric_source=str(REPO_ROOT/'src/utils/src/num.c')
    if numeric_source not in h.files:h.files.append(numeric_source)
    inputs=sorted(set(p.sensors)|set(a.domain.c_paths())|set(SETPOINT))
    mode_values={path:numbers.get(value,float(value=='true'))
                 for path,value in zip(a.domain.c_paths(),HOLD)}
    declarations=''.join(f'static {arg.type} v_{arg.name};\n' for arg in h.params if arg.pointer)
    body=h._prelude()+declarations+'\nvoid mc_init(void) { controllerPidInit(); }\n'
    body+='void mc_step(unsigned tick,const double *inputs,double *regs) {\n'
    body+=''.join(f'  {h.c_lvalue(name)}=inputs[{i}];\n' for i,name in enumerate(inputs))
    call=', '.join('&v_'+arg.name if arg.pointer else 'tick' for arg in h.params)
    body+=f'  controllerPid({call});\n'
    body+=''.join(f'  regs[{i}]={h.c_lvalue(name)};\n' for i,name in enumerate(p.registers))+'}\n'
    (directory/'controller.c').write_text(body)

    # Reuse the exact host-compiled firmware actuator source from plant.py.
    actuator_exe=pl._actuator_program(p.build)
    actuator=actuator_exe.with_suffix('.c').read_text().split('int main(void)')[0]
    actuator+='\nvoid mc_actuator(const double *regs,double *u) {\n'
    actuator+='  control_t c={0}; motors_thrust_uncapped_t un,comp; motors_thrust_pwm_t pwm;\n'
    actuator+='  c.controlMode=controlModeLegacy;c.thrust=(float)regs[0];c.roll=(int16_t)regs[1];c.pitch=(int16_t)regs[2];c.yaw=(int16_t)regs[3];\n'
    actuator+='  powerDistribution(&c,&un);\n'
    actuator+=f'  for(int i=0;i<4;i++) comp.list[i]=motorsCompensateBatteryVoltage(i,un.list[i],(float){p.vbat!r});\n'
    actuator+='  powerDistributionCap(&comp,&pwm); double forces[4],wrench[4]={0};\n'
    K=p.constants
    actuator+=f'  for(int i=0;i<4;i++) {{ double v={p.vbat!r}*pwm.list[i]/65535.0; forces[i]=pwm.list[i]>0 ? '
    actuator+=' + '.join(f'{K[f"VMOTOR2THRUST{k}"]!r}'+('*v'*k) for k in range(4))+' : 0.0; }\n'
    for i,row in enumerate(p.wrench_matrix()):
        actuator+=f'  wrench[{i}]='+' + '.join(f'({x!r})*forces[{j}]' for j,x in enumerate(row))+';\n'
    w=sp.symbols('w1:5',real=True)
    for i,e in enumerate(pl.rigid_body_inputs(w)):
        actuator+=f'  u[{i}]={expression_c(e,{s:f"wrench[{j}]" for j,s in enumerate(w)})};\n'
    actuator+='}\n';(directory/'actuator.c').write_text(actuator)

    xs=sp.symbols(pl.STATES,real=True);us=sp.symbols(pl.INPUTS,real=True)
    names={**{s:f'x[{i}]' for i,s in enumerate(xs)},**{s:f'u[{i}]' for i,s in enumerate(us)}}
    replacements,exprs=sp.cse(p.rhs,symbols=sp.numbered_symbols('temp_'))
    code='#include <math.h>\nvoid mc_rhs(const double *x,const double *u,double *dx) {\n'
    for name,e in replacements: code+=f'  const double {name}={expression_c(e,names)};\n'
    for i,e in enumerate(exprs): code+=f'  dx[{i}]={expression_c(e,names)};\n'
    code+='}\nvoid mc_inputs(const double *x,double *d1,double *d2,double *inputs) {\n'
    for i,name in enumerate(inputs):
        e=p.sensors.get(name,mode_values.get(name,SETPOINT.get(name,0.0)))
        code+=f'  inputs[{i}]={expression_c(e,names)};\n'
        if name in p.filters:
            axis='xyz'.index(name[-1]);coeff=p.filters[name]
            code+=f'  {{ const double d0=inputs[{i}]-d1[{axis}]*({coeff["a1"]!r})-d2[{axis}]*({coeff["a2"]!r});\n'
            code+=f'  inputs[{i}]=d0*({coeff["b0"]!r})+d1[{axis}]*({coeff["b1"]!r})+d2[{axis}]*({coeff["b2"]!r}); d2[{axis}]=d1[{axis}];d1[{axis}]=d0; }}\n'
    code+='}\n';(directory/'plant.c').write_text(code)
    (directory/'driver.c').write_text(DRIVER.replace('@NINPUTS@',str(len(inputs))))
    common=['gcc','-O2','-std=gnu11','-fno-fast-math','-ffp-contract=off','-fno-strict-aliasing','-w']
    commands=[]
    for name in ('controller','actuator','plant','driver'):
        flags=h._flags() if name=='controller' else [a for a in pl.build_args(p.build) if a.startswith(('-I','-D','-std'))] if name=='actuator' else []
        command=[*common,*flags,'-c',str(directory/f'{name}.c'),'-o',str(directory/f'{name}.o')]
        subprocess.run(command,check=True,capture_output=True);commands.append(command)
    exe=directory/'simulate_mc'
    command=['gcc',*[str(directory/f'{n}.o') for n in ('controller','actuator','plant','driver')],'-lm','-o',str(exe)]
    subprocess.run(command,check=True,capture_output=True);commands.append(command)
    manifest={'inputs':inputs,'registers':p.registers,'controller_sources':h.files,
              'commands':commands,'firmware':p.build.record(),
              'source_sha256':{str(f):hashlib.sha256(Path(f).read_bytes()).hexdigest()
                               for f in [*h.files,*directory.glob('*.c')]}}
    (directory/'build_manifest.json').write_text(json.dumps(manifest,indent=2))
    return exe,h,inputs


def launch(exe, initial, output, count, calls=3000, workers=8, substeps=1, trace=None):
    started=time.time()
    subprocess.run([str(exe),str(initial),str(output),str(count),str(calls),str(workers),
                    str(substeps),str(trace) if trace else '-'],check=True)
    return time.time()-started


def main(reach_dir,output,count,seed):
    output.mkdir(parents=True)
    native=output/'native';native.mkdir()
    with (reach_dir/'model.pkl').open('rb') as stream:P,_,_=pickle.load(stream)
    exe,h,inputs=build(native,P)
    print('Built native controller and nonlinear plant.',flush=True)
    radius=np.array([RADII[s] for s in P.net.plant.states])
    rng=np.random.default_rng(seed)
    initial=np.asarray(P.net.plant.hover())+rng.uniform(-1,1,(count,12))*radius
    initial.astype('<f8').tofile(output/'initial.bin')
    np.save(output/'initial_plant.npy',initial)
    initial[:1].astype('<f8').tofile(output/'pilot_initial.bin')
    launch(exe,output/'pilot_initial.bin',output/'pilot.bin',1,calls=100,workers=1,trace=output/'pilot_trace.csv')
    trace=np.loadtxt(output/'pilot_trace.csv',delimiter=',')
    runner=h.live([],inputs,list(P.net.plant.registers));runner.start([])
    expected=[]
    try:
        for row in trace:expected.append(runner.call(int(row[0]),row[1:1+len(inputs)].tolist()))
    finally:runner.close()
    error=float(np.max(np.abs(np.asarray(expected)-trace[:,-4:])))
    if error!=0:raise AssertionError(f'Native controller differs from existing C live harness by {error}')
    print('100 controller calls exactly match the existing C live harness.',flush=True)
    initial[:8].astype('<f8').tofile(output/'convergence_initial.bin')
    launch(exe,output/'convergence_initial.bin',output/'coarse.bin',8)
    launch(exe,output/'convergence_initial.bin',output/'fine.bin',8,substeps=2)
    coarse=np.memmap(output/'coarse.bin',dtype='<f8',mode='r',shape=(8,6001,3))
    fine=np.memmap(output/'fine.bin',dtype='<f8',mode='r',shape=(8,6001,3))
    ode_error=float(np.max(np.abs(coarse-fine)))
    if ode_error>1e-5:raise AssertionError(f'Halving RK4 step changed positions by {ode_error} m')
    elapsed=launch(exe,output/'initial.bin',output/'positions.bin',count)
    positions=np.memmap(output/'positions.bin',dtype='<f8',mode='r',shape=(count,6001,3))
    if not np.all(np.isfinite(positions)):raise AssertionError('Nonfinite trajectory')
    # An independent process with the same initial condition must reproduce run 0.
    repeat_difference=float(np.max(np.abs(positions[0]-coarse[0])))
    if repeat_difference!=0:raise AssertionError('Process isolation / repeatability failed')
    record={'trajectories':count,'seed':seed,'distribution':'independent uniform over the 12-dimensional initial box',
            'initial_radius_plant_order':radius.tolist(),'plant_state_order':P.net.plant.states,
            'initial_centre_plant':P.net.plant.hover(),'target_firmware':[0,0,0.5],
            'duration_s':3.0,'controller_period_s':0.001,'controller_call_times':'(k-0.5)*0.001, k=1..3000',
            'output_sample_period_s':0.0005,'position_frame':'firmware x/y/z, z up',
            'elapsed_s':elapsed,'integration':'RK4, maximum step 0.5 ms, zero-order-held actuator inputs',
            'validation':{'C_harness_calls':100,'max_C_harness_error':error,
                          'RK4_half_step_trajectories':8,'max_RK4_half_step_position_difference_m':ode_error,
                          'repeatability_difference_m':repeat_difference},
            'scope':'controller-level software in the loop: original controllerPid and actuator C, nonlinear findeoms plant, ideal estimator, gyro LPF',
            'not_executed':['RTOS scheduler','commander','supervisor/arming','state estimator','sensor noise','motor lag'],
            'reach_result':str(reach_dir/'scheduled/result.json')}
    (output/'run.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reach-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--count',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=20261206)
    args=parser.parse_args()
    try:main(args.reach_dir.resolve(),args.out.resolve(),args.count,args.seed)
    except subprocess.CalledProcessError as exc:
        if exc.stderr:print(exc.stderr.decode() if isinstance(exc.stderr,bytes) else exc.stderr,file=__import__('sys').stderr)
        raise
