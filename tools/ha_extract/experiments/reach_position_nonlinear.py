"""Scheduled CORA nonlinear reachability with the extracted PID controller.

The exact nonlinear findeoms flow and lifted trigonometric sensor terms are
retained. Known controller call times avoid hybrid guard intersection. Every
chosen branch and the actuator's unsaturated domain are checked on whole sets.
No Monte Carlo data are used to construct reachable sets.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import subprocess
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.io import loadmat, savemat

from ha_extract import api,automaton,lti,plant,reach
from ha_extract.cdg import function_definitions
from ha_extract.parse import parse_file
from reach_position_batch import HOLD,SETPOINT,RADII,matlab_path,quoted


def cells(items):
    out=np.empty((1,len(items)),dtype=object)
    for i,item in enumerate(items):out[0,i]=item
    return out


def prepare(directory,affine_dir):
    directory.mkdir(parents=True,exist_ok=True)
    p=plant.target_plant()
    parsed=parse_file('src/modules/src/controller/controller_pid.c')
    fn=next(f for f in function_definitions(parsed.tu) if f.spelling=='controllerPid')
    a,_=automaton.automaton_for(parsed.tu,fn,modes={HOLD:['nonlinear position-hold reachability']})
    models=lti.build(parsed.tu,fn,a=a,phases=True,check=True,trials=40,workers=1)
    checks=[dataclasses.asdict(c) for c in models.checks]
    if any(not c.ok for c in models.checks):raise RuntimeError('C controller validation failed')
    (directory/'controller_validation.json').write_text(json.dumps(checks,indent=2))
    net=reach.build(models,api._mode_values(fn,a,models),p,HOLD,SETPOINT)
    centre,cols=reach.initial_set(net,p.hover(),RADII)
    c=np.array(centre);G=np.array(cols).T
    resets=[];guards=[];sites=[]
    for tr in net.trans:
        R=np.eye(net.n+1)
        for row,(coeff,off) in tr.reset.items():
            R[row,:]=0
            for j,value in coeff.items():R[row,j]=value
            R[row,-1]=off
        resets.append(R)
        guards.append(np.array([[con.row.get(i,0) for i in range(net.n)]+[con.off] for con in tr.guard]).reshape(-1,net.n+1))
        sites.append(np.array([[con.row.get(i,0) for i in range(net.n)]+[con.off] for con in tr.checks]).reshape(-1,net.n+1))
    # Keep every coordinate whose value can depend on the initial uncertainty.
    # Other coordinates (call clock and overwritten configuration registers)
    # are maintained as exact scalar values outside the zonotope.
    uncertain=set(np.flatnonzero(np.any(G!=0,axis=1)))
    while True:
        previous=set(uncertain)
        for R in resets:
            uncertain.update(np.flatnonzero(np.any(R[:,sorted(uncertain)]!=0,axis=1)))
        for name,e in net.flow.items():
            if any(net.names[i] in {str(s) for s in e.free_symbols} for i in uncertain):
                uncertain.add(net.col(name))
        if uncertain==previous:break
    active=sorted(uncertain);fixed=sorted(set(range(net.n))-uncertain)
    if any(net.names[i] in {str(s) for e in net.flow.values() for s in e.free_symbols} for i in fixed):
        raise RuntimeError('A deterministic state enters the nonlinear flow; parameterize it explicitly')
    with (affine_dir/'model.pkl').open('rb') as f:old,_,_=pickle.load(f)
    old_bounds=loadmat(affine_dir/'scheduled/output.mat')
    scale=np.maximum(np.abs(c)+np.abs(G).sum(axis=1),1e-3)
    for i,name in enumerate(net.names):
        if name in old.names:
            j=old.names.index(name)
            scale[i]=max(scale[i],np.max(np.abs(old_bounds['tube_lo'][j])),np.max(np.abs(old_bounds['tube_hi'][j])))
    names={sp.Symbol(net.names[i],real=True):f'({scale[i]:.17g}*x({j+1}))' for j,i in enumerate(active)}
    code='function dx = cf_nonlinear_scaled(x,u)\ndx=0*x;\n'
    for j,i in enumerate(active):
        e=net.flow.get(net.names[i],sp.Integer(0))/scale[i]
        if e!=0:code+=f'dx({j+1})={plant._mcode(e,names)};\n'
    code+='end\n';(directory/'cf_nonlinear_scaled.m').write_text(code)
    motor=np.zeros((4,net.n+1))
    for i,row in enumerate(net.motor_rows()):
        for j,value in row.items():motor[i,j]=value
    mat={'centre0':c[:,None],'generators0':G,'scale':scale[:,None],
         'active':np.array(active,dtype=float)[None,:]+1,'fixed':np.array(fixed,dtype=float)[None,:]+1,
         'reset_maps':cells(resets),'guards':cells(guards),'sites':cells(sites),
         'sources':np.array([t.src+1 for t in net.trans],dtype=float)[None,:],
         'targets':np.array([t.dst+1 for t in net.trans],dtype=float)[None,:],
         'start_location':float(net.start+1),'clock_index':float(net.col('c')+1),
         'position_indices':np.array([net.col('plant.o'+str(i))+1 for i in (1,2,3)],dtype=float)[None,:],
         'motor':motor,'motor_lo':net.actuator['lo'],'motor_hi':net.actuator['hi']}
    savemat(directory/'input.mat',mat,do_compression=True)
    with (directory/'model.pkl').open('wb') as f:pickle.dump(net,f)
    record={'firmware':p.build.record(),'names':net.names,'active_names':[net.names[i] for i in active],
            'fixed_names':[net.names[i] for i in fixed],'lifted_terms':{k:str(v) for k,v in net.zeta.items()},
            'initial_radius':RADII,'initial_position_m':[0,0,.5],'target_position_m':[0,0,.5],
            'plant':'full nonlinear findeoms rigid body','controller':'extracted PID with nonlinear sensor transforms and checked nominal branches',
            'actuator':'linear calibrated actuator on its checked unsaturated domain',
            'excluded_errors':['integer truncation','float32 rounding'],'CORA':'v2026.1.0',
            'construction_does_not_use_Monte_Carlo':True}
    (directory/'model.json').write_text(json.dumps(record,indent=2))
    print(f'Prepared {net.n} states; {len(active)} uncertain coordinates, {len(net.zeta)} lifted terms.',flush=True)


def prepare_refresh(directory):
    """Re-enclose exact lifted-state invariants with a Taylor remainder.

    The map is the identity on every concrete reachable state, since each
    zeta equals its defining sensor function. Applying it to an outer set
    therefore remains sound while removing accumulated lifting drift.
    """
    with (directory/'model.pkl').open('rb') as f:net=pickle.load(f)
    d=loadmat(directory/'input.mat');active=d['active'].ravel().astype(int)-1;sc=d['scale'].ravel()
    symbols={sp.Symbol(net.names[i],real=True):sp.Symbol(f's{j}',real=True)*sc[i] for j,i in enumerate(active)}
    sv=[sp.Symbol(f's{j}',real=True) for j in range(len(active))]
    cn={s:f'c({j+1})' for j,s in enumerate(sv)};iv={s:f'I({j+1})' for j,s in enumerate(sv)}
    lines=['function Znew=cf_refresh_scaled(Z)',
           '% Sound image under the exact algebraic invariant zeta=n(plant).',
           'c=center(Z);G=generators(Z);I=interval(Z);',
           'r=max(abs(infimum(I)-c),abs(supremum(I)-c));',
           f'cc=c;GG=G;Q=zeros(numel(c),{len(net.zeta)});']
    for z,(name,expr) in enumerate(net.zeta.items()):
        full=net.col(name);row=int(np.flatnonzero(active==full)[0]);e=sp.expand(expr.xreplace(symbols)/sc[full])
        involved=[j for j,s in enumerate(sv) if s in e.free_symbols]
        lines += [f'cc({row+1})={plant._mcode(e,cn)};',f'GG({row+1},:)=0;','err=0;']
        for j in involved:
            v=sp.diff(e,sv[j])
            if v!=0:lines.append(f'GG({row+1},:)=GG({row+1},:)+({plant._mcode(v,cn)})*G({j+1},:);')
            for k in involved:
                v=sp.diff(e,sv[j],sv[k])
                if v!=0:
                    lines.append(f'HH={plant._mcode(v,iv)};')
                    lines.append("if isa(HH,'interval'),hm=max(abs(infimum(HH)),abs(supremum(HH)));else,hm=abs(HH);end")
                    lines.append(f'err=err+0.5*hm*r({j+1})*r({k+1});')
        lines.append(f'Q({row+1},{z+1})=err*(1+1e-12)+1e-15;')
    lines+=['Znew=zonotope(cc,[GG,Q]);','end']
    (directory/'cf_refresh_scaled.m').write_text('\n'.join(lines)+'\n')


MATLAB=r'''restoredefaultpath;
addpath(genpath(@CORA@)); addpath(@DIRECTORY@);
maxNumCompThreads(1);
load('input.mat');
n=numel(active); fulln=numel(centre0); h=0.0005; steps=@STEPS@;
S=diag(scale(active)); Si=diag(1./scale(active));
Z=zonotope(Si*centre0(active),Si*generators0(active,:));
sys=nonlinearSys('cf_nonlinear_scheduled',@cf_nonlinear_scaled,n,1);
params=struct('R0',Z,'U',zonotope(0),'tFinal',h);
options=struct('alg','lin','tensorOrder',2,'timeStep',h,'taylorTerms',4, ...
    'zonotopeOrder',@ORDER@,'verbose',false);
[params,options]=validateOptions(sys,params,options,'FunctionName','reach');
fprintf('Computing nonlinear derivatives for %d states.\n',n);
derivatives(sys,options);
for j=1:options.taylorTerms+1,options.factor(j)=h^j/factorial(j);end
options.t=0;
det=centre0;loc=start_location;
lo=zeros(fulln,steps+1);hi=lo;tube_lo=lo;tube_hi=lo;
lo(:,1)=centre0-sum(abs(generators0),2);hi(:,1)=centre0+sum(abs(generators0),2);
checked=0;max_site=-inf;max_generators=0;selected=zeros(1,ceil(steps/2));lastError=zeros(n,1);
projections=cell(1,steps+1);projections{1}=project(S*Z,find(ismember(active,position_indices)));
directions=[];
for i=-1:1,for j=-1:1,for k=-1:1
 if i~=0 || j~=0 || k~=0,d=[i,j,k];directions(end+1,:)=d/norm(d);end
end,end,end
posrows=find(ismember(active,position_indices));
posmap=zeros(3,n);posmap(:,posrows)=diag([1,-1,-1])*S(posrows,posrows);
pos_support=zeros(size(directions,1),steps+1);
pos_support(:,1)=directions*posmap*center(Z)+sum(abs(directions*posmap*generators(Z)),2);
started=tic;completed_steps=0;failure='';
try
 for k=1:steps
    [R,options]=initReach(sys,{struct('set',Z,'error',lastError)},params,options);
    assert(numel(R.tp)==1,'Unexpected set splitting');
    lastError=R.tp{1}.error;
    Z=reduce(R.tp{1}.set,options.reductionTechnique,options.zonotopeOrder);
    TI=R.ti{1};
    det(clock_index)=det(clock_index)+h;
    II=interval(S*Z);lo(:,k+1)=det;hi(:,k+1)=det;
    lo(active,k+1)=infimum(II);hi(active,k+1)=supremum(II);
    II=interval(S*TI);tube_lo(:,k)=det;tube_hi(:,k)=det;
    tube_lo(active,k)=infimum(II);tube_hi(active,k)=supremum(II);
    projections{k+1}=project(S*Z,find(ismember(active,position_indices)));
    pos_support(:,k+1)=directions*posmap*center(Z)+sum(abs(directions*posmap*generators(Z)),2);
    if mod(k,2)==1
      @REFRESH@
      cc=[det;1];cc(active)=S*center(Z);GG=zeros(fulln+1,size(generators(Z),2));GG(active,:)=S*generators(Z);
      candidates=find(sources==loc);chosen=[];
      for ti=candidates
        H=guards{ti};sup=H*cc+sum(abs(H*GG),2);
        if all(sup<=1e-8),chosen(end+1)=ti;end
      end
      assert(numel(chosen)==1,'Set not contained in exactly one controller location');
      ti=chosen(1);selected((k+1)/2)=ti;
      H=sites{ti};sup=H*cc+sum(abs(H*GG),2);
      checked=checked+numel(sup);max_site=max([max_site;sup]);
      assert(all(sup<=1e-7),'Controller nominal branch condition violated');
      A=reset_maps{ti};cc=A*cc;GG=A*GG;
      mi=motor*cc-sum(abs(motor*GG),2);ma=motor*cc+sum(abs(motor*GG),2);
      off=abs(mi)<1e-9 & abs(ma)<1e-9;
      checked=checked+4;
      assert(all(off | (mi>=motor_lo & ma<=motor_hi)),'Actuator unsaturated-domain condition violated');
      det=cc(1:fulln);Z=zonotope(Si*cc(active),Si*GG(active,:));loc=targets(ti);
    end
    completed_steps=k;max_generators=max(max_generators,size(generators(Z),2));
    if mod(k,100)==0 || k==steps
      fprintf('t=%.4f s; %.2f s elapsed; %d generators; position radius %s\n',k*h,toc(started),size(generators(Z),2),mat2str((hi(position_indices,k+1)-lo(position_indices,k+1))'/2,4));
      save('@OUTPUT@.mat','lo','hi','tube_lo','tube_hi','completed_steps','checked','max_site','max_generators','selected','h','pos_support','directions','-v7');
      save('@OUTPUT@_checkpoint.mat','Z','lastError','det','loc','completed_steps','-v7');
    end
 end
catch ME
 failure=getReport(ME,'extended','hyperlinks','off');fprintf(2,'%s\n',failure);
end
elapsed_seconds=toc(started);
tube_lo(:,completed_steps+1)=lo(:,completed_steps+1);tube_hi(:,completed_steps+1)=hi(:,completed_steps+1);
save('@OUTPUT@.mat','lo','hi','tube_lo','tube_hi','completed_steps','checked','max_site','max_generators','selected','h','elapsed_seconds','failure','pos_support','directions','-v7');
save('@OUTPUT@_sets.mat','projections','-v7');
assert(isempty(failure),'Nonlinear reach did not complete');
fprintf('Completed nonlinear reach: %.3f s horizon in %.3f s.\n',steps*h,elapsed_seconds);
'''


def run(directory,matlab,cora,duration,order,label,refresh=False):
    source=MATLAB.replace('@CORA@',quoted(matlab_path(cora,True))).replace('@DIRECTORY@',quoted(matlab_path(directory,True)))
    source=source.replace('@STEPS@',str(round(duration/.0005))).replace('@ORDER@',str(order)).replace('@OUTPUT@',label)
    source=source.replace('@REFRESH@','Z=cf_refresh_scaled(Z);' if refresh else '% Lifted states evolve continuously.')
    script=directory/f'{label}.m';script.write_text(source)
    (directory/f'{label}_config.json').write_text(json.dumps({
        'duration_s':duration,'time_step_s':.0005,'zonotope_order':order,
        'algorithm':'CORA nonlinearSys/initReach, conservative linearization',
        'tensor_order':2,'taylor_terms':4,'reuse_previous_error_as_fixed_point_guess':True,
        'refresh_exact_lifted_invariants':refresh,
        'initial_set':'full requested 12-state box; no Monte Carlo fitting',
        'position_enclosure':'support function in 26 fixed directions',
        'matlab':matlab,'cora':str(cora),'script':str(script),
    },indent=2))
    command=f"cd({quoted(matlab_path(directory,True))}); run({quoted(script.name)});"
    with (directory/f'{label}.log').open('w') as log:
        process=subprocess.Popen([matlab,'-batch',command],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
        for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
        status=process.wait()
    if status:raise RuntimeError(f'MATLAB exited {status}; inspect {label}.log')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--affine-dir',type=Path,required=True)
    parser.add_argument('--matlab',default='/mnt/c/Program Files/MATLAB/R2025a/bin/matlab.exe')
    parser.add_argument('--cora',type=Path,default=Path('/mnt/c/Users/mhcho/AppData/Local/ha_extract/CORA-v2026.1.0'))
    parser.add_argument('--duration',type=float,default=3)
    parser.add_argument('--order',type=int,default=30)
    parser.add_argument('--label',default='nonlinear')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--refresh',action='store_true',help='re-enclose exact lifted sensor invariants before each call')
    args=parser.parse_args();directory=args.out.resolve()
    if not (directory/'model.pkl').exists():prepare(directory,args.affine_dir.resolve())
    if args.refresh:prepare_refresh(directory)
    if not args.prepare_only:run(directory,args.matlab,args.cora.resolve(),args.duration,args.order,args.label,args.refresh)
