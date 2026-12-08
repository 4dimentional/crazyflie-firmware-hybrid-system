"""Differential tests: original C versus extracted memory-transition semantics."""
import argparse
import ctypes
import json
import math
from pathlib import Path
import random
import time
import hashlib
import importlib.metadata

from build import GENERATED, FIELDS, build_source, run
from llvm_extract import extract_file
from transition import Machine, replay_equations, path_equations_text

class Reference:
    def __init__(self, assembly, model, directory):
        directory=Path(directory)
        # Add observers only. All original LLVM instructions/linkages remain intact.
        observers="\n".join(f'define ptr @ha_observe_{i}() {{ ret ptr @"{n}" }}'
                             for i,n in enumerate(model['globals']))
        observed=directory/'reference.ll'
        observed.write_text(Path(assembly).read_text()+"\n"+observers+"\n")
        library=directory/'reference.so'
        command=['clang','-shared','-fPIC','-O0',observed,'-Wl,-z,defs','-lm','-o',library]
        run(command)
        (directory/'reference_build.json').write_text(json.dumps({
            'command':list(map(str,command)),
            'instrumentation':'Append read-only address accessors; no original instruction is changed',
            'source_ir_sha256':hashlib.sha256(Path(assembly).read_bytes()).hexdigest(),
            'llvmlite_version':importlib.metadata.version('llvmlite'),
        },indent=2)+'\n')
        self.lib=ctypes.CDLL(str(library.resolve()))
        self.lib.ref_buffer.argtypes=[ctypes.c_int];self.lib.ref_buffer.restype=ctypes.c_void_p
        self.lib.ref_size.argtypes=[ctypes.c_int];self.lib.ref_size.restype=ctypes.c_size_t
        self.lib.ref_set.argtypes=[ctypes.c_int,ctypes.c_double]
        self.lib.ref_tick.argtypes=[ctypes.c_uint32]
        self.buffers=[(self.lib.ref_buffer(i),self.lib.ref_size(i)) for i in range(4)]
        self.globals={}
        for i,(name,d) in enumerate(model['globals'].items()):
            f=getattr(self.lib,f'ha_observe_{i}');f.restype=ctypes.c_void_p
            self.globals[name]=(f(),d['size'])
        self.fields={obj+'.'+member:i for i,(obj,member) in enumerate(FIELDS)}

    def snapshot(self):
        return {'global:'+n:ctypes.string_at(a,s) for n,(a,s) in self.globals.items()} | {
            'arg:'+str(i):ctypes.string_at(a,s) for i,(a,s) in enumerate(self.buffers)}

    def restore(self, snapshot):
        for name,(a,s) in self.globals.items(): ctypes.memmove(a,snapshot['global:'+name],s)
        for i,(a,s) in enumerate(self.buffers): ctypes.memmove(a,snapshot['arg:'+str(i)],s)

    def inputs(self, values):
        for name,value in values.items(): self.lib.ref_set(self.fields[name],value)
        return {i:ctypes.string_at(*self.buffers[i]) for i in range(1,4)}

def compare(expected, actual, label):
    if expected.keys()!=actual.keys():raise AssertionError('Different memory roots')
    mismatches=[]
    for name in expected:
        if expected[name]!=actual[name]:
            diffs=[i for i,(a,b) in enumerate(zip(expected[name],actual[name])) if a!=b]
            mismatches.append({'block':name,'offsets':diffs[:12],
                               'expected':expected[name].hex(),'actual':actual[name].hex()})
    if mismatches:raise AssertionError(json.dumps({'case':label,'mismatches':mismatches},indent=2))

def defaults():
    d={obj+'.'+field:0 for obj,field in FIELDS}
    d.update({'setpoint.thrust':36000,'state.position.z':1,'setpoint.position.z':1.1,
              'state.velocity.z':0.2,'setpoint.velocity.z':0.3,
              'setpoint.attitudeQuaternion.w':1,'sensors.acc.z':1,
              'setpoint.mode.roll':1,'setpoint.mode.pitch':1,'setpoint.mode.yaw':2,
              'setpoint.mode.z':1})
    return d

class Suite:
    def __init__(self,directory,defines=None):
        self.directory=Path(directory);self.assembly=build_source(self.directory,defines)
        self.model=extract_file(self.assembly,self.directory/'transition.json')
        self.reference=Reference(self.assembly,self.model,self.directory)
        raw=self.reference.snapshot()
        globals_={n:raw['global:'+n] for n in self.model['globals']}
        buffers=[raw['arg:'+str(i)] for i in range(4)]
        self.machine=Machine(self.model,globals_,buffers)
        self.machine.invoke(self.model['initializer'],[])
        self.reference.lib.ref_init()
        compare(self.reference.snapshot(),self.machine.mem.snapshot(),'independent initialization')
        self.initial=self.reference.snapshot()
        (self.directory/'initial_memory.json').write_text(json.dumps({n:b.hex() for n,b in raw.items()},indent=2)+'\n')
        self.cases=[];self.ticks=0

    def fresh(self):
        self.reference.restore(self.initial)
        for n,b in self.machine.mem.blocks.items():
            if b['persistent']: b['data'][:]=self.initial[n];b['valid'][:]=bytes([1])*len(b['data'])

    def step(self,label,tick,values,record=False):
        inputs=self.reference.inputs(values)
        _,proof,before=self.machine.tick(tick,inputs,record)
        self.reference.lib.ref_tick(tick)
        expected=self.reference.snapshot();actual=self.machine.mem.snapshot()
        compare(expected,actual,label)
        if proof:
            replay=replay_equations(proof,before,[*self.machine.buffer_ptrs,tick],self.model['types'])
            compare(expected,replay,label+' equation replay')
            proof['witness']={'arguments':[*self.machine.buffer_ptrs,tick],
                              'initial_memory':{n:b.hex() for n,b in before.items()}}
            (self.directory/(label+'.equations.json')).write_text(json.dumps(proof,separators=(',',':'))+'\n')
            (self.directory/(label+'.equations.txt')).write_text(path_equations_text(proof))
        self.ticks+=1

    def run_case(self,name,steps,record=False):
        self.fresh();values=defaults()
        start=self.ticks
        for j,(tick,changes) in enumerate(steps):
            values.update(changes)
            self.step(name+f'_{j}',tick,values,record=record and j==len(steps)-1)
        self.cases.append({'name':name,'ticks':self.ticks-start,'result':'bitwise_equal',
                           'equations_replayed':record})
        print(f"  PASS {name} ({self.ticks-start} ticks)",flush=True)

    def run(self,random_ticks=250):
        self.run_case('startup_and_schedule',[(k,{}) for k in range(1,31)],True)
        warm=[(k,{}) for k in range(1,31)]
        self.run_case('abs_to_velocity',warm+[(31,{'setpoint.mode.z':2}),(40,{})],True)
        self.run_case('abs_to_velocity_between_updates',warm+[(31,{'setpoint.mode.z':2})],True)
        self.run_case('velocity_body_only',warm+[(40,{'setpoint.velocity_body':1})],True)
        self.run_case('same_mode_new_reference',warm+[(40,{'setpoint.position.z':1.4})],True)
        self.run_case('yaw_mode_change_resets_other_axes',warm+[(40,{'setpoint.mode.yaw':1})],True)
        self.run_case('zero_thrust_after_calculation',warm+[(40,{'setpoint.mode.z':0,'setpoint.thrust':0})],True)
        self.run_case('repeated_zero_thrust',warm+[(k,{'setpoint.mode.z':0,'setpoint.thrust':0}) for k in range(31,45)],True)
        self.run_case('restart_after_zero',warm+[(40,{'setpoint.mode.z':0,'setpoint.thrust':0}),
                                               (41,{}),(42,{'setpoint.thrust':36000}),(50,{'setpoint.mode.z':1})],True)
        self.run_case('yaw_wrap',[(2,{'setpoint.mode.yaw':1,'setpoint.attitude.yaw':179,'state.attitude.yaw':-179}),
                                  (4,{'setpoint.attitude.yaw':-179,'state.attitude.yaw':179}),
                                  (6,{'setpoint.mode.yaw':2,'setpoint.attitudeRate.yaw':100000})],True)
        self.run_case('quaternion',[(k,{'setpoint.mode.yaw':0,'setpoint.mode.quat':1,
                                       'setpoint.attitudeQuaternion.w':math.cos(.4),
                                       'setpoint.attitudeQuaternion.z':math.sin(.4)}) for k in range(1,15)],True)
        self.run_case('saturation',[(k,{'setpoint.position.z':100,'setpoint.attitude.roll':100,
                                       'sensors.gyro.x':-10000}) for k in range(1,101)],True)
        # All 3^2 ordered z mode transitions; the transition occurs on both update and hold ticks.
        for old in range(3):
            for new in range(3):
                for tick in (31,40):
                    self.run_case(f'z_{old}_to_{new}_tick_{tick}',
                                  [(k,{'setpoint.mode.z':old}) for k in range(1,31)]+
                                  [(tick,{'setpoint.mode.z':new})])
        rng=random.Random(20261204);steps=[]
        for k in range(1,random_ticks+1):
            v={'state.attitude.roll':rng.uniform(-30,30),'state.attitude.pitch':rng.uniform(-30,30),
               'state.attitude.yaw':rng.uniform(-180,180),'state.position.z':rng.uniform(.2,2),
               'state.velocity.z':rng.uniform(-1,1),'setpoint.position.z':rng.uniform(.2,2),
               'setpoint.velocity.z':rng.uniform(-1,1),'setpoint.thrust':rng.choice([0,30000,40000]),
               'setpoint.velocity_body':rng.randrange(2)}
            for axis in ('x','y','z','roll','pitch','yaw'):v['setpoint.mode.'+axis]=rng.randrange(3)
            for axis in ('x','y','z'):v['sensors.gyro.'+axis]=rng.uniform(-300,300)
            for axis in ('x','y'):
                v['state.position.'+axis]=rng.uniform(-2,2)
                v['state.velocity.'+axis]=rng.uniform(-1,1)
                v['setpoint.position.'+axis]=rng.uniform(-2,2)
                v['setpoint.velocity.'+axis]=rng.uniform(-1,1)
            for axis in ('roll','pitch','yaw'):
                v['setpoint.attitude.'+axis]=rng.uniform(-20,20) if axis!='yaw' else rng.uniform(-180,180)
                v['setpoint.attitudeRate.'+axis]=rng.uniform(-100,100)
            v['setpoint.mode.quat']=rng.randrange(2)
            quaternion=[rng.uniform(-1,1) for _ in range(4)]
            norm=math.sqrt(sum(x*x for x in quaternion))
            for axis,x in zip(('x','y','z','w'),quaternion):
                v['setpoint.attitudeQuaternion.'+axis]=x/norm
            steps.append((k,v))
        self.run_case('random_mode_sequences',steps)
        report={'result':'PASS','comparison':'Exact byte comparison after every tick, all extracted globals and all argument buffers',
                'native_initialization_matches':True,'ticks':self.ticks,'memory_roots':len(self.initial),
                'memory_bytes':sum(map(len,self.initial.values())),'functions':len(self.model['functions']),
                'branch_outcomes_visited':len(self.machine.coverage),'cases':self.cases,
                'limits':['Host CF2/PID source slice, not ARM/RTOS/plant equivalence',
                          'Finite differential scenarios, not all-input proof',
                          'Path equations apply only under their exported guards; transition.json contains all extracted branches',
                          'Standard libm operations use host libm in both implementations']}
        (self.directory/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
        return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--random-ticks',type=int,default=250)
    p.add_argument('--output',type=Path,default=GENERATED);args=p.parse_args()
    start=time.monotonic();suite=Suite(args.output);r=suite.run(args.random_ticks)
    print(f"PASS: {r['ticks']} ticks, {len(r['cases'])} scenarios, {r['memory_roots']} memory roots, "
          f"{r['memory_bytes']} bytes/tick; {time.monotonic()-start:.1f}s")

if __name__=='__main__':main()
