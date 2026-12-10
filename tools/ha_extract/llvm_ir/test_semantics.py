"""Tests of semantic extraction, including changes to names and source structure."""
import ctypes
import json
import re
import struct
from pathlib import Path

import pytest

from build import run, build_source
from llvm_extract import Extractor, extract_file
from transition import Machine, Unsupported, replay_equations
from verify import Suite, Reference, compare, defaults

def snippet(tmp_path, source, optimize='-O0'):
    c=tmp_path/'small.c';c.write_text(source)
    ll=tmp_path/'small.ll';so=tmp_path/'small.so'
    run(['clang',optimize,'-ffp-contract=off','-fno-fast-math','-fPIC','-fno-discard-value-names',
         '-S','-emit-llvm',c,'-o',ll])
    # Independent compiler for the small semantic regressions.
    run(['gcc','-O0','-ffp-contract=off','-fno-fast-math','-shared','-fPIC',c,'-o',so])
    model=Extractor(ll.read_text()).extract('tick')
    return model,ctypes.CDLL(str(so))

@pytest.mark.parametrize('body',[
    'static void arbitrary(float *p,float u){p[0]=0;p[1]=u;} '
    'void tick(float *p,float u,int b){if(!b){arbitrary(p,u);return;}p[0]+=u;p[1]=p[0]*2;}',
    'void tick(float *p,float u,int b){if(b){p[0]+=u;p[1]=p[0]*2;}else{p[0]=0;p[1]=u;}}',
])
@pytest.mark.parametrize('optimization',['-O0','-O1'])
def test_names_inline_and_early_return(tmp_path,body,optimization):
    model,lib=snippet(tmp_path,body,optimization)
    values=(ctypes.c_float*2)(3,4)
    machine=Machine(model,{},[bytes(values)])
    lib.tick.argtypes=[ctypes.POINTER(ctypes.c_float),ctypes.c_float,ctypes.c_int]
    for n,(u,b) in enumerate([(1.25,1),(-3.5,0),(2,0),(.75,1)]):
        args=[machine.buffer_ptrs[0],u,b]
        _,proof,before=machine.invoke('tick',args,record=True)
        lib.tick(values,u,b)
        actual=machine.mem.snapshot()
        assert actual['arg:0']==bytes(values)
        assert replay_equations(proof,before,args,model['types'])==actual

def test_pointer_aliasing_and_negative_gep(tmp_path):
    model,lib=snippet(tmp_path,
        'void tick(float *a,float *b,float u){ a[-1]=u; *b+=*a; *a+=*b; }')
    lib.tick.argtypes=[ctypes.POINTER(ctypes.c_float),ctypes.POINTER(ctypes.c_float),ctypes.c_float]
    for alias in (True,False):
        values=(ctypes.c_float*3)(2,3,4)
        machine=Machine(model,{},[bytes(values)])
        a=ctypes.cast(ctypes.byref(values,4),ctypes.POINTER(ctypes.c_float))
        b=ctypes.cast(ctypes.byref(values,4 if alias else 8),ctypes.POINTER(ctypes.c_float))
        base=machine.buffer_ptrs[0];args=[base+4,base+(4 if alias else 8),1.5]
        _,proof,before=machine.invoke('tick',args,record=True);lib.tick(a,b,1.5)
        assert machine.mem.snapshot()['arg:0']==bytes(values)
        assert replay_equations(proof,before,args,model['types'])==machine.mem.snapshot()

def test_phi_loop_and_instruction_limit(tmp_path):
    model,lib=snippet(tmp_path,
        'void tick(float *p,int n){float a=p[0],b=p[1];'
        'for(int j=0;j<n;j++){float c=a;a=b;b=c+b;}p[0]=a;p[1]=b;}', '-O1')
    values=(ctypes.c_float*2)(1,2)
    machine=Machine(model,{},[bytes(values)])
    lib.tick.argtypes=[ctypes.POINTER(ctypes.c_float),ctypes.c_int]
    args=[machine.buffer_ptrs[0],7]
    _,proof,before=machine.invoke('tick',args,True);lib.tick(values,7)
    assert machine.mem.snapshot()['arg:0']==bytes(values)
    assert replay_equations(proof,before,args,model['types'])==machine.mem.snapshot()
    machine.limit=2
    with pytest.raises(Unsupported,match='budget exceeded'):machine.invoke('tick',args)

def test_unknown_external_fails_closed(tmp_path):
    c=tmp_path/'unknown.c';ll=tmp_path/'unknown.ll'
    c.write_text('extern float unknown(float); float tick(float x){return unknown(x);}')
    run(['clang','-S','-emit-llvm','-O0',c,'-o',ll])
    with pytest.raises(ValueError,match='Unknown external'):Extractor(ll.read_text()).extract('tick')

def test_equations_reuse_new_inputs_and_old_memory(tmp_path):
    model,lib=snippet(tmp_path,'void tick(float *p,float u,int b){if(b){p[0]+=u;p[1]=p[0]*2;}else{p[0]=0;p[1]=u;}}')
    machine=Machine(model,{},[struct.pack('<ff',3,4)])
    _,proof,before=machine.invoke('tick',[machine.buffer_ptrs[0],1.25,1],True)
    lib.tick.argtypes=[ctypes.POINTER(ctypes.c_float),ctypes.c_float,ctypes.c_int]
    for initial,u in [(100,3.5),(-5,-10),(.125,.25),(0,1.00000006)]:
        values=(ctypes.c_float*2)(initial,4)
        memory=before|{'arg:0':bytes(values)}
        result=replay_equations(proof,memory,[machine.buffer_ptrs[0],u,1],model['types'])
        lib.tick(values,u,1)
        assert result['arg:0']==bytes(values)
    with pytest.raises(Unsupported,match='guard does not hold'):
        replay_equations(proof,before,[machine.buffer_ptrs[0],1.25,0],model['types'])
    with pytest.raises(Unsupported,match='pointer binding'):
        replay_equations(proof,before,[machine.buffer_ptrs[0]+4,1.25,1],model['types'])

def test_firmware_equations_reuse_nearby_inputs(tmp_path):
    suite=Suite(tmp_path);values=defaults()
    for k in range(1,31):suite.step('warm',k,values)
    inputs=suite.reference.inputs(values)
    _,proof,before=suite.machine.tick(40,inputs,record=True)
    for dz in (.0001,.0002,-.0001):
        suite.reference.restore(before)
        suite.reference.inputs({'state.position.z':1+dz})
        changed=suite.reference.snapshot()
        result=replay_equations(proof,changed,[*suite.machine.buffer_ptrs,40],suite.model['types'])
        suite.reference.lib.ref_tick(40)
        compare(suite.reference.snapshot(),result,'parametric firmware path equations')

def z_integral(machine):
    # Test expectations only: this.pidZ.pid.integ (not used by the extractor).
    types=machine.model['types'];root=types[machine.model['globals']['this']['type']]
    axis=types[root['fields'][5]];pid=types[axis['fields'][0]]
    offset=root['offsets'][5]+axis['offsets'][0]+pid['offsets'][3]
    return struct.unpack_from('<f',machine.mem.snapshot()['global:this'],offset)[0]

def test_nonvacuous_resets_and_body_flag(tmp_path):
    suite=Suite(tmp_path)
    values=defaults()
    for k in range(1,31):suite.step('warm',k,values)
    integral=z_integral(suite.machine)
    assert abs(integral)>1e-5
    # No PID update on tick 31: a coordinate-flag change must preserve memory.
    values['setpoint.velocity_body']=1;suite.step('flag_only',31,values,True)
    assert z_integral(suite.machine)==integral
    # A real mode change on a hold tick must reset immediately.
    values['setpoint.mode.z']=2;suite.step('mode_change',33,values,True)
    assert z_integral(suite.machine)==0
    # Zero thrust is tested after position computation on tick 40, then repeatedly.
    values['setpoint.mode.z']=0;values['setpoint.thrust']=0
    suite.step('zero_after_updates',40,values,True)
    assert z_integral(suite.machine)==0
    suite.step('zero_again',41,values,True)
    assert z_integral(suite.machine)==0

def test_all_firmware_function_and_global_names_can_change(tmp_path):
    assembly=build_source(tmp_path)
    old=extract_file(assembly,tmp_path/'before.json')
    mapping={name:'opaque_'+str(i) for i,name in enumerate([*old['functions'],*old['globals']])}
    source=assembly.read_text()
    # Rename LLVM identifiers (the actual extractor input), never inspect C reset patterns.
    source=re.sub(r'@(?:"([^"]+)"|([\w.$]+))',
                  lambda m:'@'+mapping.get(m[1] or m[2],m[1] or m[2]),source)
    renamed=tmp_path/'renamed.ll';renamed.write_text(source)
    model=extract_file(renamed,tmp_path/'renamed.json',mapping[old['entry']],mapping[old['initializer']])
    reference=Reference(renamed,model,tmp_path)
    initial=reference.snapshot()
    machine=Machine(model,{n:initial['global:'+n] for n in model['globals']},
                    [initial['arg:'+str(i)] for i in range(4)])
    machine.invoke(model['initializer'],[]);reference.lib.ref_init()
    compare(reference.snapshot(),machine.mem.snapshot(),'renamed initialization')
    values=defaults()
    for k in range(1,51):
        if k==31:values['setpoint.velocity_body']=1
        if k==33:values['setpoint.mode.z']=2
        if k==40:values.update({'setpoint.mode.z':0,'setpoint.thrust':0})
        inputs=reference.inputs(values)
        _,proof,before=machine.tick(k,inputs,record=k in (31,33,40))
        reference.lib.ref_tick(k)
        compare(reference.snapshot(),machine.mem.snapshot(),'all identifiers renamed')
        if proof:
            compare(reference.snapshot(),replay_equations(proof,before,[*machine.buffer_ptrs,k],model['types']),
                    'renamed equations')

def test_filter_configuration(tmp_path):
    suite=Suite(tmp_path,{'CONFIG_CONTROLLER_PID_FILTER_ALL':1,
                         'CONFIG_CONTROLLER_PID_IMPROVED_BARO_Z_HOLD':1})
    values=defaults()
    for k in range(1,101):
        values['state.position.z']=1+(k%13)*.001
        if k==51:values['setpoint.mode.z']=2
        suite.step('filter_variant',k,values,record=k in (50,51,100))
