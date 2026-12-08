"""Independent byte-memory interpreter and guarded path-equation recorder.

Loads only the serialized transition JSON. It never calls controller firmware,
Clang, the native reference, or a mode/reset detector.
"""
from dataclasses import dataclass
import ctypes
import math
import struct

class Unsupported(RuntimeError):
    pass

@dataclass
class Value:
    n: object
    e: int | None = None

def signed(n, bits):
    n = int(n) & ((1 << bits) - 1)
    return n - (1 << bits) if n >> (bits - 1) else n

def rounded(n, typ):
    if typ == "float":
        try: return struct.unpack("<f", struct.pack("<f", n))[0]
        except OverflowError: return math.copysign(math.inf, n)
    if typ == "double": return float(n)
    if typ.startswith("i"): return int(n) & ((1 << int(typ[1:])) - 1)
    if typ == "ptr": return int(n)
    return n

LIBM = ctypes.CDLL("libm.so.6")
for _name, _arity in [("sinf",1),("cosf",1),("tanf",1),("asinf",1),("atan2f",2),("sqrtf",1),
                       ("fminf",2),("fmaxf",2)]:
    _f = getattr(LIBM, _name)
    _f.argtypes, _f.restype = [ctypes.c_float] * _arity, ctypes.c_float

def pack_scalar(n, typ, types):
    d = types[typ]
    if d["kind"] == "float": return struct.pack("<f" if d["size"] == 4 else "<d", n)
    return int(n).to_bytes(d["size"], "little", signed=False)

def unpack_scalar(data, typ, types):
    d = types[typ]
    if d["kind"] == "float": return struct.unpack("<f" if d["size"] == 4 else "<d", bytes(data))[0]
    return rounded(int.from_bytes(data, "little"), typ)

def scalar(op, a, typ, meta, types):
    """LLVM scalar operations. Values of integer type are stored as bit vectors."""
    if op == "fneg": result = -a[0]
    elif op in ("fadd", "add"): result = a[0] + a[1]
    elif op in ("fsub", "sub"): result = a[0] - a[1]
    elif op in ("fmul", "mul"): result = a[0] * a[1]
    elif op == "fdiv":
        if a[1] == 0:
            result = math.nan if a[0] == 0 or math.isnan(a[0]) else math.copysign(
                math.inf, math.copysign(1, a[0]) * math.copysign(1, a[1]))
        else: result = a[0] / a[1]
    elif op in ("udiv", "urem", "sdiv", "srem"):
        x, y = a
        if op.startswith("s"): x, y = signed(x, int(typ[1:])), signed(y, int(typ[1:]))
        if y == 0: raise Unsupported("Undefined integer division by zero")
        quotient = (abs(x) // abs(y)) * (-1 if (x < 0) != (y < 0) else 1)
        result = quotient if op.endswith("div") else x - quotient * y
    elif op in ("and", "or", "xor"):
        result = {"and": lambda:a[0] & a[1], "or": lambda:a[0] | a[1], "xor": lambda:a[0] ^ a[1]}[op]()
    elif op in ("shl", "lshr", "ashr"):
        bits = int(typ[1:])
        if not 0 <= a[1] < bits: raise Unsupported("Undefined shift amount")
        result = a[0] << a[1] if op == "shl" else (signed(a[0], bits) if op == "ashr" else a[0]) >> a[1]
    elif op == "icmp":
        p, x, y = meta["predicate"], *a
        if p.startswith("s"): x, y = signed(x, int(meta["operand_type"][1:])), signed(y, int(meta["operand_type"][1:]))
        p = p[1:] if p.startswith(("s", "u")) else p
        result = {"eq":lambda:x==y,"ne":lambda:x!=y,"gt":lambda:x>y,"ge":lambda:x>=y,
                  "lt":lambda:x<y,"le":lambda:x<=y}[p]()
    elif op == "fcmp":
        p, x, y = meta["predicate"], *a
        un = math.isnan(x) or math.isnan(y)
        if p == "ord": result = not un
        elif p == "uno": result = un
        elif p == "true": result = True
        elif p == "false": result = False
        else:
            value = {"eq":lambda:x==y,"ne":lambda:x!=y,"gt":lambda:x>y,"ge":lambda:x>=y,
                     "lt":lambda:x<y,"le":lambda:x<=y}[p[1:]]()
            result = (un or value) if p[0] == "u" else (not un and value)
    elif op in ("trunc", "zext"): result = a[0]
    elif op == "sext": result = signed(a[0], int(meta["from_type"][1:]))
    elif op in ("sitofp", "uitofp"):
        result = signed(a[0], int(meta["from_type"][1:])) if op == "sitofp" else a[0]
    elif op in ("fpext", "fptrunc"): result = a[0]
    elif op in ("fptosi", "fptoui"):
        bits = int(typ[1:]); lo = -(1 << (bits-1)) if op == "fptosi" else 0
        hi = (1 << (bits-1)) if op == "fptosi" else (1 << bits)
        if not math.isfinite(a[0]) or not lo <= math.trunc(a[0]) < hi:
            raise Unsupported("Undefined float-to-integer conversion")
        result = math.trunc(a[0])
    elif op == "bitcast": result = unpack_scalar(pack_scalar(a[0], meta["from_type"], types), typ, types)
    elif op == "select": result = a[1] if a[0] else a[2]
    elif op == "memcmp":
        n = len(a) // 2
        result = next((x-y for x,y in zip(a[:n], a[n:]) if x != y), 0)
    elif op == "fpclass":
        x, mask = a
        if math.isnan(x): category = 3
        elif math.isinf(x): category = 4 if x < 0 else 512
        elif x == 0: category = 32 if math.copysign(1,x)<0 else 64
        elif abs(x) < 2**-126: category = 16 if x < 0 else 128
        else: category = 8 if x < 0 else 256
        result = bool(category & mask)
    elif op == "minnum": result = LIBM.fminf(*a)
    elif op == "maxnum": result = LIBM.fmaxf(*a)
    elif op in ("sinf", "cosf", "tanf", "asinf", "atan2f", "sqrtf"): result = getattr(LIBM, op)(*a)
    elif op == "pack8": result = pack_scalar(a[0], meta["packed_type"], types)[meta["index"]]
    elif op == "decode": result = unpack_scalar(bytes(a), typ, types)
    else: raise Unsupported(f"Unknown scalar semantics: {op}")
    return rounded(result, typ)

class DAG:
    def __init__(self): self.nodes, self.guards, self.writes, self._constants = [], [], [], {}

    def node(self, op, typ, args=(), **meta):
        index = len(self.nodes)
        self.nodes.append({"op":op, "type":typ, "args":list(args), **meta})
        return index

    def ref(self, v, typ):
        if v.e is not None: return v.e
        value = v.n.hex() if isinstance(v.n, float) else v.n
        k = (typ, value)
        if k not in self._constants: self._constants[k] = self.node("constant",typ,value=value)
        return self._constants[k]

class Memory:
    def __init__(self, types):
        self.types, self.blocks, self.next_address, self.dag = types, {}, 65536, None
        self.cache, self.shadows, self.site = {}, {}, ""

    def allocate(self, name, size, data=None, persistent=False):
        base = self.next_address
        self.next_address += ((size + 4095)//4096 + 1)*4096
        self.blocks[name] = {"base":base,"data":bytearray(data if data is not None else size),
                             "valid":bytearray([1 if data is not None else 0])*size,
                             "persistent":persistent}
        return base

    def locate(self, address, size=1):
        for name, b in self.blocks.items():
            off = address-b["base"]
            if 0 <= off and off+size <= len(b["data"]): return name,b,off
        raise Unsupported(f"Invalid memory access at {address}, size {size}")

    def start_recording(self):
        self.dag, self.cache, self.shadows = DAG(), {}, {}
        return self.dag

    def invalidate(self, address, size):
        if self.dag:
            self.cache = {k:v for k,v in self.cache.items() if k[0]+k[1]<=address or k[0]>=address+size}

    def read(self, address, typ):
        t = self.types[typ]
        if t["kind"] == "struct":
            return tuple(self.read(address+off, ty) for off,ty in zip(t["offsets"],t["fields"]))
        if t["kind"] == "array":
            return tuple(self.read(address+j*t["stride"],t["element"]) for j in range(t["count"]))
        size = t["size"]; name,b,off = self.locate(address,size)
        if not all(b["valid"][off:off+size]): raise Unsupported(f"Uninitialized load: {name}+{off}:{typ}")
        n = unpack_scalar(b["data"][off:off+size],typ,self.types)
        if not self.dag: return Value(n)
        k = (address,size,typ)
        if k in self.cache: return Value(n,self.cache[k])
        if all(address+j not in self.shadows for j in range(size)):
            if not b["persistent"]: raise Unsupported("Untracked stack read")
            e = self.dag.node("read",typ,block=name,offset=off)
        else:
            vals = [self.read(address+j,"i8") for j in range(size)]
            e = self.dag.node("decode",typ,[self.dag.ref(v,"i8") for v in vals])
        self.cache[k] = e
        return Value(n,e)

    def write(self, address, typ, value):
        t = self.types[typ]
        if t["kind"] == "struct":
            for off,ty,v in zip(t["offsets"],t["fields"],value): self.write(address+off,ty,v)
            return
        if t["kind"] == "array":
            for j,v in enumerate(value): self.write(address+j*t["stride"],t["element"],v)
            return
        size = t["size"]; name,b,off = self.locate(address,size)
        b["data"][off:off+size] = pack_scalar(value.n,typ,self.types)
        b["valid"][off:off+size] = bytes([1])*size
        if self.dag:
            self.invalidate(address,size)
            expr = self.dag.ref(value,typ)
            self.cache[address,size,typ] = expr
            for j in range(size):
                self.shadows[address+j] = self.dag.node("pack8","i8",[expr],packed_type=typ,index=j)
                self.cache[address+j,1,"i8"] = self.shadows[address+j]
            if b["persistent"]:
                self.dag.writes.append({"block":name,"offset":off,"type":typ,"expression":expr,
                                        "site":self.site})

    def copy(self, dst, src, size):
        # Byte-wise snapshot before writing also makes overlap handling explicit.
        vals = [self.read(src+i,"i8") for i in range(size)]
        for i,v in enumerate(vals): self.write(dst+i,"i8",v)

    def snapshot(self):
        return {name:bytes(b["data"]) for name,b in self.blocks.items() if b["persistent"]}

    def discard_stack(self):
        self.blocks = {n:b for n,b in self.blocks.items() if b["persistent"]}
        self.next_address = max((b["base"]+((len(b['data'])+4095)//4096+1)*4096
                                 for b in self.blocks.values()),default=65536)

class Machine:
    def __init__(self, model, initial_globals, buffers=None, instruction_limit=200000):
        self.model, self.mem = model, Memory(model["types"])
        self.global_ptrs = {n:self.mem.allocate("global:"+n,d["size"],initial_globals[n],True)
                            for n,d in model["globals"].items()}
        self.buffer_ptrs = [self.mem.allocate("arg:"+str(i),len(data),data,True)
                           for i,data in enumerate(buffers or [])]
        self.limit, self.executed, self.frames = instruction_limit, 0, 0
        self.coverage, self.context = set(), ""

    def operation(self, op, args, typ, **meta):
        n = scalar(op,[a.n for a in args],typ,meta,self.model["types"])
        e = None
        if self.mem.dag:
            argtypes = meta.pop("argtypes", [typ]*len(args))
            e = self.mem.dag.node(op,typ,[self.mem.dag.ref(v,t) for v,t in zip(args,argtypes)],**meta)
        return Value(n,e)

    def operand(self, x, env):
        if "ref" in x: return env[x["ref"]]
        if "global" in x: return Value(self.global_ptrs[x["global"]])
        if "function" in x: return x["function"]
        if "const" in x:
            n = float.fromhex(x["const"]) if x["type"] in ("float","double") else x["const"]
            return Value(rounded(n,x["type"]))
        if "gep" in x:
            return self.gep(self.operand(x["gep"],env),[self.operand(i,env) for i in x["indices"]],x["steps"])
        if "zero" in x: return self.zero(x["zero"])
        raise Unsupported(x)

    def zero(self, typ):
        t = self.model["types"][typ]
        if t["kind"] == "struct": return tuple(self.zero(k) for k in t["fields"])
        if t["kind"] == "array": return tuple(self.zero(t["element"]) for _ in range(t["count"]))
        return Value(rounded(0,typ))

    def gep(self, base, indices, steps):
        self.shape_guard(base)
        address = base.n
        for index,step in zip(indices,steps):
            if index.e is not None and self.mem.dag:
                self.mem.dag.guards.append({"expression":index.e,"equals":index.n,"address_index":True})
            bits=int(step.get('index_type','i64')[1:])
            address += step["offset"] if "offset" in step else step["scale"]*signed(index.n,bits)
        return Value(address)

    def external(self, name, args, typ):
        if name == "llvm.memcpy.p0.p0.i64":
            for x in args[:3]: self.shape_guard(x)
            self.mem.copy(args[0].n,args[1].n,args[2].n); return None
        if name == "llvm.memset.p0.i64":
            for x in (args[0],args[2]): self.shape_guard(x)
            for i in range(args[2].n): self.mem.write(args[0].n+i,"i8",args[1])
            return None
        if name == "memcmp":
            for x in args: self.shape_guard(x)
            n = args[2].n
            vals = [self.mem.read(args[0].n+i,"i8") for i in range(n)]
            vals += [self.mem.read(args[1].n+i,"i8") for i in range(n)]
            return self.operation("memcmp",vals,typ,argtypes=["i8"]*len(vals))
        op = {"llvm.is.fpclass.f32":"fpclass","llvm.minnum.f32":"minnum",
              "llvm.maxnum.f32":"maxnum"}.get(name,name)
        return self.operation(op,args,typ,argtypes=["float","i32"] if op=="fpclass" else ["float"]*len(args))

    def shape_guard(self,value):
        if self.mem.dag and value.e is not None:
            self.mem.dag.guards.append({"expression":value.e,"equals":value.n,
                                        "address_or_extent":True,"site":self.context})

    def call(self, name, args):
        f = self.model["functions"][name]
        env = dict(zip((a["id"] for a in f["args"]),args,strict=True))
        blocks = {b["id"]:b for b in f["blocks"]}
        current, previous = f["blocks"][0]["id"], None
        self.frames += 1; frame = self.frames
        while True:
            block = blocks[current]
            # Phi assignments read the previous environment simultaneously.
            phis={i['id']:self.operand(i['args'][i['predecessors'].index(previous)],env)
                  for i in block['instructions'] if i['op']=='phi'}
            env.update(phis)
            for i in block["instructions"]:
                self.executed += 1
                if self.executed > self.limit: raise Unsupported("Instruction budget exceeded; no partial result is valid")
                op,typ = i["op"],i["type"]
                self.context = f"{name}:{block['label']}:{i['id']}"
                if op == "br":
                    if len(i["args"])==1: target=i["args"][0]["ref"]
                    else:
                        condition=self.operand(i["args"][0],env)
                        direction=bool(condition.n)
                        target=i["args"][2 if direction else 1]["ref"]
                        self.coverage.add((name,i["id"],direction))
                        if self.mem.dag:
                            self.mem.dag.guards.append({"expression":self.mem.dag.ref(condition,"i1"),
                                                        "equals":int(direction),"site":self.context})
                    previous,current=current,target
                    break
                if op == "phi":
                    continue
                a=[self.operand(x,env) for x in i["args"]]
                if op=="ret": return a[0] if a else None
                if op=="alloca":
                    self.shape_guard(a[0])
                    size=self.model["types"][i["allocated"]]["size"]*a[0].n
                    v=Value(self.mem.allocate(f"stack:{frame}:{i['id']}",size))
                elif op=="load":
                    self.shape_guard(a[0]);v=self.mem.read(a[0].n,typ)
                elif op=="store":
                    self.shape_guard(a[1]);self.mem.site=self.context
                    self.mem.write(a[1].n,i['stored_type'],a[0]);v=None
                elif op=="getelementptr": v=self.gep(a[0],a[1:],i["steps"])
                elif op=="call":
                    callee=a[-1]
                    self.mem.site=self.context
                    v=self.call(callee,a[:-1]) if callee in self.model["functions"] else self.external(callee,a[:-1],typ)
                elif op=="extractvalue":
                    v=a[0]
                    for j in i["indices"]:v=v[j]
                elif op=="insertvalue":
                    def insert(aggregate,indices,value):
                        xs=list(aggregate);j=indices[0]
                        xs[j]=insert(xs[j],indices[1:],value) if len(indices)>1 else value
                        return tuple(xs)
                    v=insert(a[0],i['indices'],a[1])
                else:
                    meta={k:i[k] for k in ("predicate","operand_type","from_type") if k in i}
                    argtypes=[i.get("from_type",i.get("operand_type",typ))]*len(a)
                    if op=="select":argtypes=["i1",typ,typ]
                    v=self.operation(op,a,typ,argtypes=argtypes,**meta)
                env[i["id"]]=v
            else: raise Unsupported(f"Block has no terminator: {name}:{current}")

    def invoke(self, name, args, record=False):
        self.mem.discard_stack();self.executed=0;self.frames=0
        self.mem.dag=None;self.mem.cache={};self.mem.shadows={}
        before=self.mem.snapshot()
        dag=self.mem.start_recording() if record else None
        values=[]
        for i,x in enumerate(args):
            typ=self.model['functions'][name]['args'][i]['type']
            e=dag.node("argument",typ,index=i) if dag and typ!='ptr' else None
            values.append(Value(rounded(x,typ),e))
        try: result=self.call(name,values)
        except Exception as e: raise Unsupported(f"{self.context}: {e}") from e
        proof=None
        if dag:
            proof={"format":"guarded-path-equations-v1","function":name,
                   "nodes":dag.nodes,"guards":dag.guards,"writes":dag.writes,
                   "pointer_arguments":{str(i):x for i,x in enumerate(args)
                                        if self.model['functions'][name]['args'][i]['type']=='ptr'},
                   "semantics":"Under all guards, apply writes in order to the INITIAL byte memory; unwritten bytes hold.",
                   "scope":"This path only; complete branching behavior remains in transition.json."}
        self.mem.dag=None
        return result,proof,before

    def tick(self, tick, inputs=None, record=False):
        if inputs:
            for i,data in inputs.items():
                b=self.mem.blocks['arg:'+str(i)]
                b['data'][:]=data;b['valid'][:]=bytes([1])*len(data)
        return self.invoke(self.model['entry'],[*self.buffer_ptrs,tick],record)

def replay_equations(proof, initial_memory, arguments, types):
    """Evaluate exported equations only, independently of CFG/function execution."""
    for index,address in proof['pointer_arguments'].items():
        if arguments[int(index)] != address:
            raise Unsupported('Path pointer binding does not hold')
    values=[]
    for n in proof['nodes']:
        op,typ=n['op'],n['type']
        if op=='constant':
            v=float.fromhex(n['value']) if typ in ('float','double') else n['value']
        elif op=='argument':v=rounded(arguments[n['index']],typ)
        elif op=='read':
            size=types[typ]['size'];v=unpack_scalar(initial_memory[n['block']][n['offset']:n['offset']+size],typ,types)
        else:v=scalar(op,[values[j] for j in n['args']],typ,
                      {k:v for k,v in n.items() if k not in ('op','type','args')},types)
        values.append(v)
    for guard in proof['guards']:
        if values[guard['expression']] != guard['equals']:raise Unsupported("Path guard does not hold")
    result={n:bytearray(b) for n,b in initial_memory.items()}
    for w in proof['writes']:
        data=pack_scalar(values[w['expression']],w['type'],types)
        result[w['block']][w['offset']:w['offset']+len(data)]=data
    return {n:bytes(b) for n,b in result.items()}

def path_equations_text(proof):
    """A readable equation DAG; sequential store order is part of the semantics."""
    lines=['GUARDED ONE-TICK PATH',
           'All read(block, offset, type) terms refer to the memory BEFORE this tick.',
           'Under every guard below, apply the memory writes in the listed order.',
           'Unwritten bytes retain their old values. Other paths are in transition.json.', '']
    for i,n in enumerate(proof['nodes']):
        if n['op']=='constant':rhs=str(n['value'])
        elif n['op']=='read':rhs=f"read({n['block']}, +{n['offset']}, {n['type']})"
        elif n['op']=='argument':rhs=f"argument[{n['index']}]"
        else:
            attrs={k:v for k,v in n.items() if k not in ('op','type','args')}
            rhs=f"{n['op']}({', '.join('e'+str(x) for x in n['args'])}) {attrs or ''}"
        lines.append(f"e{i}:{n['type']} = {rhs}")
    lines+=['','GUARD = AND of:']
    for index,address in proof['pointer_arguments'].items():
        lines.append(f'  argument[{index}] == {address}  [fixed pointer binding]')
    for g in proof['guards']:lines.append(f"  e{g['expression']} == {g['equals']}  [{g.get('site','address') }]")
    lines+=['','ORDERED MEMORY UPDATES:']
    for w in proof['writes']:
        lines.append(f"  {w['block']}[+{w['offset']}:{w['type']}] := e{w['expression']}  [{w.get('site','')}]")
    return '\n'.join(lines)+'\n'
