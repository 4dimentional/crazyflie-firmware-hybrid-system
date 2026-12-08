"""LLVM instruction semantics -> portable, typed, guarded transition program.

No firmware imports, field names, reset names, mode predicates or rate macros.
Only entry/initialization symbols identify the requested analysis boundary.
Unknown instructions and external functions are rejected during extraction.
"""
import json
import re
from pathlib import Path
import llvmlite.binding as llvm

OPS = set("alloca load store getelementptr call br ret phi select extractvalue insertvalue "
          "fadd fsub fmul fdiv fneg add sub mul udiv sdiv urem srem and or xor shl lshr ashr "
          "icmp fcmp trunc zext sext fptosi fptoui sitofp uitofp fpext fptrunc bitcast".split())
EXTERNALS = {"memcmp", "sinf", "cosf", "tanf", "asinf", "atan2f", "sqrtf",
             "llvm.memcpy.p0.p0.i64", "llvm.memset.p0.i64", "llvm.is.fpclass.f32",
             "llvm.minnum.f32", "llvm.maxnum.f32"}

def parts(s):
    """Split LLVM operands at top-level commas (types/constant GEPs can nest)."""
    depth, start, result = 0, 0, []
    for i, c in enumerate(s):
        if c in "({[<": depth += 1
        elif c in ")}]>": depth -= 1
        elif c == "," and depth == 0:
            result.append(s[start:i].strip()); start = i + 1
    result.append(s[start:].strip())
    return result

def key(t):
    return "%" + t.name if t.is_struct and t.name else str(t)

class Extractor:
    def __init__(self, assembly):
        # LLVM's default shared context can rename struct types across parses.
        self.context = llvm.create_context()
        self.module = llvm.parse_assembly(assembly, context=self.context)
        self.module.verify()
        if not self.module.data_layout.startswith('e'):
            raise ValueError('Only little-endian memory layouts are supported')
        self.layout = llvm.create_target_data(self.module.data_layout)
        self.functions = {f.name: f for f in self.module.functions}
        self.globals = {g.name: g for g in self.module.global_variables}
        self.types, self.type_refs, self.used_globals = {}, {}, set()
        for t in self.module.struct_types: self.type(t)
        for g in self.globals.values(): self.type(g.global_value_type)
        for f in self.functions.values():
            self.type(f.global_value_type.get_function_return())
            for a in f.arguments: self.type(a.type)
            if not f.is_declaration:
                for b in f.blocks:
                    for i in b.instructions:
                        self.type(i.type)
                        for o in i.operands: self.type(o.type)

    def type(self, t):
        k = key(t)
        if k in self.types: return k
        self.type_refs[k] = t
        d = {"name": k}
        self.types[k] = d
        if k in ("void", "label"): d.update(kind=k, size=0)
        elif t.is_struct:
            fields = list(t.elements)
            d.update(kind="struct", size=self.layout.get_abi_size(t),
                     fields=[self.type(x) for x in fields],
                     offsets=[self.layout.get_element_offset(t, i) for i in range(len(fields))])
        elif t.is_array or t.is_vector:
            elem = list(t.elements)[0]
            d.update(kind="array", size=self.layout.get_abi_size(t), count=t.element_count,
                     element=self.type(elem), stride=self.layout.get_abi_size(elem))
        elif t.is_pointer: d.update(kind="ptr", size=self.layout.get_abi_size(t))
        elif re.fullmatch(r"i\d+", k): d.update(kind="int", bits=int(k[1:]), size=self.layout.get_abi_size(t))
        elif k in ("float", "double"): d.update(kind="float", size=self.layout.get_abi_size(t))
        elif t.is_function: d.update(kind="function", size=0)
        else: raise ValueError(f"Unsupported type: {k}")
        return k

    def constant_text(self, text):
        if text.startswith("ptr getelementptr"):
            content = text[text.index("(") + 1:-1]
            ps = parts(content)
            idx = [{"const": int(p.split()[-1]), "type": p.split()[0]} for p in ps[2:]]
            return {"gep": self.constant_text(ps[1]), "steps": self.gep(ps[0], idx), "indices": idx}
        if text.startswith("ptr @"):
            name = text[5:].strip('"')
            self.used_globals.add(name)
            return {"global": name}
        if text == "ptr null": return {"const": 0, "type": "ptr"}
        raise ValueError(f"Unsupported constant expression: {text}")

    def operand(self, o, ids):
        if o in ids: return {"ref": ids[o]}
        kind = o.value_kind.name
        if kind == "global_variable":
            self.used_globals.add(o.name); return {"global": o.name}
        if kind == "function": return {"function": o.name}
        if kind in ("constant_int", "constant_fp"):
            value = o.get_constant_value()
            # JSON-safe, including IEEE infinities/NaN, with exact hex float round trips.
            return {"const": float(value).hex() if kind == "constant_fp" else value,
                    "type": self.type(o.type)}
        if kind in ("constant_expr", "constant_pointer_null"):
            return self.constant_text(str(o))
        if kind == "constant_aggregate_zero": return {"zero": self.type(o.type)}
        raise ValueError(f"Unsupported operand {kind}: {o}")

    def gep(self, source_type, indices):
        current = source_type
        steps = [{"scale": self.types[current]["size"]}]
        for index in indices[1:]:
            d = self.types[current]
            if d["kind"] == "struct":
                n = index["const"]
                steps.append({"offset": d["offsets"][n]})
                current = d["fields"][n]
            elif d["kind"] == "array":
                steps.append({"scale": d["stride"]}); current = d["element"]
            else: raise ValueError(f"Invalid GEP through {current}")
        for step,index in zip(steps,indices):
            if 'type' in index:step['index_type']=index['type']
        return steps

    def function(self, f):
        all_values = [*f.arguments, *f.blocks,
                      *(i for b in f.blocks for i in b.instructions)]
        ids = {v: f"v{n}" for n, v in enumerate(all_values)}
        result = {"args": [{"id": ids[a], "type": self.type(a.type), "label": a.name}
                           for a in f.arguments], "blocks": []}
        for b in f.blocks:
            block = {"id": ids[b], "label": b.name, "instructions": []}
            for i in b.instructions:
                if i.opcode not in OPS: raise ValueError(f"Unsupported instruction in {f.name}: {i}")
                if i.opcode in ('load','store') and re.search(r'\b(volatile|atomic)\b',str(i)):
                    raise ValueError(f'Concurrent/volatile memory is outside the source slice: {i}')
                ops = list(i.operands)
                d = {"id": ids[i], "op": i.opcode, "type": self.type(i.type),
                     "args": [self.operand(o, ids) for o in ops], "llvm": str(i).strip()}
                if i.opcode in ("icmp", "fcmp"):
                    d["predicate"] = re.search(r"\b(?:icmp|fcmp)\s+(\w+)", str(i))[1]
                    d["operand_type"] = self.type(ops[0].type)
                elif i.opcode == "alloca":
                    d["allocated"] = parts(str(i).split("alloca ", 1)[1])[0]
                    if d["allocated"] not in self.types: raise ValueError(d)
                elif i.opcode == "getelementptr":
                    text = str(i).split("getelementptr ", 1)[1].removeprefix("inbounds ")
                    d["steps"] = self.gep(parts(text)[0], d["args"][1:])
                    for step, operand in zip(d['steps'],ops[1:]): step['index_type']=self.type(operand.type)
                elif i.opcode == "store": d["stored_type"] = self.type(ops[0].type)
                elif i.opcode in ("extractvalue", "insertvalue"):
                    skip = 1 if i.opcode == "extractvalue" else 2
                    d["indices"] = [int(p) for p in parts(str(i).split(i.opcode+" ", 1)[1])[skip:]]
                elif i.opcode == "phi": d["predecessors"] = [ids[p] for p in i.incoming_blocks]
                elif i.opcode in ("trunc", "zext", "sext", "fptosi", "fptoui", "sitofp", "uitofp",
                                  "fpext", "fptrunc", "bitcast"):
                    d["from_type"] = self.type(ops[0].type)
                block["instructions"].append(d)
            result["blocks"].append(block)
        return result

    def extract(self, entry, initializer=None):
        todo = [entry] + ([initializer] if initializer else [])
        found, externals = {}, set()
        while todo:
            name = todo.pop()
            if name in found or name in externals: continue
            f = self.functions[name]
            if f.is_declaration:
                if name not in EXTERNALS: raise ValueError(f"Unknown external semantics: {name}")
                externals.add(name); continue
            found[name] = self.function(f)
            for b in found[name]["blocks"]:
                for i in b["instructions"]:
                    if i["op"] == "call":
                        callee = i["args"][-1]
                        if "function" not in callee: raise ValueError("Indirect calls require explicit target analysis")
                        todo.append(callee["function"])
        globals_ = {n: {"type": self.type(self.globals[n].global_value_type),
                        "size": self.layout.get_abi_size(self.globals[n].global_value_type),
                        "declaration": str(self.globals[n])} for n in sorted(self.used_globals)}
        return {"format": "typed-memory-transition-v1", "entry": entry, "initializer": initializer,
                "data_layout": self.module.data_layout, "triple": self.module.triple,
                "types": self.types, "globals": globals_, "functions": found,
                "externals": sorted(externals),
                "semantics": "Each invocation executes guarded SSA assignments and ordered byte-memory stores. "
                             "Branches and loops are retained; no hand-authored mode/reset model."}

def equations_text(model):
    out = ["ONE-TICK TRANSITION PROGRAM", "(M_next, control_next) = entry(M_old, control_old, inputs, tick)",
           "Memory holds every referenced static/global object, including local statics.",
           "At every store: M_new = store(M_previous, address, typed_value).",
           "At every conditional branch: its Boolean SSA value is the guard.",
           "Loops remain guarded recurrences; there is no finite path-enumeration claim.", ""]
    for name, f in model["functions"].items():
        out.append(f"FUNCTION {name}({', '.join(a['id'] + ':' + a['type'] for a in f['args'])})")
        for b in f["blocks"]:
            out.append(f"  BLOCK {b['id']} ({b['label']})")
            for i in b["instructions"]:
                data = {k:v for k,v in i.items() if k not in ('id', 'llvm')}
                out.append(f"    {i['id']} := {json.dumps(data, separators=(',', ':'))}")
        out.append("")
    return "\n".join(out)

def extract_file(source, output, entry="controllerPid", initializer="controllerPidInit"):
    model = Extractor(Path(source).read_text()).extract(entry, initializer)
    Path(output).write_text(json.dumps(model, indent=2) + "\n")
    Path(output).with_suffix(".equations.txt").write_text(equations_text(model) + "\n")
    return model
