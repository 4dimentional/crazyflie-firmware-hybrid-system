"""Step 4: a hybrid automaton (network of automata) from the pattern instance tree.

One call of the controller function is one discrete step, so the automaton is a
discrete-time hybrid automaton

    H = (Q, X, U, Y, Inv, f, E, Guard, Reset)

built as a *network*: decisions that read disjoint mode fields are independent, so
each group becomes its own small automaton A_i, and H = A_1 ∥ A_2 ∥ ... (synchronous
parallel composition: every step each A_i is in one location). The flat product
(Mellinger 32, PID 128 locations) is kept in the JSON.

Locations of A_i
    One per combination of arms of its decisions:
      - mode-branch chains (PModeBranch), decided by the setpoint mode vector v
        (all |domain| vectors are enumerated, e.g. {Disable,Abs,Velocity}^7 = 2,187);
      - continuous guards (PContGuard) that *split*: by default those whose arms
        contain a reset (--split-guards reset|all|none). Other guards (clamps,
        saturation) and NaN tests stay inside the flow as ite(...).
Inv     the local mode vectors (as an OR of per-field value sets) or the guard arm.
X, U, Y state (persistent memory whose previous value is read and which is written),
        inputs (const pointer / by-value parameters) and outputs (persistent memory
        written). Persistent memory that is only read is a parameter P; memory written
        in a sub-rate block whose old value is only carried over between ticks is a
        held output H (zero-order hold), not state.
f       update equations in SSA form, from flow.py: each location contributes the
        equations of its arms; the rest is the shared flow run in every location.
        Values a location provides to the rest are named path@L<line>φ.
E       mode automata: an edge between every two locations, guard v ∈ Inv(target)
        (the commander changes v). Shared mode-change events compare only their
        watched fields on every call, before the location flow, even if no edge
        is taken. An enabled event resets once per call.
        guard automata: edges with the guard condition; reset calls are already
        executed in the target flow and are not repeated on the edge.

    python -m ha_extract.automaton src/modules/src/controller/controller_mellinger.c -f controllerMellinger
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import signal
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import clang.cindex as ci

from ha_extract.ast_util import MacroIndex, children, member_path, source_text, strip, unary_op
from ha_extract.cdg import F, FunctionGraphs, Node, T, UnsupportedConstruct, function_definitions
from ha_extract.flow import Def, Flow, FlowBuilder
from ha_extract.match import pattern_set
from ha_extract.parse import REPO_ROOT, parse_file
from ha_extract.project import ProjectIndex
from ha_extract.pattern import Instance, match_function

K = ci.CursorKind
RESETS = ("PResetCall", "PReset")
TRANSPARENT = ("PController", "PTiming", "PLoop", "POtherIf", "PNanCheck", "PReset")
SPLIT_POLICIES = ("reset", "all", "none")


# ---------------------------------------------------------------- mode domain
@dataclass
class ModeDomain:
    """The mode vector: enum-typed fields of the struct behind `sp->mode`."""
    member: str                          # 'mode'
    struct: ci.Cursor | None
    fields: list[str]
    values: dict[str, list[str]]         # field -> enum constants in declaration order
    paths: list[tuple] = field(default_factory=list)   # per field: FIELD_DECL USRs (sp->mode.z -> mode, z)
    access: list[str] = field(default_factory=list)    # per field: C access under its input (mode.z)
    inputs: list[str] = field(default_factory=list)    # per field: the input parameter (discovered)
    params: list[int] = field(default_factory=list)    # per field: that parameter's position
    disc: object = field(default=None, compare=False, repr=False)   # discover.Discovery

    def keys(self) -> list[tuple]:
        """Per field: (parameter position, FIELD_DECL path), the key discovery uses."""
        return list(zip(self.params, self.paths))

    def c_paths(self) -> list[str]:
        """C expressions of the fields (harness): from the declarations, or the pattern names."""
        if self.inputs:
            return [f"{n}->{a}" if a else n for n, a in zip(self.inputs, self.access)]
        return [f"setpoint->{self.member}.{f}" if self.values[f][0] != "false" else f"setpoint->{f}"
                for f in self.fields]

    @property
    def size(self) -> int:
        n = 1
        for f in self.fields:
            n *= len(self.values[f])
        return n

    def vectors(self) -> Iterator[tuple]:
        return itertools.product(*(self.values[f] for f in self.fields))

    def short(self, value: str) -> str:
        if value in ("false", "true"):
            return value
        consts = sorted({v for vs in self.values.values() for v in vs} - {"false", "true"})
        prefix = os.path.commonprefix(consts) if len(consts) > 1 else ""
        return value[len(prefix):] or value

    def to_dict(self) -> dict:
        d = {"member": self.member, "fields": self.fields, "values": self.values, "size": self.size}
        if self.inputs:
            d = {"inputs": self.inputs, "access": self.access, **d}
        return d


def find_domain(roots: list[Instance]) -> ModeDomain:
    """Enum fields of the struct behind sp->mode, plus the boolean flags sp->flag that
    mode predicates test (e.g. velocity_body, values false/true). Each field also gets its
    declaration path, taken from the member declarations clang resolved for the matched access."""
    dom, flags = None, {}
    for root in roots:
        for inst in root.walk():
            if inst.pattern != "PModePred":
                continue
            if "flag" in inst.bindings:
                b = inst.bindings["flag"]
                mp = member_path(b.cursor) if b.cursor is not None else None
                if b.text not in flags and mp is not None:
                    flags[b.text] = mp[1]
            fld = inst.bindings.get("field")
            if dom is not None or fld is None or fld.cursor is None or fld.cursor.referenced is None:
                continue
            struct = fld.cursor.referenced.semantic_parent
            base = strip(children(fld.cursor)[0])
            prefix = member_path(fld.cursor)[1][:-1]          # the path to the mode struct
            fields, values, paths = [], {}, []
            for f in struct.get_children():
                if f.kind != K.FIELD_DECL:
                    continue
                decl = f.type.get_canonical().get_declaration()
                if decl.kind == K.ENUM_DECL:
                    fields.append(f.spelling)
                    values[f.spelling] = [c.spelling for c in decl.get_children()
                                          if c.kind == K.ENUM_CONSTANT_DECL]
                    paths.append(prefix + (f.get_usr(),))
            dom = ModeDomain(base.spelling, struct, fields, values, paths)
    dom = dom or ModeDomain("", None, [], {})
    for f, path in flags.items():
        dom.fields.append(f)
        dom.values[f] = ["false", "true"]
        dom.paths.append(path)
    return dom


def domain_from_discovery(disc) -> ModeDomain:
    """The mode vector found by discover.Discovery: candidates in their derived order."""
    from ha_extract.discover import labels_for
    cands = disc.candidates()
    labels = labels_for(cands)
    return ModeDomain("", None, labels, {l: c.values for l, c in zip(labels, cands)},
                      [c.leaf.path for c in cands], [c.leaf.access for c in cands],
                      [c.name for c in cands], [c.param for c in cands], disc)


# ---------------------------------------------------------------- mode predicates
# ("==", field, const) | ("!=", field, const) | ("&&", a, b) | ("||", a, b) | ("!", a)
def mode_pred(inst: Instance, dom: ModeDomain) -> tuple:
    b = inst.bindings
    if dom.disc is not None and "cond" in b:              # the condition as discovery resolved it
        from ha_extract.discover import to_pred
        t = dom.disc.mode_tree(b["cond"].cursor, {k: i for i, k in enumerate(dom.keys())})
        return to_pred(t, dict(zip(dom.keys(), dom.fields)), dom.values)
    if "flag" in b:
        return ("flag", b["flag"].text)
    if "field" in b:
        f, const = b["field"].text, b["modeConst"].text
        if const.lstrip("-").isdigit():                      # `mode.x == 0` -> enum constant
            const = dom.values[f][int(const)]
        return (b["op"].text, f, const)
    kids = list(inst.children)
    if "op" not in b:
        return ("!", mode_pred(kids[0], dom))
    return (b["op"].text, mode_pred(kids[0], dom), mode_pred(kids[1], dom))


def eval_pred(p: tuple, v: dict) -> bool:
    op = p[0]
    if op == "==":
        return v[p[1]] == p[2]
    if op == "!=":
        return v[p[1]] != p[2]
    if op == "flag":
        return v[p[1]] == "true"
    if op == "&&":
        return eval_pred(p[1], v) and eval_pred(p[2], v)
    if op == "||":
        return eval_pred(p[1], v) or eval_pred(p[2], v)
    return not eval_pred(p[1], v)


def pred_fields(p: tuple) -> set[str]:
    if p[0] in ("==", "!=", "flag"):
        return {p[1]}
    return set().union(*(pred_fields(x) for x in p[1:]))


def pred_text(p: tuple, dom: ModeDomain, top: bool = True) -> str:
    op = p[0]
    if op in ("==", "!="):
        return f"{p[1]}{op}{dom.short(p[2])}"
    if op == "flag":
        return p[1]
    if op == "!":
        inner = pred_text(p[1], dom)
        return f"!{inner}" if p[1][0] == "flag" else f"!({inner})"
    s = f" {op} ".join(pred_text(x, dom, False) for x in p[1:])
    return s if top else f"({s})"


# ---------------------------------------------------------------- decisions
@dataclass
class Arm:
    cond: object                         # mode pred tuple, guard text, or None for else
    decisions: list["Decision"]
    resets: bool = False                 # the arm contains a reset call


@dataclass
class Decision:
    """An if / else-if chain that selects a location: one arm is taken per step."""
    kind: str                            # 'mode' | 'guard'
    nodes: list[Node]                    # the chain's if-nodes, in order
    arms: list[Arm]                      # len(nodes) condition arms + a final else arm
    prefix: str = ""                     # '<file>:' for decisions in a called function's file

    @property
    def id(self) -> str:
        return f"{self.prefix}L{self.nodes[0].line}"

    @property
    def fields(self) -> set[str]:
        out = set()
        for a in self.arms:
            if self.kind == "mode" and a.cond is not None:
                out |= pred_fields(a.cond)
            for d in a.decisions:
                out |= d.fields
        return out

    def walk(self) -> Iterator["Decision"]:
        yield self
        for a in self.arms:
            for d in a.decisions:
                yield from d.walk()

    def arm_text(self, i: int, dom: ModeDomain) -> str:
        a = self.arms[i]
        if a.cond is None:
            return "else"
        return pred_text(a.cond, dom) if self.kind == "mode" else a.cond

    def to_dict(self, dom: ModeDomain) -> dict:
        return {"id": self.id, "kind": self.kind, "lines": [n.line for n in self.nodes],
                "arms": [{"index": i, "text": self.arm_text(i, dom),
                          "nested": [d.id for d in a.decisions]} for i, a in enumerate(self.arms)]}


def _has_reset(insts) -> bool:
    return any(i.pattern in RESETS for x in insts for i in x.walk())


def _if_node(inst: Instance) -> Node:
    return next(n for t, n in inst.nodes if t == "if")


def _slot(inst: Instance, slot: str) -> list[Instance]:
    return [c for c in inst.children if c.slot == slot]


class _Builder:
    def __init__(self, dom: ModeDomain, macros: MacroIndex, split: str, main: str | None = None):
        assert split in SPLIT_POLICIES
        self.dom, self.macros, self.split, self.main = dom, macros, split, main

    def collect(self, insts) -> list[Decision]:
        out = []
        for inst in insts:
            if inst.pattern == "PModeBranch":
                out.append(self.chain(inst, "mode"))
            elif inst.pattern == "PContGuard" and self.splits(inst):
                out.append(self.chain(inst, "guard"))
            elif inst.pattern in TRANSPARENT or inst.pattern == "PContGuard":
                out += self.collect(c for c in inst.children if c.slot != "cond")
        return out

    def splits(self, inst: Instance) -> bool:
        if self.split == "all":
            return True
        if self.split == "none":
            return False
        return any(i.pattern in RESETS for i in inst.walk())

    def chain(self, inst: Instance, kind: str) -> Decision:
        nodes, arms, cur = [], [], inst
        while True:
            node = _if_node(cur)
            nodes.append(node)
            if kind == "mode":
                cond = mode_pred(_slot(cur, "cond")[0], self.dom)
            else:
                cond = source_text(node.cond, self.macros, max_len=80)
            arms.append(Arm(cond, self.collect(_slot(cur, "then")), _has_reset(_slot(cur, "then"))))
            elif_ = _slot(cur, "elif")
            if elif_:
                cur = elif_[0]
                continue
            arms.append(Arm(None, self.collect(_slot(cur, "else")), _has_reset(_slot(cur, "else"))))
            f = nodes[0].cursor.location.file.name
            prefix = "" if self.main is None or f == self.main else f"{Path(f).stem}:"
            return Decision(kind, nodes, arms, prefix)


def choices(decisions: list[Decision], v: dict) -> Iterator[tuple]:
    """Every consistent arm selection: (decision id, arm index) for each reached decision."""
    if not decisions:
        yield ()
        return
    d, rest = decisions[0], decisions[1:]
    if d.kind == "mode":
        picks = [next(i for i, a in enumerate(d.arms) if a.cond is None or eval_pred(a.cond, v))]
    else:
        picks = range(len(d.arms))
    for i in picks:
        for sub in choices(d.arms[i].decisions, v):
            for tail in choices(rest, v):
                yield ((d.id, i),) + sub + tail


# ---------------------------------------------------------------- invariants as DNF
def cube_cover(vset: set[tuple], dom: ModeDomain) -> list[list[frozenset]]:
    """Greedy cover of a set of mode vectors by product sets ("cubes")."""
    remaining, cubes = set(vset), []
    while remaining:
        cube = [frozenset([x]) for x in min(remaining)]
        for i, f in enumerate(dom.fields):
            for val in dom.values[f]:
                if val in cube[i]:
                    continue
                trial = cube[:i] + [cube[i] | {val}] + cube[i + 1:]
                if all(t in vset for t in itertools.product(*trial)):
                    cube = trial
        cubes.append(cube)
        remaining -= set(itertools.product(*cube))
    return cubes


def cube_text(cube: list[frozenset], dom: ModeDomain) -> str:
    parts = []
    for f, vals in zip(dom.fields, cube):
        if len(vals) == len(dom.values[f]):
            continue
        order = [dom.short(x) for x in dom.values[f] if x in vals]
        parts.append(f"{f}={order[0]}" if len(order) == 1 else f"{f}∈{{{','.join(order)}}}")
    return " && ".join(parts) or "true"


def dnf_text(cubes, dom: ModeDomain) -> str:
    if not dom.fields:
        return "true"
    texts = [cube_text(c, dom) for c in cubes]
    return texts[0] if len(texts) == 1 else "(" + " || ".join(f"({t})" for t in texts) + ")"


# ---------------------------------------------------------------- flat product locations
@dataclass
class Location:
    """A location of the flat product automaton (one arm per decision)."""
    id: str
    signature: tuple                     # ((decision id, arm index), ...)
    vectors: set
    mode_inv: str
    guard_inv: list[str]
    flow: Flow | None = None             # computed only for the locations that represent a component
    origins: list | None = None          # commander paths that produce its mode vectors

    def to_dict(self) -> dict:
        return {"id": self.id, "signature": [{"decision": d, "arm": i} for d, i in self.signature],
                "invariant": {"mode": self.mode_inv, "mode_vectors": len(self.vectors),
                              "guard": self.guard_inv},
                **({"vectors": [list(v) for v in sorted(self.vectors)], "origins": self.origins}
                   if self.origins is not None else {})}


# ---------------------------------------------------------------- network of automata
@dataclass
class LocalLocation:
    id: str                              # 'A2.1'
    name: str
    part: tuple                          # signature restricted to the component's decisions
    inv: str
    vectors: int                         # local mode vectors (0 for a pure guard automaton)
    defs: list[Def]                      # equations contributed by this location's arms
    updates: dict[str, str]              # x' / y equations that depend on this location
    resets: list[str]
    overrides: set = field(default_factory=set)   # updates this location imposes on every other automaton
    dynamics: dict | None = None          # linear model of this location (set by lti.attach)

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "invariant": self.inv, "mode_vectors": self.vectors,
                "arms": [{"decision": d, "arm": i} for d, i in self.part],
                "equations": [d.to_dict() for d in self.defs], "updates": self.updates,
                "overrides": sorted(self.overrides), "resets": self.resets,
                **({"reset_execution": "in_location_flow"} if self.resets else {}),
                **({"dynamics": self.dynamics} if self.dynamics else {})}


@dataclass
class Component:
    id: str                              # 'A1'
    decisions: list[str]                 # top-level decision ids
    ids: set[str]                        # all decision ids, nested ones included
    kind: str                            # 'mode' | 'guard' | 'mixed'
    fields: list[str]
    locations: list[LocalLocation] = field(default_factory=list)
    edges: list[dict] = field(default_factory=list)

    @property
    def title(self) -> str:
        what = f"mode fields {', '.join(self.fields)}" if self.fields else "continuous guard"
        return f"{self.id}: {what}  (decisions {', '.join(self.decisions)})"

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "decisions": self.decisions, "fields": self.fields,
                "locations": [q.to_dict() for q in self.locations], "edges": self.edges}


@dataclass
class Automaton:
    function: str
    domain: ModeDomain
    split: str
    decisions: list[Decision]
    components: list[Component]
    state: list[str]                     # X
    params: list[str]                    # P
    inputs: list[str]                    # U
    outputs: list[str]                   # Y
    shared_defs: list[Def]
    shared_updates: dict[str, str]
    product: list[Location]
    event_resets: list[dict]
    timing: list[dict]
    notes: list[str]
    held: list[str] = field(default_factory=list)   # H: outputs held between rate ticks (not read back)
    callee_files: list[str] = field(default_factory=list)   # files of the inlined functions
    reachable: bool = False               # domain restricted to commander-reachable vectors
    saturations: list = field(default_factory=list)          # saturation automata (set by lti.attach)
    base: str = ""                        # flat location the components' flows are computed around
    continuous: dict | None = None        # sampled-data dynamics (set by lti.attach)
    event_flows: dict = field(default_factory=dict, repr=False)   # event_resets index -> Flow of its body

    @property
    def locations(self) -> list[Location]:
        return self.product

    def reset_events_dict(self) -> list[dict]:
        """Export the same reset scope and body that the CORA builder consumes."""
        events = []
        for index, event in enumerate(self.event_resets):
            exported = dict(event)
            flow = self.event_flows.get(index)
            if flow is not None:
                exported["effect"] = {
                    "equations": [definition.to_dict() for definition in flow.defs],
                    "updates": dict(flow.updates),
                }
            events.append(exported)
        return events

    def to_dict(self) -> dict:
        return {
            "reset_semantics_version": 2,
            "function": self.function,
            "form": "network of automata, synchronous parallel composition",
            "domain": self.domain.to_dict(),
            "policy": {"unit": "independent components", "domain": "all", "split_guards": self.split},
            "variables": {"X": self.state, "H": self.held, "P": self.params, "U": self.inputs,
                          "Y": self.outputs},
            "timing": self.timing,
            "event_resets": self.reset_events_dict(),
            "execution": {
                "shared_events": "Evaluate mode_change events before the location flow on every call, including unchanged locations.",
                "location_flow": "Execute the selected full product-location equations for the current rate phase.",
                "edges": "reset contains additional edge operations; effects_in_destination_flow are already in the equations.",
            },
            "components": [c.to_dict() for c in self.components],
            "shared_flow": {"equations": [d.to_dict() for d in self.shared_defs],
                            "updates": self.shared_updates},
            "decisions": [d.to_dict(self.domain) for top in self.decisions for d in top.walk()],
            **({"continuous": self.continuous} if self.continuous else {}),
            **({"saturation_automata": self.saturations} if self.saturations else {}),
            "reachable_modes_only": self.reachable,
            "product": [q.to_dict() for q in self.product],
            "notes": self.notes,
        }


def _is_mode_change_event(g: ci.Cursor | None, dom: ModeDomain) -> bool:
    """`if (f(sp))` where f compares sp->mode with a static copy of the previous mode."""
    if dom.disc is not None:
        return g is not None and dom.disc.mode_change(g, {k: i for i, k in enumerate(dom.keys())}) is None
    if g is None or dom.struct is None:
        return False
    g = strip(g)
    if g.kind != K.CALL_EXPR or g.referenced is None:
        return False
    body = g.referenced.get_definition()
    if body is None:
        return False
    reads_mode = has_static = False
    for c in body.walk_preorder():
        if c.kind == K.MEMBER_REF_EXPR and c.spelling == dom.member:
            reads_mode = True
        if c.kind == K.VAR_DECL and c.storage_class == ci.StorageClass.STATIC:
            has_static = True
    return reads_mode and has_static


def guard_arm_text(d: Decision, i: int) -> str:
    """Condition under which guard chain `d` takes arm i."""
    parts = [f"!({d.arms[j].cond})" for j in range(i)]
    if d.arms[i].cond is not None:
        parts.append(d.arms[i].cond)
    return " && ".join(parts)


def _sub_domain(dom: ModeDomain, fields: list[str]) -> ModeDomain:
    idx = [dom.fields.index(f) for f in fields]
    return ModeDomain(dom.member, dom.struct, fields, {f: dom.values[f] for f in fields},
                      [dom.paths[i] for i in idx], [dom.access[i] for i in idx] if dom.access else [],
                      [dom.inputs[i] for i in idx] if dom.inputs else [],
                      [dom.params[i] for i in idx] if dom.params else [], dom.disc)


def _callee_roots(fn: ci.Cursor, index, skip: set[str], sp_type: str | None,
                  patterns=None) -> list[tuple]:
    """Functions with effects reachable from `fn` (any file), matched with the controller
    patterns. Returns (definition, graphs, macros, roots) for each; roots whose `sp` is not a
    setpoint pointer of the entry function's type are dropped."""
    from ha_extract.patterns_controller import CONTROLLER_PATTERNS
    patterns = patterns or CONTROLLER_PATTERNS
    out, seen, todo = [], {fn.get_usr()}, [fn]
    while todo:
        f = todo.pop(0)
        for k in f.walk_preorder():
            if k.kind != K.CALL_EXPR or k.spelling in skip:
                continue
            d = index.definition(k)
            if d is None or d.get_usr() in seen or not index.effectful(d):
                continue
            seen.add(d.get_usr())
            todo.append(d)
            try:
                gc = FunctionGraphs(d)
            except UnsupportedConstruct:
                continue
            mc = index.macros(d.translation_unit)
            roots = []
            for r in match_function(gc, mc, patterns):
                sp = (r.globals or {}).get("sp")
                if sp is not None and sp.cursor is not None and sp.cursor.referenced is not None:
                    t = sp.cursor.referenced.type.get_canonical().spelling
                    if sp_type is not None and t != sp_type:
                        continue
                roots.append(r)
            out.append((d, gc, mc, roots))
    return out


def _sp_type(roots: list[Instance]) -> str | None:
    for r in roots:
        sp = (r.globals or {}).get("sp")
        if sp is not None and sp.cursor is not None and sp.cursor.referenced is not None:
            return sp.cursor.referenced.type.get_canonical().spelling
    return None


def build_automaton(g: FunctionGraphs, roots: list[Instance], macros: MacroIndex,
                    split: str = "reset", index=None, modes: dict | None = None,
                    disc=None, patterns=None) -> Automaton:
    """modes: mode vector -> origins (commander.commander_modes); only these vectors are
    considered and every resulting flat location gets its own flow."""
    notes: list[str] = []
    main = g.fn.location.file.name
    if index is None and Path(main).resolve().is_relative_to(REPO_ROOT / "src"):
        index = ProjectIndex(g.fn.translation_unit)

    # event resets of the entry function: `if (setpointModeChanged(sp)) reset()`
    event_fns = {inst.bindings["g"].cursor.spelling for r in roots for inst in r.walk()
                 if inst.pattern == "PReset" and inst.bindings["g"].cursor is not None
                 and strip(inst.bindings["g"].cursor).kind == K.CALL_EXPR}

    # called functions (other files included) and their pattern instances
    callees = _callee_roots(g.fn, index, event_fns, _sp_type(roots), patterns) if index is not None else []
    graphs = [g] + [gc for _, gc, _, _ in callees]
    all_roots = roots + [r for _, _, _, rs in callees for r in rs]

    dom = domain_from_discovery(disc) if disc is not None else find_domain(all_roots)
    decisions = _Builder(dom, macros, split, main).collect(roots)
    for _, _, mc, rs in callees:
        decisions += _Builder(dom, mc, split, main).collect(rs)
    all_decisions = [d for top in decisions for d in top.walk()]
    by_id = {d.id: d for d in all_decisions}

    # timing blocks, reset calls, event resets
    timing, timing_info, reset_fns, event_resets, hidden = {}, [], set(), [], set()
    event_nodes: list = []
    event_discovery = disc
    for root in all_roots:
        for inst in root.walk():
            if inst.pattern == "PTiming":
                node = _if_node(inst)
                neg = unary_op(strip(node.cond)) == "!"
                rate = inst.bindings["rate"].text
                timing[node] = (F if neg else T, rate)
                timing_info.append({"line": node.line, "rate": rate,
                                    "form": "early return" if neg else "block"})
            elif inst.pattern == "PResetCall":
                reset_fns.add(inst.bindings["fn"].text)
            elif inst.pattern == "PReset":
                gb, node = inst.bindings["g"], _if_node(inst)
                calls = [c.bindings["fn"].text for c in inst.find("PResetCall")]
                ev = "mode_change" if _is_mode_change_event(gb.cursor, dom) else "other"
                event_resets.append({"line": node.line, "event": ev, "guard": gb.text, "calls": calls})
                if ev == "mode_change":
                    hidden.add(node)
                    # Also recover the real comparison scope with --fields pattern.
                    # The component's fields may include flags outside the compared struct.
                    if event_discovery is None:
                        from ha_extract.discover import Discovery
                        event_discovery = Discovery(g.fn)
                    event_domain = domain_from_discovery(event_discovery)
                    slots = {key: i for i, key in enumerate(event_domain.keys())}
                    keys = event_discovery.mode_change_fields(gb.cursor, slots)
                    if not keys:
                        raise ValueError(f"L{node.line}: cannot recover the mode-change comparison fields")
                    by_key = dict(zip(event_domain.keys(), event_domain.c_paths()))
                    fields = [by_key[key] for key in keys]
                    previous = []
                    for path in fields:
                        # Match the previous-mode registers initialized by cora.network().
                        previous.append({"input": path, "state": f"prev[{path}]", "initial": 0.0})
                    event_resets[-1].update({
                        "id": f"event_{len(event_resets) - 1}",
                        "fields": fields,
                        "condition": "any_compared_field_changed",
                        "phase": "before_location_flow",
                        "frequency": "once_per_call",
                        "previous": previous,
                        "snapshot_update": "every_call_after_comparison_before_reset",
                    })
                    event_nodes.append((len(event_resets) - 1, node))
                else:
                    notes.append(f"L{node.line}: reset on event `{gb.text}` is kept in the flow "
                                 "(event not recognised)")

    # flat product: one location per consistent arm selection
    vectors = list(dom.vectors()) if dom.fields else [()]
    if modes is not None:
        vectors = [v for v in vectors if v in modes]
        if not vectors:
            raise ValueError("no reachable mode vector matches the controller's mode fields")
    groups: dict[tuple, set] = {}
    for vec in vectors:
        v = dict(zip(dom.fields, vec))
        for sig in choices(decisions, v):
            groups.setdefault(sig, set()).add(vec)
    product = []
    for k, (sig, vset) in enumerate(sorted(groups.items(), key=lambda kv: kv[0])):
        guard_inv = [guard_arm_text(by_id[d], i) for d, i in sig if by_id[d].kind == "guard"]
        product.append(Location(f"q{k}", sig, vset, dnf_text(cube_cover(vset, dom), dom), guard_inv))

    # components: top-level decisions that share no mode field
    groups_c: list[list[Decision]] = []
    for d in decisions:
        f = d.fields
        merged = [c for c in groups_c if f and f & set().union(*(x.fields for x in c))]
        for c in merged:
            groups_c.remove(c)
        groups_c.append([x for c in merged for x in c] + [d])
    order = {d.id: i for i, d in enumerate(decisions)}
    groups_c.sort(key=lambda c: min(order[x.id] for x in c))
    components = []
    for k, tops in enumerate(groups_c):
        ids = {x.id for top in tops for x in top.walk()}
        kinds = {by_id[i].kind for i in ids}
        fields = [f for f in dom.fields if any(f in by_id[i].fields for i in ids)]
        components.append(Component(f"A{k + 1}", [t.id for t in tops], ids,
                                    kinds.pop() if len(kinds) == 1 else "mixed", fields))

    # symbolic flow: one run per local location of each component, the others at a base location
    if_nodes = {(n.cursor.location.file.name, n.cursor.extent.start.offset): n
                for gr in graphs for n in gr.cfg.nodes if n.kind == "if"}
    chains = {n: (d.id, j, len(d.nodes), d.kind) for d in all_decisions for j, n in enumerate(d.nodes)}
    fb = FlowBuilder(g.fn, if_nodes, chains, timing, hidden, reset_fns, index)
    event_flows = {}
    for k, node in event_nodes:                           # what a mode-change reset does
        then = children(node.cursor)[1]
        event_flows[k] = fb.run({}, [then])

    def run(q: Location) -> Flow:
        if q.flow is None:
            outcome = {}
            for did, i in q.signature:
                for j, node in enumerate(by_id[did].nodes):
                    if j <= i:
                        outcome[node] = T if j == i else F
            q.flow = fb.run(outcome)
        return q.flow

    def part(q: Location, ids: set, inside: bool) -> tuple:
        return tuple(x for x in q.signature if (x[0] in ids) == inside)

    def calm(q: Location) -> bool:                       # no guard on its reset arm
        return all(not by_id[d].arms[i].resets for d, i in q.signature if by_id[d].kind == "guard")

    base = next((q for q in product if calm(q)), product[0])
    run(base)
    reps: dict[str, dict[tuple, Location]] = {}
    for comp in components:
        other = part(base, comp.ids, False)
        reps[comp.id] = {}
        for q in product:
            p_in = part(q, comp.ids, True)
            if p_in in reps[comp.id]:
                continue
            if part(q, comp.ids, False) == other:
                reps[comp.id][p_in] = q
        for q in product:                                 # parts not combinable with the base
            p_in = part(q, comp.ids, True)
            if p_in not in reps[comp.id]:
                reps[comp.id][p_in] = q
                notes.append(f"{comp.id}: location {p_in} only occurs together with particular "
                             "locations of the other automata (coupled through the commander)")
        for q in reps[comp.id].values():
            run(q)
    if modes is not None:                                 # few combinations: every flat location
        for q in product:
            run(q)
    flows = [q.flow for q in product if q.flow is not None]

    # variables
    read_prev = set().union(*(fl.state for fl in flows))
    written = set().union(*(fl.outputs for fl in flows))
    X = sorted(read_prev & written)
    P = sorted(read_prev - written)
    H = sorted(set().union(*(fl.held for fl in flows)) - set(X))
    U = sorted(set().union(*(fl.inputs for fl in flows)))
    Y = sorted(written)
    for fl in flows:
        for n in fl.notes:
            if n not in notes:
                notes.append(n)

    # local locations of each component
    for comp in components:
        sub = _sub_domain(dom, comp.fields)
        idx = [dom.fields.index(f) for f in comp.fields]
        members: dict[tuple, list[Location]] = {}
        for q in product:
            members.setdefault(part(q, comp.ids, True), []).append(q)
        for j, (p_in, rq) in enumerate(reps[comp.id].items()):
            local_vecs = {tuple(vec[i] for i in idx) for q in members[p_in] for vec in q.vectors}
            inv = []
            if comp.fields:
                inv.append(dnf_text(cube_cover(local_vecs, sub), sub))
            inv += [guard_arm_text(by_id[d], i) for d, i in p_in if by_id[d].kind == "guard"]
            name = " ▸ ".join(guard_arm_text(by_id[d], i) if by_id[d].kind == "guard"
                              else by_id[d].arm_text(i, dom) for d, i in p_in) or "(single location)"
            defs = [d for d in rq.flow.defs if d.owner and d.owner[0] in comp.ids]
            comp.locations.append(LocalLocation(
                f"{comp.id}.{j}", name, p_in, " && ".join(inv) or "true",
                len(local_vecs) if comp.fields else 0, defs, {},
                [d.expr for d in defs if d.kind in ("reset", "inline-reset")]))

    # updates: shared, determined by one automaton, or overridden by a location of another
    prod_by = {tuple(part(q, c.ids, True) for c in components): q for q in product}
    base_parts = {c.id: part(base, c.ids, True) for c in components}

    def value_at(p: str, assign: dict) -> str | None:
        key = tuple(assign.get(c.id, base_parts[c.id]) for c in components)
        q = prod_by.get(key)
        return run(q).value(p) if q is not None else None

    shared_updates: dict[str, str] = {}
    for p in sorted(set(X) | set(Y)):
        b0 = base.flow.value(p)
        varying = [c for c in components
                   if any(reps[c.id][loc.part].flow.value(p) != b0 for loc in c.locations)]
        if not varying:
            if b0 != p:
                shared_updates[p] = b0
        elif len(varying) == 1:
            for loc in varying[0].locations:
                loc.updates[p] = reps[varying[0].id][loc.part].flow.value(p)
        elif len(varying) == 2 and _split_override(p, varying, value_at):
            pass
        else:
            shared_updates[p] = f"depends on {', '.join(c.id for c in varying)}"
            notes.append(f"update of {p} depends on more than one automaton "
                         f"({', '.join(c.id for c in varying)})")

    # shared equations (code outside every decision arm)
    shared: dict[str, Def] = {}
    for fl in [base.flow] + flows:
        for d in fl.defs:
            if d.owner is None:
                old = shared.setdefault(d.name, d)
                if old.expr != d.expr and f"shared equation {d.name} differs between locations" not in notes:
                    notes.append(f"shared equation {d.name} differs between locations")
    shared_defs = list(shared.values())                  # execution order

    # edges
    mode_resets = [c for e in event_resets if e["event"] == "mode_change" for c in e["calls"]]
    for comp in components:
        for a in comp.locations:
            for b in comp.locations:
                if a is b:
                    continue
                diff = {d for (d, i), (_, j) in zip(a.part, b.part) if i != j} or \
                       ({d for d, _ in a.part} ^ {d for d, _ in b.part})
                mode = any(by_id[d].kind == "mode" for d in diff)
                guard = any(by_id[d].kind == "guard" for d in diff)
                comp.edges.append({"from": a.id, "to": b.id,
                                   "trigger": "mode" if mode and not guard else "guard" if guard and not mode else "both",
                                   "guard": b.inv, "reset": [],
                                   "effects_in_destination_flow": list(b.resets) if guard else []})

    if mode_resets:
        notes.append("Mode-change resets are shared events before the location flow: compare only "
                     "each event's fields with its previous registers on every call. Apply each event "
                     "once when enabled, including changes that keep all component locations unchanged.")
    notes.append("Resets in a destination location are already part of its flow; "
                 "effects_in_destination_flow is descriptive and must not be executed again on an edge.")
    if dom.fields:
        unused = [f for f in dom.fields if not any(f in d.fields for d in all_decisions)]
        if unused:
            notes.append(f"mode fields not read by this function: {', '.join(unused)}")
    if callees:
        notes.append("inlined from other functions: " + ", ".join(
            f"{d.spelling} ({Path(d.location.file.name).name})" for d, _, _, _ in callees))
    opaque = sorted({d.expr.split("(")[0] for fl in flows for d in fl.defs if d.kind in ("call", "reset")})
    if opaque:
        notes.append("opaque calls (no definition found): " + ", ".join(opaque))

    if modes is not None:
        for q in product:
            q.origins = sorted({" > ".join(o) for v in q.vectors for o in modes.get(v, ())}, key=len)
    return Automaton(g.name, dom, split, decisions, components, X, P, U, Y, shared_defs,
                     shared_updates, product, event_resets, timing_info, notes, held=H,
                     callee_files=sorted({d.location.file.name for d, _, _, _ in callees}),
                     base=base.id, reachable=modes is not None, event_flows=event_flows)


def _split_override(p: str, pair: list[Component], value_at) -> bool:
    """p depends on two automata. If some locations of one of them set p whatever the other
    does (e.g. a reset in the idle location), those locations override p and the other
    automaton's locations give p otherwise. Returns False if p does not split this way."""
    for over, other in (pair, pair[::-1]):
        table = {(lo.id, lt.id): value_at(p, {over.id: lo.part, other.id: lt.part})
                 for lo in over.locations for lt in other.locations}
        fixed = {lo.id for lo in over.locations
                 if len({table[(lo.id, lt.id)] for lt in other.locations}) == 1}
        normal = [lo for lo in over.locations if lo.id not in fixed]
        if not fixed or not normal:
            continue
        per_other = {lt.id: {table[(lo.id, lt.id)] for lo in normal} for lt in other.locations}
        if any(len(v) != 1 for v in per_other.values()):
            continue
        for lo in over.locations:
            if lo.id in fixed:
                lo.updates[p] = table[(lo.id, other.locations[0].id)]
                lo.overrides.add(p)
        for lt in other.locations:
            lt.updates[p] = per_other[lt.id].pop()
        return True
    return False


def discovered_patterns(disc):
    """Controller patterns whose mode branches are the conditions discovery resolved to
    predicates over the discovered fields."""
    from ha_extract.patterns_controller import controller_patterns
    slots = {c.key: i for i, c in enumerate(disc.candidates())}
    return controller_patterns(lambda c: disc.mode_tree(c, slots) is not None)


FIELD_SOURCES = ("discover", "pattern")


def automaton_for(tu: ci.TranslationUnit, fn: ci.Cursor, split: str = "reset",
                  patterns: str = "controller", modes: dict | None = None,
                  fields: str = "discover") -> tuple[Automaton, list[Instance]]:
    """fields: 'discover' finds the mode fields from the branches (discover.Discovery);
    'pattern' chooses them with the name-based patterns (the earlier method)."""
    assert fields in FIELD_SOURCES
    macros = MacroIndex(tu)
    g = FunctionGraphs(fn)
    disc = pset = None
    if fields == "discover" and patterns == "controller":
        from ha_extract.discover import Discovery
        disc = Discovery(fn)
        pset = discovered_patterns(disc)
    roots = match_function(g, macros, pset or pattern_set(patterns))
    a = build_automaton(g, roots, macros, split, index=disc.index if disc else None, modes=modes,
                        disc=disc, patterns=pset)
    a.reachable = modes is not None
    return a, roots


# ---------------------------------------------------------------- text report
def _wrap_list(items: list[str], width: int = 100, indent: str = "                ") -> str:
    lines, cur = [], ""
    for it in items:
        if cur and len(cur) + len(it) + 2 > width:
            lines.append(cur.rstrip(", "))
            cur = ""
        cur += it + ", "
    lines.append(cur.rstrip(", "))
    return ("\n" + indent).join(lines) if items else "-"


def report(a: Automaton, width: int = 160) -> str:
    dom = a.domain
    cut = lambda s: s if len(s) <= width else s[: width - 3] + "..."
    out = [f"== Hybrid automaton: {a.function}",
           f"form          H = {' ∥ '.join(c.id for c in a.components) or '(no decisions)'}"
           f"   (synchronous parallel composition; one function call = one step)"]
    if dom.fields:
        vals = list(dict.fromkeys(dom.short(x) for f in dom.fields for x in dom.values[f]))
        what = (f"({', '.join(dom.c_paths())})" if dom.inputs
                else f"sp->{dom.member}.({', '.join(dom.fields)})")
        out.append(f"mode vector   v = {what} ∈ "
                   f"{{{', '.join(vals)}}}^{len(dom.fields)}  ({dom.size} vectors, all considered)")
    if a.timing:
        out.append("rates         " + ", ".join(f"L{t['line']} {t['rate']} ({t['form']})" for t in a.timing)
                   + "   equations tagged @RATE run only on that rate's ticks")
    out.append(f"X state  ({len(a.state):>2}) {_wrap_list(a.state)}")
    out.append(f"H held   ({len(a.held):>2}) {_wrap_list(a.held)}")
    out.append(f"P params ({len(a.params):>2}) {_wrap_list(a.params)}")
    out.append(f"U inputs ({len(a.inputs):>2}) {_wrap_list(a.inputs)}")
    out.append(f"Y output ({len(a.outputs):>2}) {_wrap_list(a.outputs)}")
    if a.reachable:
        out.append(f"flat product  {len(a.product)} locations from the commander-reachable mode vectors "
                   f"(see 'reachable mode combinations' below)")
    else:
        out.append(f"flat product  {len(a.product)} locations = "
                   + " × ".join(str(len(c.locations)) for c in a.components))
    for n in a.notes:
        out.append(f"note: {n}")
    if a.continuous:
        out.append("continuous   " + a.continuous["flow"] + "   (sampled-data: memory held between ticks)")
        out.append("             invariant " + a.continuous["invariant"])
        for j in a.continuous["jumps"]:
            out.append(f"             jump when {j['guard']} ({j['tick']}): {j['reset']}")

    for event in a.event_resets:
        if event["event"] != "mode_change":
            continue
        out += ["", f"=== shared reset event {event['id']} (before location flow)"]
        out.append("  compare: " + ", ".join(event["fields"]))
        out.append("  guard: at least one compared field differs from its previous value")
        out.append("  previous registers start at zero; save the current fields after every comparison")
        out.append("  when enabled: " + ", ".join(event["calls"]) + " once per call")
        out.append("  checked even when all component locations stay unchanged")

    for c in a.components:
        out += ["", f"=== {c.title}", "locations"]
        for q in c.locations:
            vec = f"   [{q.vectors} local vectors]" if q.vectors else ""
            out.append(f"  {q.id}  {q.name}")
            out.append(f"        Inv: {q.inv}{vec}")
            for r in q.resets:
                out.append(f"        reset every step (already in location flow): {r}")
            if q.dynamics:
                dy = q.dynamics
                out.append(f"        dynamics: x := A x + B u + e at each tick (model {dy['model']}, "
                           f"{dy['states']} states); rows that differ from the base: "
                           f"{', '.join(dy['changed_rows'][:8]) or 'none'}"
                           + (" ..." if len(dy['changed_rows']) > 8 else "")
                           + (f"; C check {dy['check']}" if dy.get('check') else ""))
            for d in q.defs:
                out.append(cut(f"        {d.text()}"))
            for p, v in q.updates.items():
                mark = "   (overrides the other automata)" if p in q.overrides else ""
                out.append(cut(f"        {p}' = {v}{mark}"))
        out.append("edges")
        for e in c.edges:
            reset = f"   reset: {', '.join(e['reset'])}" if e["reset"] else ""
            effects = e.get("effects_in_destination_flow", [])
            if effects:
                reset += "   destination flow includes: " + ", ".join(effects)
            out.append(cut(f"  {e['from']} -> {e['to']}   [{e['trigger']}] when {e['guard']}{reset}"))

    if a.reachable:
        out += ["", f"=== reachable mode combinations (commander side): {len(a.product)} flat locations"]
        net = {c.id: c for c in a.components}
        for q in a.product:
            locs = []
            for c in a.components:
                part = tuple(x for x in q.signature if x[0] in c.ids)
                loc = next((l for l in c.locations if l.part == part), None)
                locs.append(loc.id if loc else "?")
            out.append(f"  {q.id:<6} [{', '.join(locs)}]  {len(q.vectors)} vector(s)  "
                       + (" && ".join(q.guard_inv) + "  " if q.guard_inv else "")
                       + f"Inv: {q.mode_inv}")
            if q.origins:
                out.append(f"         from: {q.origins[0]}" + (f"  (+{len(q.origins) - 1} more)" if len(q.origins) > 1 else ""))
        out.append("  edges: a mode switch can go from any of these locations to any other whose "
                   "Inv holds for the new vector; guard edges as in the automata above")
    if a.saturations:
        out += ["", f"=== saturation automata: {len(a.saturations)} (each chooses its side at every tick)"]
        for s_ in a.saturations:
            out.append(f"  {s_['id']:<5} {s_['kind']:<6} {s_['name']}")
            for r in s_["regions"]:
                g = r['guard'] if len(r['guard']) < 140 else r['guard'][:139] + "…"
                v = r['value'] if len(r['value']) < 80 else r['value'][:79] + "…"
                out.append(f"          {r['side']:<7} when {g}  ->  {v}")
            out.append(f"          in {len(s_['locations'])} model(s)")
    out += ["", f"=== shared flow (every location): {len(a.shared_defs)} equations"]
    out += [cut(f"  {d.text()}") for d in a.shared_defs]
    out.append("updates")
    out += [cut(f"  {p}' = {v}") for p, v in a.shared_updates.items()]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- DOT
def _q(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\l") + '\\l"'


def _short(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def automaton_dot(a: Automaton, max_eq: int = 6, width: int = 70, max_edges_full: int = 5) -> str:
    lines = [f"digraph {_q('HA ' + a.function)} {{", "  rankdir=LR; newrank=true;",
             '  node [shape=box, style="rounded,filled", fontname="monospace", fontsize=9];',
             '  edge [fontname="monospace", fontsize=8];']
    for c in a.components:
        lines.append(f"  subgraph cluster_{c.id} {{")
        lines.append(f"    label={_q(c.title)}; style=rounded; color=\"#6c8ebf\"; fontname=monospace; fontsize=10;")
        for q in c.locations:
            body = [f"{q.id}  {_short(q.name, width)}", f"Inv: {_short(q.inv, width)}"]
            body += [f"reset in location flow: {r}" for r in q.resets]
            if q.dynamics:
                body.append(f"ẋ=0, τ̇=1; tick: x:=A·x+B·u ({q.dynamics['model']})")
            eqs = [d.text() for d in q.defs if d.kind not in ("phi", "guard")] + \
                  [f"{p}' = {v}" for p, v in q.updates.items()]
            body += ["─" * 20] + [_short(e, width) for e in eqs[:max_eq]] if eqs else []
            if len(eqs) > max_eq:
                body.append(f"… {len(eqs) - max_eq} more (see 5_automaton.txt)")
            fill = "#f8d7da" if q.resets else ("#ffe5b4" if c.kind == "guard" else "#cfe2ff")
            lines.append(f"    {q.id.replace('.', '_')} [label={_q(chr(10).join(body))}, fillcolor=\"{fill}\"];")
        lines.append("  }")
        if len(c.locations) > max_edges_full:            # complete graph: summarise instead of n² arrows
            reset = sorted({r for e in c.edges for r in e["reset"]})
            text = [f"{c.id}: edge between every two locations ({len(c.edges)} edges)",
                    "guard: v ∈ Inv(target)"] + ([f"reset: {', '.join(reset)}"] if reset else [])
            effects = sorted({r for e in c.edges for r in e.get("effects_in_destination_flow", [])})
            if effects:
                text.append("destination flow may include: " + ", ".join(effects))
            lines.append(f"  {c.id}_edges [shape=note, style=filled, fillcolor=\"#eef3fb\", "
                         f"label={_q(chr(10).join(text))}];")
            continue
        for e in c.edges:
            label = _short(e["guard"], 40) + (f"\n/ {', '.join(e['reset'])}" if e["reset"] else "")
            effects = e.get("effects_in_destination_flow", [])
            if effects:
                label += "\nin destination flow: " + ", ".join(effects)
            color = "#d08a00" if e["trigger"] == "guard" else "#3b6fb6"
            lines.append(f"  {e['from'].replace('.', '_')} -> {e['to'].replace('.', '_')} "
                         f"[label={_q(label)}, color=\"{color}\", fontcolor=\"{color}\"];")
    shared = [f"Shared flow (all locations): {len(a.shared_defs)} equations, "
              f"{len(a.shared_updates)} updates",
              f"X ({len(a.state)}): " + _short(", ".join(a.state), 90),
              f"U ({len(a.inputs)}): " + _short(", ".join(a.inputs), 90),
              "H = " + " ∥ ".join(c.id for c in a.components) + "  (synchronous composition)"]
    lines.append(f"  shared [shape=note, style=filled, fillcolor=\"#fff8dc\", label={_q(chr(10).join(shared))}];")
    for index, event in enumerate(a.event_resets):
        if event["event"] != "mode_change":
            continue
        check_name = f"event_check_{index}"
        reset_name = f"event_reset_{index}"
        check_text = ["Shared mode-change check: every controller call", "Compare ONLY:"]
        check_text.extend(event["fields"])
        check_text += ["with previous values (initially zero)",
                       "After comparison: save current fields on both branches", "Also checked when locations stay unchanged"]
        reset_text = ["Before location flow: " + ", ".join(event["calls"]), "Once per call when the comparison detects a change"]
        lines.append(f"  {check_name} [shape=box, fillcolor=\"#e8f5ec\", label={_q(chr(10).join(check_text))}];")
        lines.append(f"  {reset_name} [shape=box, fillcolor=\"#f8d7da\", label={_q(chr(10).join(reset_text))}];")
        lines.append(f'  {check_name} -> {reset_name} [label="a compared field changed"];')
        lines.append(f'  {check_name} -> shared [label="compared fields unchanged"];')
        lines.append(f'  {reset_name} -> shared [label="then execute location flow"];')
    if a.saturations:                                     # saturation automata: one row per site
        rows = [f"Saturation automata ({len(a.saturations)}): side chosen at every tick"]
        for s_ in a.saturations:
            sides = " | ".join(r["side"] for r in s_["regions"])
            rows.append(f"{s_['id']} {s_['kind']} {_short(s_['name'], 60)}   [{sides}]")
        lines.append(f"  saturations [shape=note, style=filled, fillcolor=\"#fde2e4\", "
                     f"label={_q(chr(10).join(rows))}];")
    lines.append("}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("-f", "--function", required=True)
    ap.add_argument("--split-guards", default="reset", choices=SPLIT_POLICIES,
                    help="which continuous guards create locations (default: those whose arms reset)")
    ap.add_argument("--json", help="write the automaton as JSON to this path")
    args = ap.parse_args()
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)

    r = parse_file(args.file)
    fn = next((c for c in function_definitions(r.tu) if c.spelling == args.function), None)
    if fn is None:
        raise SystemExit(f"function {args.function!r} not defined in {Path(args.file).name}")
    try:
        a, _ = automaton_for(r.tu, fn, args.split_guards)
    except UnsupportedConstruct as e:
        raise SystemExit(f"{fn.spelling}: {e}")
    sys.stdout.write(report(a))
    if args.json:
        Path(args.json).write_text(json.dumps(a.to_dict(), indent=2, ensure_ascii=False))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
