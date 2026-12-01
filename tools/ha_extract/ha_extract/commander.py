"""Reachable setpoint modes: which mode vectors can reach the controller.

The controller reads `setpoint->mode.*` (and flags such as `velocity_body`); other code
writes them. This module finds every mode vector that can arrive at the controller's
setpoint parameter, by interprocedural dataflow analysis over the control flow graphs.

Algorithm: IFDS tabulation (Reps, Horwitz, Sagiv, POPL'95) over the exploded supergraph.
  - supergraph: the CFG of every function (cdg.FunctionGraphs), each node split into the
    events it performs in evaluation order (assignments, calls); call events are linked to
    the callee's entry and exit. Nodes that cannot change or filter a fact are skipped
    (sparse supergraph)
  - facts: (object, mode vector) — object is a setpoint variable, parameter or queue, the
    vector has one value per mode field ('*' = unknown). Writes transform facts one by one,
    so the flow functions are distributive and the tabulation is exact for this domain:
    a fact reaches a node iff some interprocedurally valid path produces it
  - procedure summaries (entry fact -> exit facts) are computed once per callee and fact,
    so a decoder reached from many call sites is analysed once per input vector
  - branches: the T/F/case edges of the CFG filter facts by the branch condition; a
    condition atom that occurs more than once in a function is remembered in the fact, so
    `if (posSetMode) ... if (!posSetMode)` stays consistent (path-sensitive where needed)

Nothing about the commander is written in; everything is derived from the code:
  tracked type   the struct of the input parameter the mode fields come from (setpoint_t);
                 that parameter and its fields are found by discover.py, not named
  program        every source file that uses that type
  call graph     direct calls, and calls through function pointers resolved by type:
                 any address-taken function whose type matches the pointer
                 (packetDecoders[type](...), controllerFunctions[i].update(...))
  entry points   functions that no analysed call reaches, directly or through a
                 function pointer (tasks, callbacks, init functions)
  observation    the controller function's entry: the facts of its setpoint parameter
  concurrency    tasks share globals and queues. A task's global values become visible
                 to the others at its yield points (end of an entry function, loop
                 heads) and are fed back at every entry point and loop head, until no
                 new global value appears (rounds of the tabulation). Preemption in the
                 middle of a function body is not modelled.

Library functions have no source here, so their effect on memory is modelled (LIBRARY):
memset / memcpy and the FreeRTOS queue send/receive functions. The entries are chosen by
hand; see the note at LIBRARY for the limitation and the planned fix.

    python -m ha_extract.commander
"""
from __future__ import annotations

import argparse
import itertools
import re
import signal
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import clang.cindex as ci

from ha_extract.ast_util import binary_op, children, member_path, strip, unary_op
from ha_extract.cdg import FunctionGraphs, Label, UnsupportedConstruct
from ha_extract.flow import _source_slice
from ha_extract.parse import REPO_ROOT, parse_file

K = ci.CursorKind

# LIBRARY: what calls without a definition in the analysed program do to setpoint objects.
#
# LIMITATION (hand-selected): which functions appear here was decided by hand, from reading the
# Crazyflie commander. Only these calls become events (_walk, _effects, process); any other
# call without a definition is silently ignored, even if it writes a setpoint. A function left
# out of this table (e.g. xQueueSendFromISR, a new copy helper, another firmware's queue API)
# would drop that data flow without warning, and the reachable mode combinations, and so the
# automaton's mode domain, would be wrong.
#
# Checked for this firmware (2026-12): the calls without a definition that receive a setpoint
# object (selected by argument type / resolved object, not by name) are exactly memcpy, memset,
# xQueueOverwrite, xQueuePeek and xQueueSend, all covered below.
#
# FUTURE WORK, for using this generator on other code:
#   1. Select automatically: every call without a definition whose arguments carry a tracked
#      object (pointer, &obj, through casts) becomes an event, whether or not it is listed here.
#   2. Give each selected call its effect from the code, not from a name:
#        - builtins recognised by clang (BuiltinAttr: memcpy, memset, memmove) -> C semantics;
#        - functions whose source is part of the build (vendor/Kbuild compiles FreeRTOS/queue.c;
#          the pinned submodule must be checked out) -> analysed like any other function, which
#          needs a memory model for the queue storage (pcWriteTo / pcReadFrom, uxItemSize);
#        - anything else -> from the prototype: objects behind non-const pointers become '*'.
#   3. Gate: list calls that could not be given an effect as "unmodelled" in 5_modes.txt; if one
#      lies on the way from a producer to the controller, do not restrict the mode domain.
LIBRARY = {"memset": "zero", "memcpy": "copy",
           "xQueueOverwrite": "send", "xQueueSend": "send", "xQueueSendToBack": "send",
           "xQueueSendToFront": "send", "xQueuePeek": "recv", "xQueueReceive": "recv"}
MAX_ATOMS = 4
MAX_ORIGIN = 3
LOOPS = ("while", "for", "do")


@dataclass(frozen=True)
class Fact:
    obj: str                       # g:… global/static, q:… queue, l:… local, p:… parameter
    vec: tuple                     # one value per mode field, '*' = unknown
    atoms: frozenset = frozenset() # decided branch conditions: (function, condition, value)
    origin: tuple = ()             # where the vector was written (last MAX_ORIGIN events)


def _push(origin: tuple, label: str) -> tuple:
    if origin and origin[-1] == label:
        return origin
    return (tuple(x for x in origin if x != label) + (label,))[-MAX_ORIGIN:]


def _text(c: ci.Cursor) -> str:
    toks = [t.spelling for t in c.get_tokens()]
    return " ".join(toks) if toks else _source_slice(c)


def _is_global(obj: str) -> bool:
    return obj[:2] in ("g:", "q:")


# ---------------------------------------------------------------- the program
class Program:
    """Functions of a set of files, with a call graph that resolves function pointers by type."""

    def __init__(self, files: list[str]):
        self.files = files
        self.tus = [parse_file(f).tu for f in files]
        self.defs: dict[str, ci.Cursor] = {}
        self.by_name: dict[str, list[ci.Cursor]] = defaultdict(list)
        callee_pos, refs = set(), []
        for tu in self.tus:
            for top in tu.cursor.get_children():
                if not (top.location.file and top.location.file.name == tu.spelling):
                    continue
                for c in top.walk_preorder():
                    if c.kind == K.FUNCTION_DECL and c.is_definition():
                        self.defs[c.get_usr()] = c
                        self.by_name[c.spelling].append(c)
                    elif c.kind == K.CALL_EXPR and children(c):
                        callee_pos.add(self._pos(strip(children(c)[0])))
                    elif c.kind == K.DECL_REF_EXPR and c.referenced is not None \
                            and c.referenced.kind == K.FUNCTION_DECL:
                        refs.append(c)
        # a function used as a value (initialiser, argument, assignment) has its address taken
        self.address_taken = {r.referenced.get_usr() for r in refs if self._pos(r) not in callee_pos}
        self._targets: dict = {}

    @staticmethod
    def _pos(c: ci.Cursor):
        f = c.extent.start.file
        return (f.name if f else "", c.extent.start.offset)

    def definition(self, decl: ci.Cursor) -> ci.Cursor | None:
        d = self.defs.get(decl.get_usr())
        if d is not None:
            return d
        cands = [x for x in self.by_name.get(decl.spelling, []) if x.storage_class != ci.StorageClass.STATIC]
        return cands[0] if cands else None

    def targets(self, call: ci.Cursor) -> list[ci.Cursor]:
        """Functions a call may invoke (indirect calls: address-taken functions of the same type)."""
        key = self._pos(call)
        if key not in self._targets:
            ref = call.referenced
            if ref is not None and ref.kind == K.FUNCTION_DECL:
                d = self.definition(ref)
                out = [d] if d is not None else []
            else:
                callee = strip(children(call)[0]) if children(call) else None
                out = []
                if callee is not None:
                    t = callee.type.get_canonical()
                    if t.kind == ci.TypeKind.POINTER:
                        t = t.get_pointee().get_canonical()
                    sig = t.spelling
                    out = [self.defs[u] for u in sorted(self.address_taken)
                           if u in self.defs and self.defs[u].type.get_canonical().spelling == sig]
            self._targets[key] = out
        return self._targets[key]


# ---------------------------------------------------------------- the analysis
class ModeSearch:
    """IFDS tabulation of (object, mode vector) facts to the controller's setpoint parameter."""

    def __init__(self, controller: ci.Cursor, fields: list[str], values: dict[str, list[str]],
                 paths: list[tuple], member: str = "mode", files: list[str] | None = None,
                 input_index: int | None = None):
        self.fields, self.values, self.member = fields, values, member
        # a field is identified by its declaration path (FIELD_DECL USRs), its name is for display
        self.slot = {tuple(p): i for i, p in enumerate(paths)}
        self.enum_fields = [f for f in fields if values[f][0] != "false"]
        self.flag_fields = [f for f in fields if values[f][0] == "false"]
        self.zero = tuple(values[f][0] for f in fields)
        self.star = tuple("*" for _ in fields)
        # the tracked type: the input parameter the fields belong to (discover.py), or, for the
        # name-based field list, the parameter whose pointee has the `mode` member
        params = list(controller.get_arguments())
        if input_index is not None:                       # given by the user (discovery)
            self.tap_index = input_index
        else:
            self.tap_index = next(i for i, p in enumerate(params) if self._has_member(p.type, member))
        sp_type = params[self.tap_index].type.get_pointee()
        self.tracked = sp_type.get_canonical().spelling.replace("const ", "")
        self.typedef = sp_type.spelling.replace("const ", "").strip()
        if files is None:
            word = re.compile(rf"\b{re.escape(self.typedef)}\b")
            files = [str(f) for f in sorted((REPO_ROOT / "src").rglob("*.c"))
                     if word.search(f.read_text(errors="replace"))]
        self.prog = Program(files)
        self.tap_usr = controller.get_usr()
        self.graphs: dict[str, FunctionGraphs | None] = {}
        self.nodes: dict[str, dict] = {}
        self.events_cache: dict = {}
        self.recurring_cache: dict = {}
        self.writes, self.calls = self._effects()
        self.relevant = self.writes | self._reaching(self.tap_usr)
        self.sparse: dict = {}
        # tabulation state
        self.path: set = set()
        self.work: deque = deque()
        self.incoming: dict = defaultdict(set)
        self.end: dict = defaultdict(set)
        self.loop_heads: set = set()
        self.G: set = set()
        self.found: set = set()
        self.tap: set = set()
        self.rounds = 0

    # ---- types and objects
    @staticmethod
    def _has_member(t: ci.Type, member: str) -> bool:
        t = t.get_canonical()
        if t.kind != ci.TypeKind.POINTER:
            return False
        decl = t.get_pointee().get_canonical().get_declaration()
        return any(c.kind == K.FIELD_DECL and c.spelling == member for c in decl.get_children())

    def is_tracked(self, t: ci.Type) -> bool:
        t = t.get_canonical()
        while t.kind == ci.TypeKind.POINTER:
            t = t.get_pointee().get_canonical()
        return t.spelling.replace("const ", "") == self.tracked

    def key(self, decl: ci.Cursor, fn: ci.Cursor) -> str:
        stem = Path(decl.location.file.name).stem if decl.location.file else "?"
        if decl.kind == K.PARM_DECL:
            return f"p:{fn.spelling}:{decl.spelling}"
        parent = decl.semantic_parent
        if parent is not None and parent.kind == K.TRANSLATION_UNIT:
            return f"g:{stem}:{decl.spelling}"
        if decl.storage_class == ci.StorageClass.STATIC:
            return f"g:{stem}:{fn.spelling}:{decl.spelling}"
        return f"l:{fn.spelling}:{decl.spelling}"

    def obj(self, e: ci.Cursor, fn: ci.Cursor) -> str | None:
        e = strip(e)
        while unary_op(e) in ("&", "*"):
            e = strip(children(e)[0])
        if e.kind == K.DECL_REF_EXPR and e.referenced is not None and \
                e.referenced.kind in (K.VAR_DECL, K.PARM_DECL) and self.is_tracked(e.referenced.type):
            return self.key(e.referenced, fn)
        return None

    @staticmethod
    def queue(e: ci.Cursor) -> str | None:
        e = strip(e)
        if e.kind == K.DECL_REF_EXPR and e.referenced is not None:
            return "q:" + (e.referenced.get_usr() or e.referenced.spelling)
        return None

    def field_ref(self, lhs: ci.Cursor, fn: ci.Cursor):
        """(object, slot) of a write to a tracked field: the member declarations clang resolved
        for the access (sp->mode.z -> mode, z) must form one of the domain's field paths."""
        mp = member_path(lhs)
        if mp is None:
            return None
        base, path = mp
        i = self.slot.get(path)
        if i is None:
            return None
        o = self.obj(base, fn)
        return (o, i) if o else None

    def _whole_lhs(self, lhs: ci.Cursor, fn: ci.Cursor) -> str | None:
        s = strip(lhs)
        if s.type.get_canonical().kind == ci.TypeKind.POINTER or not self.is_tracked(s.type):
            return None
        return self.obj(lhs, fn)

    # ---- which functions can change tracked objects (call graph fixpoint)
    def _effects(self) -> set[str]:
        direct, calls = set(), defaultdict(set)
        for usr, d in self.prog.defs.items():
            for c in d.walk_preorder():
                if c.kind == K.CALL_EXPR:
                    tg = self.prog.targets(c)
                    if c.spelling in LIBRARY and not tg:
                        direct.add(usr)
                    calls[usr] |= {t.get_usr() for t in tg}
                elif binary_op(c) == "=":
                    lhs = children(c)[0]
                    if self.field_ref(lhs, d) or self._whole_lhs(lhs, d):
                        direct.add(usr)
                elif c.kind == K.VAR_DECL and self.is_tracked(c.type):
                    direct.add(usr)
        eff = set(direct)
        changed = True
        while changed:
            changed = False
            for u, cs in calls.items():
                if u not in eff and cs & eff:
                    eff.add(u)
                    changed = True
        return eff, calls

    def _reaching(self, target: str) -> set[str]:
        """Functions that can (transitively) call `target`."""
        out, changed = set(), True
        while changed:
            changed = False
            for u, cs in self.calls.items():
                if u not in out and (target in cs or cs & out):
                    out.add(u)
                    changed = True
        return out

    # ---- supergraph nodes: CFG nodes split into events
    def graph(self, fn: ci.Cursor) -> FunctionGraphs | None:
        u = fn.get_usr()
        if u not in self.graphs:
            try:
                g = FunctionGraphs(fn)
                self.nodes[u] = {n.id: n for n in g.cfg.nodes}
            except (UnsupportedConstruct, ValueError, StopIteration):
                g = None
            self.graphs[u] = g
        return self.graphs[u]

    def events(self, fn: ci.Cursor, node) -> list[tuple]:
        k = (fn.get_usr(), node.id)
        if k not in self.events_cache:
            if node.kind in ("entry", "exit"):
                c = None
            elif node.is_predicate:
                c = node.cond
            elif node.kind == "return":
                kids = children(node.cursor)
                c = kids[0] if kids else None
            else:
                c = node.cursor
            out: list[tuple] = []
            if c is not None:
                self._walk(c, fn, out)
            self.events_cache[k] = out
        return self.events_cache[k]

    def _walk(self, x: ci.Cursor, fn, out: list) -> None:
        x = strip(x)
        if x.kind == K.DECL_STMT:
            for vd in children(x):
                if vd.kind != K.VAR_DECL:
                    continue
                init = [k for k in children(vd) if k.kind.is_expression()]
                for i in init:
                    self._walk(i, fn, out)
                if self.is_tracked(vd.type) and vd.storage_class != ci.StorageClass.STATIC \
                        and vd.type.get_canonical().kind != ci.TypeKind.POINTER:
                    out.append(("decl", vd, init[-1] if init else None))
            return
        if binary_op(x) == "=":
            lhs, rhs = children(x)
            self._walk(rhs, fn, out)
            if self.field_ref(lhs, fn) or self._whole_lhs(lhs, fn):
                out.append(("assign", lhs, rhs))
            return
        if x.kind == K.CALL_EXPR:
            for a in x.get_arguments():
                self._walk(a, fn, out)
            tg = self.prog.targets(x)
            if (x.spelling in LIBRARY and not tg) or any(
                    t.get_usr() in self.relevant or t.get_usr() == self.tap_usr for t in tg):
                out.append(("call", x))
            return
        for k in children(x):
            self._walk(k, fn, out)

    # ---- conditions
    def formula(self, c: ci.Cursor):
        c = strip(c)
        op = binary_op(c)
        if op in ("&&", "||"):
            a, b = children(c)
            return (op, self.formula(a), self.formula(b))
        if unary_op(c) == "!":
            return ("!", self.formula(children(c)[0]))
        return ("atom", _text(c))

    def _atoms(self, f, out):
        if f[0] == "atom":
            out.append(f[1])
        else:
            for x in f[1:]:
                self._atoms(x, out)
        return out

    def _eval(self, f, env):
        if f[0] == "atom":
            return env.get(f[1])
        if f[0] == "!":
            v = self._eval(f[1], env)
            return None if v is None else not v
        a, b = self._eval(f[1], env), self._eval(f[2], env)
        if f[0] == "&&":
            return False if a is False or b is False else (True if a and b else None)
        return True if a is True or b is True else (False if a is False and b is False else None)

    def recurring(self, fn: ci.Cursor) -> set[str]:
        """Condition atoms that occur more than once in a function: only these are remembered."""
        u = fn.get_usr()
        if u not in self.recurring_cache:
            counts: dict[str, int] = defaultdict(int)
            for k in fn.walk_preorder():
                if k.kind in (K.IF_STMT, K.WHILE_STMT, K.CONDITIONAL_OPERATOR, K.DO_STMT):
                    kids = children(k)
                    cond = kids[1] if k.kind == K.DO_STMT else kids[0]
                    for a in set(self._atoms(self.formula(cond), [])):
                        counts[a] += 1
            self.recurring_cache[u] = {a for a, n in counts.items() if n > 1}
        return self.recurring_cache[u]

    def assume(self, d: Fact, fn: ci.Cursor, cond: ci.Cursor, value: bool) -> list[Fact]:
        """Facts in which `cond` can have `value` (remembering repeated atoms)."""
        f = self.formula(cond)
        scope = fn.get_usr()
        keep = self.recurring(fn)
        env = {k: v for s, k, v in d.atoms if s == scope}
        free = [a for a in dict.fromkeys(self._atoms(f, [])) if a in keep and a not in env][:MAX_ATOMS]
        out = []
        for bits in itertools.product((True, False), repeat=len(free)):
            e2 = {**env, **dict(zip(free, bits))}
            v = self._eval(f, e2)
            if v is None or v == value:
                atoms = d.atoms | {(scope, a, b) for a, b in zip(free, bits)}
                out.append(Fact(d.obj, d.vec, frozenset(atoms), d.origin))
        return out

    # ---- flow functions
    def value(self, e: ci.Cursor, field: str) -> set[str]:
        e = strip(e)
        if e.kind == K.CONDITIONAL_OPERATOR:
            kids = children(e)
            return self.value(kids[1], field) | self.value(kids[2], field)
        vals = self.values[field]
        if e.kind == K.DECL_REF_EXPR and e.referenced is not None \
                and e.referenced.kind == K.ENUM_CONSTANT_DECL and e.spelling in vals:
            return {e.spelling}
        t = _text(e).strip("() ")
        if field in self.flag_fields:
            return {"true"} if t in ("true", "1") else {"false"} if t in ("false", "0") else {"*"}
        if t.isdigit() and int(t) < len(vals):
            return {vals[int(t)]}
        return {t} if t in vals else {"*"}

    def label(self, d: Fact | None, fn: ci.Cursor) -> str:
        """Origin event of a write: the function, and the switch case taken in it, if any."""
        if d is not None:
            for s, k, v in d.atoms:
                if s == fn.get_usr() and k.startswith("switch ") and isinstance(v, str):
                    return f"{fn.spelling}:{v}"
        return fn.spelling

    @staticmethod
    def _zero_init(c: ci.Cursor) -> bool:
        lits = [x for x in c.walk_preorder() if x.kind in (K.INTEGER_LITERAL, K.FLOATING_LITERAL)]
        others = [x for x in c.walk_preorder() if x.kind in (K.DECL_REF_EXPR, K.CALL_EXPR)]
        return not others and all(_text(x).strip() in ("0", "0.0", "0.0f", "") for x in lits)

    def whole(self, o: str, rhs, fn, d: Fact | None) -> list:
        """o = rhs for a whole setpoint (declarations, assignments, memset, memcpy)."""
        if (isinstance(rhs, str) and rhs == "zero") or (rhs is not None and not isinstance(rhs, str)
                             and strip(rhs).kind in (K.COMPOUND_LITERAL_EXPR, K.INIT_LIST_EXPR)
                             and self._zero_init(strip(rhs))):
            if d is None:
                return [None, Fact(o, self.zero, frozenset(), (fn.spelling,))]
            return [] if d.obj == o else [d]
        src = self.obj(rhs, fn) if rhs is not None and not isinstance(rhs, str) else None
        if src is None:
            if d is None:
                return [None, Fact(o, self.star, frozenset(), (fn.spelling,))]
            return [] if d.obj == o else [d]
        if d is None:
            return [None]
        if d.obj == src:
            return [d] + ([] if src == o else [Fact(o, d.vec, d.atoms, _push(d.origin, self.label(d, fn)))])
        return [] if d.obj == o else [d]

    def normal(self, ev: tuple, fn: ci.Cursor, d: Fact | None) -> list:
        kind = ev[0]
        if kind == "decl":
            _, vd, init = ev
            return self.whole(self.key(vd, fn), init, fn, d)
        if kind == "assign":
            _, lhs, rhs = ev
            fr = self.field_ref(lhs, fn)
            if fr is None:
                return self.whole(self._whole_lhs(lhs, fn), rhs, fn, d)
            o, i = fr
            f = self.fields[i]                            # display name: value() reads it as before
            if d is None or d.obj != o:
                return [d]
            r = strip(rhs)
            if r.kind == K.CONDITIONAL_OPERATOR:      # c ? A : B, correlated through atoms
                c, ta, fa = children(r)
                out = []
                for val, branch in ((True, ta), (False, fa)):
                    for d2 in self.assume(d, fn, c, val):
                        out += [Fact(o, d2.vec[:i] + (v,) + d2.vec[i + 1:], d2.atoms,
                                     _push(d2.origin, self.label(d2, fn))) for v in self.value(branch, f)]
                return out
            return [Fact(o, d.vec[:i] + (v,) + d.vec[i + 1:], d.atoms, _push(d.origin, self.label(d, fn)))
                    for v in self.value(rhs, f)]
        call = ev[1]                                      # library models
        model = LIBRARY.get(call.spelling)
        args = list(call.get_arguments())
        if model == "zero" and args and self.obj(args[0], fn):
            return self.whole(self.obj(args[0], fn), "zero", fn, d)
        if model == "copy" and len(args) >= 2 and self.obj(args[0], fn):
            return self.whole(self.obj(args[0], fn), args[1], fn, d)
        if model == "send" and len(args) >= 2:
            q, o = self.queue(args[0]), self.obj(args[1], fn)
            if q and o and d is not None and d.obj == o:
                return [d, Fact(q, d.vec, frozenset(), d.origin)]
            return [d]
        if model == "recv" and len(args) >= 2:
            q, o = self.queue(args[0]), self.obj(args[1], fn)
            if q and o and d is not None:
                if d.obj == q:
                    return [d, Fact(o, d.vec, frozenset(), d.origin)]
                if d.obj == o:
                    return []
            return [d]
        return [d]

    def bindings(self, call: ci.Cursor, fn: ci.Cursor, callee: ci.Cursor) -> dict[str, str]:
        """callee parameter key -> caller object passed to it."""
        out = {}
        params = [p for p in callee.get_children() if p.kind == K.PARM_DECL]
        for p, a in zip(params, call.get_arguments()):
            o = self.obj(a, fn)
            if o is not None and self.is_tracked(p.type):
                out[f"p:{callee.spelling}:{p.spelling}"] = o
        return out

    def call_flow(self, call, fn, callee, d):
        if d is None:
            return [None]
        out = [d] if _is_global(d.obj) else []
        for pk, o in self.bindings(call, fn, callee).items():
            if o == d.obj:
                out.append(Fact(pk, d.vec, d.atoms, d.origin))
        return out

    def return_flow(self, call, fn, callee, d4):
        if d4 is None:
            return [None]
        scope = callee.get_usr()
        atoms = frozenset(a for a in d4.atoms if a[0] != scope)
        if _is_global(d4.obj):
            return [Fact(d4.obj, d4.vec, atoms, d4.origin)]
        back = self.bindings(call, fn, callee)
        if d4.obj in back:
            return [Fact(back[d4.obj], d4.vec, atoms, d4.origin)]
        return []

    def call_to_return(self, call, fn, callees, d):
        if d is None or not callees:
            return [d]
        if _is_global(d.obj):
            return []
        passed = set()
        for c in callees:
            passed |= set(self.bindings(call, fn, c).values())
        return [] if d.obj in passed else [d]

    def edge_flow(self, node, label: Label | None, fn, d):
        if d is None or label is None:
            return [d]
        if node.kind == "switch" and node.cond is not None and label.kind in ("case", "default"):
            key = f"switch {_text(node.cond)}"
            val = label.text if label.kind == "case" else "default"
            scope = fn.get_usr()
            have = [v for s, k, v in d.atoms if s == scope and k == key]
            if have and have[0] != val:
                return []
            return [Fact(d.obj, d.vec, d.atoms | {(scope, key, val)}, d.origin)]
        if node.kind in ("if",) + LOOPS and node.cond is not None and label.kind in ("T", "F"):
            return self.assume(d, fn, node.cond, label.kind == "T")
        return [d]

    # ---- tabulation
    def prop(self, fn: ci.Cursor, d1, n, d2) -> None:
        e = (fn.get_usr(), d1, n, d2)
        if e not in self.path:
            self.path.add(e)
            self.work.append((fn, d1, n, d2))

    def publish(self, d2) -> None:
        """A global value other tasks can observe (at a yield point of this task)."""
        if d2 is not None and _is_global(d2.obj):
            self.found.add(Fact(d2.obj, d2.vec, frozenset(), d2.origin))

    def process(self, fn, d1, n, d2) -> None:
        g = self.graph(fn)
        nid, k = n
        node = self.nodes[fn.get_usr()][nid]
        evs = self.events(fn, node)
        if node.kind in LOOPS and k == 0:                     # a yield point of the task
            self.publish(d2)
            if d2 is None:                                    # interference from other tasks
                self.loop_heads.add((fn, d1, n))
                for gf in self.G:
                    self.prop(fn, d1, n, gf)
        if k < len(evs):
            ev = evs[k]
            nxt = (nid, k + 1)
            if ev[0] == "call" and not (ev[1].spelling in LIBRARY and not self.prog.targets(ev[1])):
                call = ev[1]
                callees = []
                for c in self.prog.targets(call):
                    if c.get_usr() == self.tap_usr:              # the observation point
                        args = list(call.get_arguments())
                        if d2 is not None and self.tap_index < len(args) and \
                                self.obj(args[self.tap_index], fn) == d2.obj:
                            self.tap.add((d2.vec, d2.origin))
                        continue
                    if c.get_usr() not in self.relevant or self.graph(c) is None:
                        continue
                    callees.append(c)
                    for d3 in self.call_flow(call, fn, c, d2):
                        self.prop(c, d3, (self.graph(c).entry.id, 0), d3)
                        self.incoming[(c.get_usr(), d3)].add((fn, n, d1, d2))
                        for d4 in list(self.end[(c.get_usr(), d3)]):
                            for d5 in self.return_flow(call, fn, c, d4):
                                self.prop(fn, d1, nxt, d5)
                for d in self.call_to_return(call, fn, callees, d2):
                    self.prop(fn, d1, nxt, d)
            else:
                for d in self.normal(ev, fn, d2):
                    self.prop(fn, d1, nxt, d)
            return
        if node is g.exit:
            if fn.get_usr() in self.entry_usrs:               # end of a task step / callback
                self.publish(d2)
            key = (fn.get_usr(), d1)
            if d2 not in self.end[key]:
                self.end[key].add(d2)
                for caller, cn, cd1, cd2 in list(self.incoming[key]):
                    cnode = self.nodes[caller.get_usr()][cn[0]]
                    call = self.events(caller, cnode)[cn[1]][1]
                    for d5 in self.return_flow(call, caller, fn, d2):
                        self.prop(caller, cd1, (cn[0], cn[1] + 1), d5)
            return
        for label, succ in self.successors(fn, node):
            for d in self.edge_flow(node, label, fn, d2):
                self.prop(fn, d1, (succ.id, 0), d)

    def kept(self, fn, node) -> bool:
        """Nodes the facts must visit: entry/exit, nodes with events, branches that filter
        facts (switches, conditions with a repeated atom) and loop heads (interference)."""
        if node.kind in ("entry", "exit") or node.kind in LOOPS or node.kind == "switch":
            return True
        if self.events(fn, node):
            return True
        if node.kind == "if" and node.cond is not None:
            return bool(set(self._atoms(self.formula(node.cond), [])) & self.recurring(fn))
        return False

    def successors(self, fn, node) -> list:
        """(label, next kept node): the CFG with pass-through nodes skipped (sparse IFDS)."""
        key = (fn.get_usr(), node.id)
        if key not in self.sparse:
            g = self.graph(fn)
            out = []
            for _, s, label in g.cfg.out_edges(node, data="label"):
                seen, stack = set(), [s]
                while stack:
                    x = stack.pop()
                    if x.id in seen:
                        continue
                    seen.add(x.id)
                    if self.kept(fn, x):
                        out.append((label, x))
                    else:
                        stack += [t for _, t in g.cfg.out_edges(x)]
            self.sparse[key] = out
        return self.sparse[key]

    def roots(self) -> list[ci.Cursor]:
        """Entry points: relevant functions that no analysed call (direct or through a
        function pointer) can reach: tasks, callbacks, init functions called from elsewhere."""
        called = set().union(*self.calls.values()) if self.calls else set()
        return [self.prog.defs[u] for u in sorted(self.relevant) if u not in called]

    def solve(self, rounds: int = 20) -> None:
        for tu in self.prog.tus:                          # statics/globals start zero-initialised
            for c in tu.cursor.walk_preorder():
                if c.kind == K.VAR_DECL and self.is_tracked(c.type) \
                        and c.type.get_canonical().kind != ci.TypeKind.POINTER \
                        and c.location.file and c.location.file.name == tu.spelling:
                    fn = c.semantic_parent
                    if fn.kind == K.TRANSLATION_UNIT or c.storage_class == ci.StorageClass.STATIC:
                        self.G.add(Fact(self.key(c, fn), self.zero, frozenset(), ("init",)))
        self.found = set(self.G)
        self.entry_points = [r for r in self.roots() if self.graph(r) is not None]
        self.entry_usrs = {r.get_usr() for r in self.entry_points}
        for _ in range(rounds):
            self.rounds += 1
            for r in self.entry_points:
                entry = (self.graph(r).entry.id, 0)
                self.prop(r, None, entry, None)
                for gf in self.G:
                    self.prop(r, None, entry, gf)
            for fn, d1, n in list(self.loop_heads):
                for gf in self.G:
                    self.prop(fn, d1, n, gf)
            while self.work:
                self.process(*self.work.popleft())
            new = self.found - self.G
            if not new:
                return
            self.G |= new

    def reachable(self) -> dict[tuple, set[tuple]]:
        out: dict[tuple, set] = {}
        for vec, origin in self.tap:
            choices = [self.values[f] if v == "*" else [v] for f, v in zip(self.fields, vec)]
            for v in itertools.product(*choices):
                out.setdefault(v, set()).add(origin)
        return out


class MultiSearch:
    """Mode fields from several input parameters: one search per parameter, and the joint
    vectors are the product of their results. Correlation between parameters is not tracked
    (an over-approximation of the reachable vectors)."""

    def __init__(self, controller: ci.Cursor, dom, groups: list[list[int]], files=None):
        self.n = len(dom.fields)
        self.parts = [(g, ModeSearch(controller, [dom.fields[i] for i in g],
                                     {dom.fields[i]: dom.values[dom.fields[i]] for i in g},
                                     [dom.paths[i] for i in g], files=files, input_index=dom.params[g[0]]))
                      for g in groups]

    def solve(self) -> None:
        for _, s in self.parts:
            s.solve()

    def reachable(self) -> dict[tuple, set]:
        out: dict[tuple, set] = {}
        for combo in itertools.product(*[list(s.reachable().items()) for _, s in self.parts]):
            vec: list = [None] * self.n
            origins: set = set()
            for (g, _), (v, os_) in zip(self.parts, combo):
                for i, x in zip(g, v):
                    vec[i] = x
                origins |= os_
            out[tuple(vec)] = origins
        return out

    # what report() reads
    @property
    def graphs(self):
        return {k: v for _, s in self.parts for k, v in s.graphs.items()}

    @property
    def prog(self):
        from types import SimpleNamespace
        return SimpleNamespace(files=sorted({f for _, s in self.parts for f in s.prog.files}),
                               tus=[t for _, s in self.parts for t in s.prog.tus])

    @property
    def rounds(self):
        return max(s.rounds for _, s in self.parts)

    @property
    def path(self):
        return [e for _, s in self.parts for e in s.path]

    @property
    def entry_points(self):
        seen = {}
        for _, s in self.parts:
            for e in s.entry_points:
                seen.setdefault(e.get_usr(), e)
        return list(seen.values())


def search_for(controller: ci.Cursor, dom, files: list[str] | None = None):
    """The search for an automaton's mode domain: discovered (one search per input parameter the
    fields come from) or name-based (the parameter whose struct has the `mode` member)."""
    if dom.disc is None:
        return ModeSearch(controller, dom.fields, dom.values, dom.paths, dom.member or "mode", files=files)
    groups: dict[int, list[int]] = {}
    for i, p in enumerate(dom.params):
        groups.setdefault(p, []).append(i)
    if len(groups) == 1:
        (p, _), = groups.items()
        return ModeSearch(controller, dom.fields, dom.values, dom.paths, files=files, input_index=p)
    return MultiSearch(controller, dom, list(groups.values()), files)


def commander_modes(controller: ci.Cursor, fields: list[str], values: dict[str, list[str]],
                    paths: list[tuple], member: str = "mode", input_index: int | None = None) -> dict[tuple, set]:
    ms = ModeSearch(controller, fields, values, paths, member, input_index=input_index)
    ms.solve()
    return ms.reachable()


def short(v: str) -> str:
    return v[4:] if v.startswith("mode") else v


def report(fields, modes: dict[tuple, set], search=None) -> str:
    out = [f"== Mode vectors reaching the controller: {len(modes)}"]
    if isinstance(search, MultiSearch):
        out.append("   fields from several input parameters: searched per parameter, joint vectors "
                   "= product (correlation between parameters not tracked)")
    if search is not None:
        out.append(f"   IFDS tabulation over the CFGs of {sum(g is not None for g in search.graphs.values())} "
                   f"functions in {len(search.prog.files)} files ({search.rounds} rounds, "
                   f"{len(search.path)} path edges); entry points: "
                   + ", ".join(r.spelling for r in search.entry_points))
    out.append("   " + "  ".join(f"{f:>9}" for f in fields) + "   from")
    for vec in sorted(modes, key=lambda v: [str(x) for x in v]):
        origins = sorted({" > ".join(o) for o in modes[vec]}, key=len)
        out.append("   " + "  ".join(f"{short(v):>9}" for v in vec) + "   " + origins[0]
                   + (f"  (+{len(origins) - 1} more)" if len(origins) > 1 else ""))
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controller", default="src/modules/src/controller/controller_pid.c")
    ap.add_argument("-f", "--function", default="controllerPid")
    args = ap.parse_args()
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    from ha_extract.automaton import automaton_for
    from ha_extract.cdg import function_definitions
    r = parse_file(args.controller)
    fn = next(c for c in function_definitions(r.tu) if c.spelling == args.function)
    a, _ = automaton_for(r.tu, fn)
    ms = search_for(fn, a.domain)
    ms.solve()
    sys.stdout.write(report(a.domain.fields, ms.reachable(), ms))


if __name__ == "__main__":
    main()
