"""Discover the mode fields: which fields of the controller's input decide its branches.

Input (from the user): the controller function. Nothing else is named; which parameters are
inputs is derived: a parameter is an input unless the controller (or a callee it is passed to)
writes through it (by value, pointer to const, or never written through). The analysis is a
backward slice on the CFGs (cdg.FunctionGraphs):

  start     the condition of every branch (if / switch / loop) of the controller and of every
            function it calls (with a definition), in every calling context
  resolve   each condition is rewritten into a tree over its sources, once, and that tree is
            used both to find the fields and to build the HA guards:
              local variable   its reaching definitions on the CFG: one -> its right-hand side,
                               several -> phi(values, the branches deciding between them)
              memory           globals, statics and what pointers point to (output parameters,
                               objects passed by address), as locations (root declaration,
                               FIELD_DECL path, through a pointer or not). Within a function: reaching
                               definitions of the location (a call is a possible definition of every
                               location its callee writes, also through pointer arguments). A value
                               from before the function or the step: every write to the same location
                               anywhere in the controller's call graph (flow-insensitive, so a value
                               stored in one step and read in the next is followed too) plus the
                               value from outside. `&x` is a location, not a read of x
              call             a defined callee: its return expressions, with the callee's
                               parameters bound to the resolved arguments (calling context);
                               no definition: kept as a call over the resolved arguments
              member access    the FIELD_DECLs clang resolved for each step (ast_util.member_path)
              parameter        the calling context; at the controller: every input parameter is
                               the root of input paths, output parameters are sources of their own
              global / static  a source of its own: `state` (written by the controller or its
                               callees) or `parameter` (only read)
  candidates a path under an input parameter whose leaf type has a finite domain (enum, bool),
            identified by (parameter, FIELD_DECL path). A whole struct passed
            to a function without a definition (e.g. memcmp(&sp->mode, &prev, n)) reads the leaves
            that overlap the bytes [0, n) it is given, n from the size argument (clang layout).
            Paths from other sources (PID objects, statics, output parameters) are never
            candidates, whatever their type.

The domain order is derived from the code: by parameter position, then enum leaves before bool
leaves, each by byte offset.
"""
from __future__ import annotations

import argparse
import signal
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import clang.cindex as ci

from ha_extract.ast_util import binary_op, children, strip, unary_op
from ha_extract.cdg import FunctionGraphs, UnsupportedConstruct, function_definitions
from ha_extract.parse import parse_file

K = ci.CursorKind
MAX_DEPTH = 12
MAX_CONTEXTS = 8
ASSIGN_OPS = ("+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=")


# ---------------------------------------------------------------- trees
# ("const", text)                                   literal, enum constant, sizeof
# ("input", path, type, access, witness, param)     a path under input parameter number `param`
# ("src", kind, text, decl, type, path)             other source: state | parameter | output:<p> | local | unknown
# ("call", name, args, cursor, contents)            call without a definition; contents: values stored
#                                                   in the memory its pointer arguments point to
# ("bin", op, a, b) | ("un", op, a) | ("ite", c, a, b)
# ("phi", values, controls)                         several reaching definitions / returns
# ("opaque", text, kids)                            anything else


def _kids(t) -> tuple:
    k = t[0]
    if k == "bin":
        return (t[2], t[3])
    if k == "un":
        return (t[2],)
    if k == "ite":
        return tuple(t[1:])
    if k == "call":
        return tuple(t[2]) + tuple(t[4] if len(t) > 4 else ())
    if k == "phi":
        return tuple(t[1]) + tuple(t[2])
    if k == "opaque":
        return tuple(t[2])
    return ()


def walk(t):
    """Every node of a tree once (trees share subtrees: values followed through memory)."""
    seen, stack = set(), [t]
    while stack:
        x = stack.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        yield x
        stack.extend(reversed(_kids(x)))


def short_text(t, budget: int = 6) -> str:
    """text() cut at `budget` levels: a cheap signature for calling contexts."""
    if budget <= 0:
        return "…"
    k = t[0]
    if k in ("const", "input", "src"):
        return text(t)
    return f"{k}{t[1] if k in ('bin', 'un', 'call') else ''}(" + \
        ",".join(short_text(x, budget - 1) for x in _kids(t)[:8]) + ")"


def text(t) -> str:
    k = t[0]
    if k == "const":
        return t[1]
    if k == "input":
        return f"<in>{t[3]}"
    if k == "src":
        return f"<{t[1]}>{t[2]}"
    if k == "call":
        return f"{t[1]}({', '.join(text(a) for a in t[2])})"
    if k == "bin":
        return f"({text(t[2])} {t[1]} {text(t[3])})"
    if k == "un":
        return f"{t[1]}{text(t[2])}"
    if k == "ite":
        return f"({text(t[1])} ? {text(t[2])} : {text(t[3])})"
    if k == "phi":
        return f"phi({', '.join(text(v) for v in t[1])} | {', '.join(text(c) for c in t[2])})"
    return f"<{t[1]}>"


def _finite(t: ci.Type) -> str | None:
    t = t.get_canonical()
    if t.kind == ci.TypeKind.BOOL:
        return "bool"
    if t.kind == ci.TypeKind.ENUM:
        return "enum"
    return None


def _enum_values(t: ci.Type) -> list[str]:
    decl = t.get_canonical().get_declaration()
    return [c.spelling for c in decl.get_children() if c.kind == K.ENUM_CONSTANT_DECL]


@dataclass
class Leaf:
    path: tuple            # FIELD_DECL USRs under the input parameter
    access: str            # C access text relative to the input (from the declarations)
    type: ci.Type
    offset: int            # bytes from the start of the input object


def leaves(t: ci.Type, path: tuple = (), access: str = "", offset: int = 0) -> list[Leaf]:
    """Scalar leaves of a struct type, by declaration, with their byte offsets."""
    t = t.get_canonical()
    if t.kind != ci.TypeKind.RECORD:
        return [Leaf(path, access, t, offset)]
    out = []
    for f in t.get_declaration().get_children():
        if f.kind != K.FIELD_DECL:
            continue
        off = offset + max(f.get_field_offsetof(), 0) // 8
        anon = not f.spelling or "(anonymous" in f.spelling or f.is_anonymous()
        sub_path = path if anon else path + (f.get_usr(),)
        sub_access = access if anon else (f"{access}.{f.spelling}" if access else f.spelling)
        out += leaves(f.type, sub_path, sub_access, off)
    return out


def _member_chain(e: ci.Cursor) -> tuple[ci.Cursor, list[ci.Cursor]] | None:
    e = strip(e)
    decls = []
    while e.kind == K.MEMBER_REF_EXPR and children(e):
        d = e.referenced
        if d is None or d.kind != K.FIELD_DECL:
            return None
        decls.append(d)
        e = strip(children(e)[0])
    if not decls:
        return None
    return e, list(reversed(decls))


def _named(decls: list[ci.Cursor]) -> list[ci.Cursor]:
    return [d for d in decls if d.spelling and "(anonymous" not in d.spelling and not d.is_anonymous()]


def _is_local(d: ci.Cursor) -> bool:
    return d.kind == K.VAR_DECL and d.semantic_parent is not None \
        and d.semantic_parent.kind == K.FUNCTION_DECL and d.storage_class != ci.StorageClass.STATIC


def lvalue_key(e: ci.Cursor) -> tuple | None:
    """Memory location an lvalue / read denotes: ("m", root USR, FIELD_DECL path, through a
    pointer). Roots are globals, statics and parameters; locals are handled as variables."""
    e = strip(e)
    path, deref = [], False
    while True:
        if e.kind == K.MEMBER_REF_EXPR and children(e):
            d = e.referenced
            if d is None or d.kind != K.FIELD_DECL:
                return None
            base = strip(children(e)[0])
            if d.spelling and "(anonymous" not in d.spelling and not d.is_anonymous():
                path.append(d.get_usr())
            if base.type.get_canonical().kind == ci.TypeKind.POINTER:
                deref = True
            e = base
        elif e.kind == K.ARRAY_SUBSCRIPT_EXPR and children(e):
            path.append("[]")
            if strip(children(e)[0]).type.get_canonical().kind == ci.TypeKind.POINTER:
                deref = True
            e = strip(children(e)[0])
        elif unary_op(e) == "*" and children(e):
            deref = True
            e = strip(children(e)[0])
        elif e.kind == K.CSTYLE_CAST_EXPR and children(e):
            e = strip(children(e)[-1])
        else:
            break
    if e.kind != K.DECL_REF_EXPR or e.referenced is None or e.referenced.kind not in (K.VAR_DECL, K.PARM_DECL):
        return None
    if _is_local(e.referenced):
        return None
    return ("m", e.referenced.get_usr(), tuple(reversed(path)), deref)


def overlaps(var, key) -> bool:
    """Can definition key `var` (a location or a wildcard "mw" root) affect a read of `key`?"""
    if not isinstance(var, tuple):
        return False
    if var[0] == "mw":
        return var[1] == key[1]
    if var[0] != "m" or var[1] != key[1] or var[3] != key[3]:
        return False
    a, b = var[2], key[2]
    return a[:len(b)] == b or b[:len(a)] == a


def _where(c: ci.Cursor) -> str:
    f = c.location.file
    return f"{Path(f.name).name if f else '?'}:L{c.location.line}"


def _prefix(t, trail: tuple):
    """`t` with `trail` put in front of the witness of every input path in it."""
    if not trail:
        return t
    k = t[0]
    if k == "input":
        return t[:4] + (trail + t[4],) + t[5:]
    if k == "bin":
        return (k, t[1], _prefix(t[2], trail), _prefix(t[3], trail))
    if k == "un":
        return (k, t[1], _prefix(t[2], trail))
    if k == "ite":
        return (k,) + tuple(_prefix(x, trail) for x in t[1:])
    if k == "call":
        return (k, t[1], tuple(_prefix(x, trail) for x in t[2]), t[3],
                tuple(_prefix(x, trail) for x in (t[4] if len(t) > 4 else ())))
    if k == "phi":
        return (k, tuple(_prefix(x, trail) for x in t[1]), tuple(_prefix(x, trail) for x in t[2]))
    if k == "opaque":
        return (k, t[1], [_prefix(x, trail) for x in t[2]])
    return t


# ---------------------------------------------------------------- per-function facts
class _Fn:
    """CFG, reaching definitions and returns of one function."""

    def __init__(self, fn: ci.Cursor, disc: "Discovery"):
        self.fn = fn
        self.disc = disc
        self.g = FunctionGraphs(fn)
        self.nodes = list(self.g.cfg.nodes)
        self.nodes_by_id = {n.id: n for n in self.nodes}
        # node -> [(var, rhs cursor | None, path | None, kind)]; var: local USR, a memory location
        # ("m", ...) or a wildcard ("mw", root) for a call that may write anything under root;
        # kind: assign | unknown | call | entry (value from before the function)
        self.defs: dict = {}
        for n in self.nodes:
            self.defs[n] = self._defs(n)
        mem = {v for ds in self.defs.values() for v, _, _, _ in ds if isinstance(v, tuple)}
        self.mem_written = mem
        self.defs[self.g.entry] = [(v, None, None, "entry") for v in sorted(mem, key=repr)]
        self.rd_in = self._reaching()
        self.returns = [n for n in self.nodes if n.kind == "return"]

    @staticmethod
    def _local(c: ci.Cursor) -> ci.Cursor | None:
        if c.kind == K.DECL_REF_EXPR and c.referenced is not None and c.referenced.kind == K.VAR_DECL:
            d = c.referenced
            if d.semantic_parent is not None and d.semantic_parent.kind == K.FUNCTION_DECL \
                    and d.storage_class != ci.StorageClass.STATIC:
                return d
        return None

    def _defs(self, n) -> list:
        if n.kind in ("entry", "exit"):
            return []
        root = n.cond if n.is_predicate else n.cursor
        if root is None:
            return []
        out = []
        for c in root.walk_preorder():
            if c.kind == K.VAR_DECL and c.semantic_parent is not None \
                    and c.semantic_parent.kind == K.FUNCTION_DECL and c.storage_class != ci.StorageClass.STATIC:
                init = [k for k in children(c) if k.kind.is_expression()]
                if init:
                    out.append((c.get_usr(), init[-1], None, "assign"))
            op = binary_op(c)
            if op == "=" or op in ASSIGN_OPS:
                lhs, rhs = children(c)
                s = strip(lhs)
                d = self._local(s)
                if d is not None:
                    out.append((d.get_usr(), rhs if op == "=" else None, None, "assign"))
                else:
                    mc = _member_chain(s)
                    d = self._local(mc[0]) if mc is not None else None
                    if d is not None:                     # v.f = ... on a local struct
                        out.append((d.get_usr(), rhs if op == "=" else None,
                                    tuple(x.get_usr() for x in _named(mc[1])), "assign"))
                    else:
                        key = lvalue_key(s)               # memory: global, static, through a pointer
                        if key is not None:
                            out.append((key, rhs, None, "assign" if op == "=" else "update"))
            if unary_op(c) in ("++", "--"):
                s = strip(children(c)[0])
                d = self._local(s)
                if d is not None:
                    out.append((d.get_usr(), None, None, "unknown"))
                elif lvalue_key(s) is not None:
                    out.append((lvalue_key(s), None, None, "update"))
            if unary_op(c) == "&":                        # address escapes: may be written
                d = self._local(strip(children(c)[0]))
                if d is not None:
                    out.append((d.get_usr(), None, (), "unknown"))
            if c.kind == K.CALL_EXPR:                      # the callee may write these roots
                for r in sorted(self.disc.call_writes(c)):
                    out.append((("mw", r), None, None, "call"))
        return out

    def _reaching(self) -> dict:
        gen = {n: {(v, n.id, i) for i, (v, _, _, _) in enumerate(self.defs[n])} for n in self.nodes}

        def kills(v, p, kind):
            if isinstance(v, tuple):
                return v[0] == "m" and kind == "assign" and "[]" not in v[2]
            return p is None
        kill_vars = {n: {v for v, rhs, p, kind in self.defs[n] if kills(v, p, kind)} for n in self.nodes}
        rd_in = {n: set() for n in self.nodes}
        rd_out = {n: set(gen[n]) for n in self.nodes}
        changed = True
        while changed:
            changed = False
            for n in self.nodes:
                new_in = set().union(*(rd_out[p] for p in self.g.cfg.predecessors(n))) \
                    if any(True for _ in self.g.cfg.predecessors(n)) else set()
                if new_in != rd_in[n]:
                    rd_in[n] = new_in
                out = gen[n] | {d for d in new_in if d[0] not in kill_vars[n]}
                if out != rd_out[n]:
                    rd_out[n] = out
                    changed = True
        return rd_in

    def node_of(self, c: ci.Cursor):
        """The CFG node whose statement / condition contains cursor `c`."""
        off = c.extent.start.offset
        best = None
        for n in self.nodes:
            root = n.cond if n.is_predicate else n.cursor
            if root is None or n.kind in ("entry", "exit"):
                continue
            if root.extent.start.file and c.extent.start.file and \
                    root.extent.start.file.name != c.extent.start.file.name:
                continue
            if root.extent.start.offset <= off < root.extent.end.offset:
                if best is None or (root.extent.end.offset - root.extent.start.offset) < \
                        (best[1].extent.end.offset - best[1].extent.start.offset):
                    best = (n, root)
        return best[0] if best else None


# ---------------------------------------------------------------- the analysis
@dataclass
class Candidate:
    param: int                              # position of the input parameter
    name: str                               # its name (display)
    leaf: Leaf
    kind: str                               # enum | bool
    values: list[str]
    witnesses: list[str] = field(default_factory=list)

    @property
    def key(self) -> tuple:
        return (self.param, self.leaf.path)

    @property
    def c_path(self) -> str:
        return f"{self.name}->{self.leaf.access}" if self.leaf.access else self.name


class Discovery:
    def __init__(self, controller: ci.Cursor, index=None):
        self.controller = controller
        self.params = list(controller.get_arguments())
        if index is None:
            from ha_extract.project import ProjectIndex
            index = ProjectIndex(controller.translation_unit)
        self.index = index
        self.fns: dict[str, _Fn | None] = {}
        self.inputs = [i for i, p in enumerate(self.params) if self._is_input(p)]
        self.ctx0 = {}
        for i, p in enumerate(self.params):
            if i in self.inputs:
                self.ctx0[p.get_usr()] = ("input", (), p.type, "", (), i)
            else:
                self.ctx0[p.get_usr()] = ("src", f"output:{p.spelling}", p.spelling, p, p.type, ())
        self.written = self._written_globals()
        self.conditions: dict[tuple, list] = defaultdict(list)   # cond position -> trees (contexts)
        self.branch_at: dict[tuple, str] = {}
        self.unresolved: list[str] = []
        self.copies: set[tuple] = set()          # (global / static USR, (param, path)) for X = sp->...
        self._writes_memo: dict = {}
        self.mem_writes: list[tuple] = []        # (canonical location, rhs | tree, fi, node, ctx, where)
        self._incoming_memo: dict = {}
        self._visiting: set = set()
        self.follow_memory = False
        self._run(collect=True)                  # pass 1: contexts and every write to memory
        self.follow_memory = True
        self.conditions.clear()
        self.branch_at.clear()
        self.unresolved.clear()
        self.copies.clear()
        self._run(collect=False)                 # pass 2: conditions, following memory

    # ---- which parameters are inputs
    def _is_input(self, p: ci.Cursor) -> bool:
        """By value, pointer to const, or a pointer nothing writes through (in the controller or
        a callee it is passed to; a callee without a definition writes through a non-const
        pointer parameter, by its prototype)."""
        t = p.type.get_canonical()
        if t.kind != ci.TypeKind.POINTER or t.get_pointee().is_const_qualified():
            return True
        return not self._written_through(self.controller, p, set())

    @staticmethod
    def _rooted_at(e: ci.Cursor, p: ci.Cursor) -> bool:
        e = strip(e)
        while True:
            if e.kind in (K.MEMBER_REF_EXPR, K.ARRAY_SUBSCRIPT_EXPR, K.CSTYLE_CAST_EXPR) and children(e):
                e = strip(children(e)[0] if e.kind != K.CSTYLE_CAST_EXPR else children(e)[-1])
            elif unary_op(e) in ("&", "*") and children(e):
                e = strip(children(e)[0])
            else:
                break
        return e.kind == K.DECL_REF_EXPR and e.referenced is not None and e.referenced.get_usr() == p.get_usr()

    def _written_through(self, fn: ci.Cursor, p: ci.Cursor, seen: set) -> bool:
        key = (fn.get_usr(), p.get_usr())
        if key in seen:
            return False
        seen.add(key)
        for c in fn.walk_preorder():
            op = binary_op(c)
            if (op == "=" or op in ASSIGN_OPS or unary_op(c) in ("++", "--")) and children(c):
                lv = strip(children(c)[0])
                if lv.kind != K.DECL_REF_EXPR and self._rooted_at(lv, p):
                    return True
            if c.kind != K.CALL_EXPR:
                continue
            d = self.definition(c)
            decl = d if d is not None else c.referenced
            qs = [q for q in decl.get_children() if q.kind == K.PARM_DECL] if decl is not None else []
            for j, a in enumerate(c.get_arguments()):
                if not self._rooted_at(a, p) or j >= len(qs):
                    continue
                qt = qs[j].type.get_canonical()
                if qt.kind != ci.TypeKind.POINTER or qt.get_pointee().is_const_qualified():
                    continue
                if d is None or self._written_through(d, qs[j], seen):
                    return True
        return False

    # ---- functions
    def fninfo(self, fn: ci.Cursor) -> _Fn | None:
        u = fn.get_usr()
        if u not in self.fns:
            try:
                self.fns[u] = _Fn(fn, self)
            except (UnsupportedConstruct, ValueError, StopIteration):
                self.fns[u] = None
        return self.fns[u]

    def definition(self, call: ci.Cursor) -> ci.Cursor | None:
        try:
            return self.index.definition(call)
        except Exception:
            return None

    def _closure(self) -> list[ci.Cursor]:
        out, seen, todo = [], {self.controller.get_usr()}, [self.controller]
        while todo:
            f = todo.pop(0)
            out.append(f)
            for k in f.walk_preorder():
                if k.kind == K.CALL_EXPR:
                    d = self.definition(k)
                    if d is not None and d.get_usr() not in seen:
                        seen.add(d.get_usr())
                        todo.append(d)
        return out

    def _written_globals(self) -> set[str]:
        """Globals / statics the controller or its callees write (-> state, else parameter)."""
        out = set()
        for f in self._closure():
            for c in f.walk_preorder():
                op = binary_op(c)
                lv = None
                if op == "=" or op in ASSIGN_OPS:
                    lv = children(c)[0]
                elif unary_op(c) in ("++", "--"):
                    lv = children(c)[0]
                elif c.kind == K.CALL_EXPR:
                    for a in c.get_arguments():
                        if unary_op(strip(a)) == "&":
                            lv = children(strip(a))[0]
                            out |= self._root_globals(lv)
                    lv = None
                if lv is not None:
                    out |= self._root_globals(lv)
        return out

    @staticmethod
    def _root_globals(lv: ci.Cursor) -> set[str]:
        e = strip(lv)
        while True:
            if e.kind == K.MEMBER_REF_EXPR and children(e):
                e = strip(children(e)[0])
            elif e.kind == K.ARRAY_SUBSCRIPT_EXPR and children(e):
                e = strip(children(e)[0])
            elif unary_op(e) in ("&", "*") and children(e):
                e = strip(children(e)[0])
            else:
                break
        if e.kind == K.DECL_REF_EXPR and e.referenced is not None and e.referenced.kind == K.VAR_DECL:
            d = e.referenced
            if d.semantic_parent.kind == K.TRANSLATION_UNIT or d.storage_class == ci.StorageClass.STATIC:
                return {d.get_usr()}
        return set()

    def _globals_written_from(self, fn: ci.Cursor) -> set[str]:
        u = fn.get_usr()
        if u not in self._writes_memo:
            self._writes_memo[u] = set()                       # (recursion)
            out = set()
            for c in fn.walk_preorder():
                op = binary_op(c)
                if (op == "=" or op in ASSIGN_OPS or unary_op(c) in ("++", "--")) and children(c):
                    out |= self._root_globals(children(c)[0])
                elif c.kind == K.CALL_EXPR:
                    d = self.definition(c)
                    if d is not None:
                        out |= self._globals_written_from(d)
            self._writes_memo[u] = out
        return self._writes_memo[u]

    def call_writes(self, call: ci.Cursor) -> set[str]:
        """Roots (globals, statics, parameters of the caller) a call may write: the globals its
        callee writes, and what its non-const pointer arguments point to (by the callee's body, or
        by the prototype for a function without a definition)."""
        d = self.definition(call)
        out = set(self._globals_written_from(d)) if d is not None else set()
        decl = d if d is not None else call.referenced
        qs = [q for q in decl.get_children() if q.kind == K.PARM_DECL] if decl is not None else []
        for j, a in enumerate(call.get_arguments()):
            if j >= len(qs):
                break
            qt = qs[j].type.get_canonical()
            if qt.kind != ci.TypeKind.POINTER or qt.get_pointee().is_const_qualified():
                continue
            x = strip(a)
            while unary_op(x) == "&" and children(x):
                x = strip(children(x)[0])
            key = lvalue_key(x)
            if key is not None and (d is None or self._written_through(d, qs[j], set())):
                out.add(key[1])
        return out

    @staticmethod
    def canon(t) -> tuple | None:
        """Location a resolved address / lvalue tree denotes, across functions."""
        while t[0] == "un" and t[1] in ("&", "*"):
            t = t[2]
        if t[0] == "src" and len(t) > 5 and t[3] is not None:
            if t[3].kind == K.VAR_DECL and not _is_local(t[3]):
                return ("g", t[3].get_usr(), t[5])
            if t[3].kind == K.PARM_DECL and t[1].startswith("output:"):
                return ("p", t[3].get_usr(), t[5])
        return None

    # ---- resolution
    def resolve(self, e: ci.Cursor, fi: _Fn, node, ctx: dict, trail: tuple = (), depth: int = 0,
                addr: bool = False):
        """addr: `e` is the operand of & (a location: no memory read at the top)."""
        if depth > MAX_DEPTH:
            return ("src", "unknown", "depth", None, None, ())
        e = strip(e)
        k = e.kind
        if k in (K.INTEGER_LITERAL, K.FLOATING_LITERAL, K.CHARACTER_LITERAL, K.STRING_LITERAL,
                 K.CXX_BOOL_LITERAL_EXPR):
            return ("const", " ".join(t.spelling for t in e.get_tokens()) or e.spelling)
        if k == K.CXX_UNARY_EXPR or (k == K.UNEXPOSED_EXPR and
                                      [t.spelling for t in e.get_tokens()][:1] == ["sizeof"]):
            return ("const", " ".join(t.spelling for t in e.get_tokens()))
        if k == K.DECL_REF_EXPR and e.referenced is not None:
            d = e.referenced
            if d.kind == K.ENUM_CONSTANT_DECL:
                return ("const", d.spelling)
            if d.kind == K.PARM_DECL:
                v = ctx.get(d.get_usr(), ("src", "unknown", d.spelling, d, d.type, ()))
                key = ("m", d.get_usr(), (), False)            # a parameter assigned in the function
                if not addr and self.follow_memory and fi is not None and \
                        any(overlaps(w, key) for w in fi.mem_written):
                    return self._mem_value(key, v, None, fi, node, ctx, trail, depth)
                return v
            if d.kind == K.VAR_DECL:
                if d.semantic_parent.kind == K.TRANSLATION_UNIT or d.storage_class == ci.StorageClass.STATIC:
                    kind = "state" if d.get_usr() in self.written else "parameter"
                    v = ("src", kind, d.spelling, d, d.type, ())
                    if addr or not self.follow_memory:
                        return v
                    return self._mem_value(("m", d.get_usr(), (), False), v, self.canon(v),
                                           fi, node, ctx, trail, depth)
                return self._local_value(d, None, fi, node, ctx, trail, depth)
            if d.kind == K.FUNCTION_DECL:
                return ("const", d.spelling)
        if k == K.MEMBER_REF_EXPR:
            mc = _member_chain(e)
            if mc is not None:
                base, decls = mc
                named = _named(decls)
                path = tuple(x.get_usr() for x in named)
                acc = ".".join(x.spelling for x in named)
                b = strip(base)
                while unary_op(b) in ("&", "*") and children(b):
                    b = strip(children(b)[0])
                if b.kind == K.DECL_REF_EXPR and fi is not None and fi._local(b) is not None:
                    bt = self._local_value(b.referenced, path, fi, node, ctx, trail, depth)
                else:
                    bt = self.resolve(b, fi, node, ctx, trail, depth + 1, addr=True)
                v = self._extend(bt, path, acc, e, trail)
                if addr or not self.follow_memory or v[0] != "src" or v[3] is None:
                    return v                                   # inputs are never written
                key = lvalue_key(e)
                return self._mem_value(key, v, self.canon(v), fi, node, ctx, trail, depth) \
                    if key is not None else v
        if k == K.CALL_EXPR:
            return self._call(e, fi, node, ctx, trail, depth)
        if k == K.CONDITIONAL_OPERATOR:
            c, a, b = children(e)
            return ("ite", self.resolve(c, fi, node, ctx, trail, depth + 1),
                    self.resolve(a, fi, node, ctx, trail, depth + 1),
                    self.resolve(b, fi, node, ctx, trail, depth + 1))
        op = binary_op(e)
        if op is not None and len(children(e)) == 2:
            a, b = children(e)
            return ("bin", op, self.resolve(a, fi, node, ctx, trail, depth + 1),
                    self.resolve(b, fi, node, ctx, trail, depth + 1))
        op = unary_op(e)
        if op is not None and children(e):
            return ("un", op, self.resolve(children(e)[0], fi, node, ctx, trail, depth + 1, addr=(op == "&")))
        if k == K.CSTYLE_CAST_EXPR and children(e):
            return self.resolve(children(e)[-1], fi, node, ctx, trail, depth + 1, addr)
        kids = [x for x in children(e) if x.kind.is_expression()]
        return ("opaque", " ".join(t.spelling for t in e.get_tokens())[:60],
                [self.resolve(x, fi, node, ctx, trail, depth + 1) for x in kids])

    def _extend(self, bt, path, acc, e, trail):
        while bt[0] == "un" and bt[1] in ("&", "*"):          # p->f with p = &x  ->  x.f
            bt = bt[2]
        if bt[0] == "input":
            a = f"{bt[3]}.{acc}" if bt[3] else acc
            return ("input", bt[1] + path, e.type, a, trail + (f"{_where(e)} {a}",), bt[5])
        if bt[0] == "src":
            return ("src", bt[1], f"{bt[2]}.{acc}", bt[3], e.type, (bt[5] if len(bt) > 5 else ()) + path)
        if bt[0] == "phi":
            return ("phi", tuple(self._extend(v, path, acc, e, trail) for v in bt[1]), bt[2])
        return ("src", "unknown", acc, None, e.type, path)

    def _local_value(self, d: ci.Cursor, path, fi: _Fn | None, node, ctx, trail, depth):
        """Value of local `d` (or its member `path`) at `node`: its reaching definitions."""
        if fi is None or node is None:
            return ("src", "local", d.spelling, d, d.type, ())
        u = d.get_usr()
        reaching = [(fi.nodes_by_id[nid], i) for v, nid, i in fi.rd_in.get(node, ()) if v == u]
        vals = []
        for dn, i in sorted(reaching, key=lambda x: (x[0].offset, x[1])):
            _, rhs, dpath, _kind = fi.defs[dn][i]
            if dpath is not None and path is not None and dpath and dpath != path[:len(dpath)]:
                continue                                      # a different member of the struct
            if rhs is None:
                vals.append(("src", "local", f"{d.spelling} (written at {_where(dn.cursor)})", d, d.type, ()))
                continue
            step = f"{_where(dn.cursor)} {d.spelling} := {' '.join(t.spelling for t in rhs.get_tokens())[:50]}"
            v = self.resolve(rhs, fi, dn, ctx, trail + (step,), depth + 1)
            if dpath and path is not None:                    # v.f = rhs; reading v.f(...)
                rest = path[len(dpath):]
                v = v if not rest else ("src", "unknown", d.spelling, d, d.type, ())
            vals.append(v)
        if not vals:
            return ("src", "local", f"{d.spelling} (no definition)", d, d.type, ())
        if len(vals) == 1:
            return vals[0]
        controls = []
        for dn, _ in reaching:
            for p, _lab in fi.g.dependences(dn):
                if p.is_predicate and p.cond is not None:
                    controls.append(self.resolve(p.cond, fi, p, ctx, trail, depth + 1))
        self.unresolved.append(f"{_where(node.cursor)}: {d.spelling} has {len(vals)} reaching definitions")
        return ("phi", tuple(vals), tuple(controls))

    def _mem_value(self, key, fallback, canon, fi: _Fn | None, node, ctx, trail, depth):
        """Value of memory location `key` read at `node`: its reaching definitions in the function;
        a value from before the function (or a call that may write it) brings in every write to
        the location in the call graph and the value from outside (`fallback`)."""
        if fi is None or node is None:
            return self._incoming(canon, fallback, trail, depth)
        reaching = [(fi.nodes_by_id[nid], i) for v, nid, i in fi.rd_in.get(node, ()) if overlaps(v, key)]
        if not reaching:
            return self._incoming(canon, fallback, trail, depth)
        vals, controls, outside = [], [], False
        for dn, i in sorted(reaching, key=lambda x: (x[0].offset, x[1])):
            var, rhs, _, kind = fi.defs[dn][i]
            if kind in ("entry", "call") or rhs is None:
                outside = True
                continue
            if var[0] == "m" and len(var[2]) < len(key[2]):   # whole struct assigned, a member read
                outside = True                                   # (kept conservative)
            step = f"{_where(dn.cursor)} {fallback[2]} := {' '.join(t.spelling for t in rhs.get_tokens())[:50]}"
            vals.append(self.resolve(rhs, fi, dn, ctx, trail + (step,), depth + 1))
            for p, _lab in fi.g.dependences(dn):
                if p.is_predicate and p.cond is not None:
                    controls.append(self.resolve(p.cond, fi, p, ctx, trail, depth + 1))
        if outside:
            inc = self._incoming(canon, fallback, trail, depth)
            vals += list(inc[1]) if inc[0] == "phi" else [inc]
        if len(vals) == 1:
            return vals[0]
        if node.cursor is not None:
            self.unresolved.append(f"{_where(node.cursor)}: {fallback[2]} has {len(vals)} possible values")
        return ("phi", tuple(vals), tuple(controls))

    def _incoming(self, canon, fallback, trail, depth):
        """The value of a location from outside the current function: as it was before (fallback)
        or as written anywhere in the controller's call graph (this or an earlier step)."""
        if canon is None:
            return fallback
        if canon not in self._incoming_memo:
            if canon in self._visiting or depth > MAX_DEPTH:
                return fallback
            self._visiting.add(canon)
            vals = []
            for wc, rhs, wfi, wnode, wctx, where in self.mem_writes:
                if wc[0] != canon[0] or wc[1] != canon[1]:
                    continue
                a, b = wc[2], canon[2]
                if a[:len(b)] != b and b[:len(a)] != a:
                    continue
                if isinstance(rhs, tuple):                     # written by a call without a body
                    vals.append(rhs)
                elif rhs is not None:
                    step = f"{where} := {' '.join(t.spelling for t in rhs.get_tokens())[:50]}"
                    vals.append(self.resolve(rhs, wfi, wnode, wctx, (step,), depth + 1))
            self._visiting.discard(canon)
            self._incoming_memo[canon] = tuple(vals)
        vals = [_prefix(v, trail) for v in self._incoming_memo[canon]]
        if not vals:
            return fallback
        return ("phi", (fallback, *vals), ())

    def _call(self, e, fi, node, ctx, trail, depth):
        args = list(e.get_arguments())
        dfn = self.definition(e)
        if dfn is None:
            rargs = tuple(self.resolve(a, fi, node, ctx, trail, depth + 1) for a in args)
            contents = []
            if self.follow_memory:                             # what the pointed-to memory holds
                for t in rargs:
                    c = self.canon(t) if t[0] == "un" and t[1] == "&" else None
                    if c is not None:
                        inc = self._incoming(c, t[2], trail, depth + 1)
                        contents += list(inc[1][1:]) if inc[0] == "phi" else []
            return ("call", e.spelling, rargs, e, tuple(contents))
        cfi = self.fninfo(dfn)
        params = [p for p in dfn.get_children() if p.kind == K.PARM_DECL]
        ctx2 = {}
        for p, a in zip(params, args):
            ctx2[p.get_usr()] = self.resolve(a, fi, node, ctx, trail + (f"{_where(e)} arg {p.spelling} of {dfn.spelling}()",),
                                             depth + 1)
        if cfi is None or not cfi.returns:
            return ("call", dfn.spelling, tuple(ctx2.get(p.get_usr()) for p in params), e, ())
        vals = []
        step = f"return of {dfn.spelling}()"
        for rn in cfi.returns:
            kids = children(rn.cursor)
            if kids:
                vals.append(self.resolve(kids[0], cfi, rn, ctx2, trail + (step,), depth + 1))
        if len(vals) == 1:
            return vals[0]
        controls = []
        for rn in cfi.returns:
            for p, _lab in cfi.g.dependences(rn):
                if p.is_predicate and p.cond is not None:
                    controls.append(self.resolve(p.cond, cfi, p, ctx2, trail, depth + 1))
        return ("phi", tuple(vals), tuple(controls))

    # ---- driver: every branch of every function, in every calling context
    def _run(self, collect: bool) -> None:
        todo = [(self.controller, self.ctx0)]
        seen: dict[str, set] = defaultdict(set)
        seen[self.controller.get_usr()].add("root")
        while todo:
            fn, ctx = todo.pop(0)
            fi = self.fninfo(fn)
            if fi is None:
                continue
            for n in sorted(fi.nodes, key=lambda n: n.offset):
                if n.is_predicate and n.cond is not None:
                    sc = strip(n.cond)
                    key = (sc.location.file.name if sc.location.file else "", sc.extent.start.offset)
                    t = self.resolve(n.cond, fi, n, ctx, (f"branch {_where(n.cond)}",))
                    self.conditions[key].append(t)
                    self.branch_at[key] = _where(n.cond)
                root = n.cond if n.is_predicate else n.cursor
                if root is None or n.kind in ("entry", "exit"):
                    continue
                if collect:
                    self._collect_writes(fi, n, ctx)
                for c in root.walk_preorder():
                    if binary_op(c) == "=" and not collect:   # X = <input path>: copies of the input
                        lhs, rhs = children(c)
                        xs = self._root_globals(lhs)
                        if xs and strip(lhs).kind == K.DECL_REF_EXPR:
                            v = self.resolve(rhs, fi, n, ctx)
                            if v[0] == "input":
                                self.copies |= {(x, (v[5], v[1])) for x in xs}
                    if c.kind != K.CALL_EXPR:
                        continue
                    d = self.definition(c)
                    if d is None:
                        continue
                    params = [p for p in d.get_children() if p.kind == K.PARM_DECL]
                    ctx2 = {p.get_usr(): self.resolve(a, fi, n, ctx, (f"{_where(c)} arg {p.spelling} of {d.spelling}()",))
                            for p, a in zip(params, c.get_arguments())}
                    sig = repr(sorted((k, short_text(v)) for k, v in ctx2.items()))
                    if sig not in seen[d.get_usr()] and len(seen[d.get_usr()]) < MAX_CONTEXTS:
                        seen[d.get_usr()].add(sig)
                        todo.append((d, ctx2))

    def _collect_writes(self, fi: _Fn, n, ctx) -> None:
        """Pass 1: every write to memory at node n, with its location across functions."""
        for var, rhs, _, kind in fi.defs.get(n, ()):
            if not isinstance(var, tuple) or var[0] != "m" or kind == "entry":
                continue
            lhs = self._lhs_at(n, var)
            if lhs is None:
                continue
            c = self.canon(self.resolve(lhs, fi, n, ctx, addr=True))
            if c is not None:
                self.mem_writes.append((c, rhs, fi, n, ctx, f"{_where(lhs)} {' '.join(t.spelling for t in lhs.get_tokens())[:40]}"))
        root = n.cond if n.is_predicate else n.cursor
        for c in root.walk_preorder() if root is not None else ():
            if c.kind != K.CALL_EXPR or self.definition(c) is not None:
                continue
            qs = [q for q in c.referenced.get_children() if q.kind == K.PARM_DECL] if c.referenced else []
            args = list(c.get_arguments())
            srcs = tuple(self.resolve(a, fi, n, ctx) for a in args)
            for j, a in enumerate(args):                   # memory a call without a body writes
                if j >= len(qs):
                    break
                qt = qs[j].type.get_canonical()
                if qt.kind != ci.TypeKind.POINTER or qt.get_pointee().is_const_qualified():
                    continue
                dest = self.canon(self.resolve(a, fi, n, ctx, addr=True))
                if dest is not None:
                    self.mem_writes.append((dest, ("call", c.spelling, srcs, c, ()), fi, n, ctx,
                                            f"{_where(c)} {c.spelling}()"))

    @staticmethod
    def _lhs_at(n, var):
        root = n.cond if n.is_predicate else n.cursor
        for c in root.walk_preorder() if root is not None else ():
            op = binary_op(c)
            if (op == "=" or op in ASSIGN_OPS) and children(c) and lvalue_key(children(c)[0]) == var:
                return children(c)[0]
            if unary_op(c) in ("++", "--") and children(c) and lvalue_key(children(c)[0]) == var:
                return children(c)[0]
        return None

    # ---- results
    def input_type(self, i: int) -> ci.Type:
        t = self.params[i].type.get_canonical()
        return t.get_pointee() if t.kind == ci.TypeKind.POINTER else t

    def candidates(self) -> list[Candidate]:
        found: dict[tuple, Candidate] = {}
        all_leaves = {i: {lf.path: lf for lf in leaves(self.input_type(i))} for i in self.inputs}

        def add(i: int, lf: Leaf, witness: str):
            kind = _finite(lf.type)
            if kind is None:
                return
            if (i, lf.path) not in found:
                vals = _enum_values(lf.type) if kind == "enum" else ["false", "true"]
                found[(i, lf.path)] = Candidate(i, self.params[i].spelling, lf, kind, vals)
            if witness not in found[(i, lf.path)].witnesses:
                found[(i, lf.path)].witnesses.append(witness)

        for key, trees in self.conditions.items():
            for t in trees:
                for x in walk(t):
                    if x[0] == "input" and _finite(x[2]) is not None and x[1] in all_leaves[x[5]]:
                        add(x[5], all_leaves[x[5]][x[1]], " <- ".join(x[4]))
                    elif x[0] == "call":                      # whole objects read by a call without a body
                        size = self._size_arg(x)
                        objs = [a[2] if a[0] == "un" and a[1] == "&" else a for a in x[2]]
                        objs += [y for c in (x[4] if len(x) > 4 else ()) for y in walk(c) if y[0] == "input"]
                        for obj in objs:
                            if obj[0] != "input":
                                continue
                            ot = obj[2].get_canonical()
                            if ot.kind == ci.TypeKind.POINTER:
                                ot = ot.get_pointee()
                            if ot.get_canonical().kind != ci.TypeKind.RECORD:
                                continue
                            lvs = all_leaves[obj[5]]
                            base = next((lf.offset for lf in lvs.values() if lf.path[:len(obj[1])] == obj[1]), 0)
                            n = size if size is not None else ot.get_size()
                            for lf in leaves(ot, obj[1], obj[3], base):
                                if lf.offset < base + n and lf.offset + lf.type.get_size() > base:
                                    add(obj[5], lvs.get(lf.path, lf),
                                        f"{' <- '.join(obj[4])} <- bytes [0,{n}) read by {x[1]}()")
        return sorted(found.values(), key=lambda c: (c.param, c.kind != "enum", c.leaf.offset))

    def _size_arg(self, call_tree) -> int | None:
        cur = call_tree[3]
        if cur is None:
            return None
        for a in cur.get_arguments():
            a = strip(a)
            toks = [t.spelling for t in a.get_tokens()]
            if a.kind == K.INTEGER_LITERAL and toks:
                try:
                    return int(toks[0].rstrip("uUlL"), 0)
                except ValueError:
                    pass
            if toks[:1] == ["sizeof"]:
                kids = children(a)
                if kids:
                    return kids[0].type.get_size()
                for c in a.walk_preorder():
                    if c.kind == K.TYPE_REF and c.referenced is not None:
                        return c.referenced.type.get_size()
        return None

    def others(self) -> dict[str, set[str]]:
        """Sources of branch conditions that are not mode candidates, by kind."""
        out: dict[str, set[str]] = defaultdict(set)
        for trees in self.conditions.values():
            for t in trees:
                for x in walk(t):
                    if x[0] == "input" and _finite(x[2]) is None:
                        t2 = x[2].get_canonical()
                        if t2.kind == ci.TypeKind.POINTER:
                            continue                          # the parameter itself, passed on
                        rec = t2.kind == ci.TypeKind.RECORD
                        name = self.params[x[5]].spelling
                        out["input (whole struct)" if rec else "input (not finite)"].add(
                            f"{name}->{x[3]}" if x[3] else name)
                    elif x[0] == "src":
                        out[x[1]].add(x[2])
        return out

    # ---- conditions as mode predicates (shared with the HA guards)
    def trees_at(self, c: ci.Cursor) -> list:
        c = strip(c)
        key = (c.location.file.name if c.location.file else "", c.extent.start.offset)
        return self.conditions.get(key, [])

    def pure_mode(self, t, slots: dict) -> bool:
        """Is `t` a predicate over mode candidates only (==/!= constants, bool leaves, &&, ||, !)?"""
        k = t[0]
        if k == "input":
            return (t[5], t[1]) in slots and _finite(t[2]) == "bool"
        if k == "un" and t[1] == "!":
            return self.pure_mode(t[2], slots)
        if k == "bin" and t[1] in ("&&", "||"):
            return self.pure_mode(t[2], slots) and self.pure_mode(t[3], slots)
        if k == "bin" and t[1] in ("==", "!="):
            a, b = t[2], t[3]
            if a[0] == "const":
                a, b = b, a
            return a[0] == "input" and (a[5], a[1]) in slots and b[0] == "const"
        return False

    def mode_tree(self, c: ci.Cursor, slots: dict):
        """The resolved condition at cursor `c` if it is a mode predicate in every context."""
        trees = self.trees_at(c)
        if not trees or not all(self.pure_mode(t, slots) for t in trees):
            return None
        if len({text(t) for t in trees}) != 1:
            return None
        return trees[0]


    def mode_change_fields(self, c: ci.Cursor, slots: dict) -> list | None:
        """The mode-field keys compared by a mode-change condition (see mode_change), in byte
        order; None if `c` is not one."""
        if self.mode_change(c, slots) is not None:
            return None
        out = []
        for t in self.trees_at(c):
            call = next(x for x in walk(t) if x[0] == "call")
            objs = [a[2] if a[0] == "un" and a[1] == "&" else a for a in call[2]]
            st = next(o for o in objs if o[0] == "input" and o[2].get_canonical().kind == ci.TypeKind.RECORD)
            for l in sorted(leaves(st[2], st[1]), key=lambda l: l.offset):
                if (st[5], l.path) not in out:
                    out.append((st[5], l.path))
        return out

    def mode_change(self, c: ci.Cursor, slots: dict) -> str | None:
        """Is the condition at `c` a comparison of the whole mode-field struct with a copy kept
        from the previous step? Requires, from the code and clang's layout: a call (without a
        definition) given the input struct S and a static / global P of the same type and a size
        n = sizeof(S); the leaves of S tile [0, n) with no padding and are all mode candidates;
        P is assigned from S. Returns the reason it is not, or None if it is."""
        trees = self.trees_at(c)
        if not trees:
            return "condition not resolved"
        for t in trees:
            calls = [x for x in walk(t) if x[0] == "call"]
            if len(calls) != 1:
                return "not a single call"
            call = calls[0]
            objs = [a[2] if a[0] == "un" and a[1] == "&" else a for a in call[2]]
            ins = [o for o in objs if o[0] == "input" and o[2].get_canonical().kind == ci.TypeKind.RECORD]
            prev = [o for o in objs if o[0] == "src" and o[1] == "state" and o[3] is not None]
            if len(ins) != 1 or len(prev) != 1:
                return "arguments are not (input struct, state copy)"
            st, pv = ins[0], prev[0]
            if st[2].get_canonical().get_declaration() != pv[4].get_canonical().get_declaration():
                return "different types"                     # (const-ness aside: the same struct)
            n = self._size_arg(call)
            size = st[2].get_canonical().get_size()
            if n != size:
                return f"compares {n} of {size} bytes"
            lv = sorted(leaves(st[2], st[1]), key=lambda l: l.offset)
            base = lv[0].offset if lv else 0
            pos = base
            for l in lv:
                if l.offset != pos or (st[5], l.path) not in slots:
                    return "padding or bytes outside the mode fields"
                pos += l.type.get_size()
            if pos - base != n:
                return "padding at the end"
            if (pv[3].get_usr(), (st[5], st[1])) not in self.copies:
                return f"{pv[2]} is not assigned from the input struct"
            others = [x for x in walk(t) if x[0] in ("input", "src") and x not in (st, pv)
                      and not any(x is y for y in objs)]
            if any(x[0] == "src" and x[1] != "state" for x in others):
                return "other sources in the condition"
        return None


def to_pred(t, labels: dict, values: dict) -> tuple:
    """Resolved mode condition -> automaton predicate tuple. labels: (param, path) -> field label."""
    k = t[0]
    if k == "input":
        return ("flag", labels[(t[5], t[1])])
    if k == "un":
        return ("!", to_pred(t[2], labels, values))
    if t[1] in ("&&", "||"):
        return (t[1], to_pred(t[2], labels, values), to_pred(t[3], labels, values))
    a, b = t[2], t[3]
    if a[0] == "const":
        a, b = b, a
    f = labels[(a[5], a[1])]
    const = b[1]
    if values[f][0] == "false":                                  # bool leaf compared with a constant
        truth = const not in ("0", "false")
        p = ("flag", f)
        return p if (t[1] == "==") == truth else ("!", p)
    if const.lstrip("-").isdigit():                              # `mode.x == 0` -> enum constant
        const = values[f][int(const)]
    return (t[1], f, const)


def labels_for(cands: list[Candidate]) -> list[str]:
    """Display labels from the declarations: the leaf's name, longer if two leaves share it."""
    names = [[c.name] + [x for x in c.leaf.access.split(".") if x] for c in cands]
    out = []
    for parts in names:
        for n in range(1, len(parts) + 1):
            lab = ".".join(parts[-n:])
            if sum(1 for q in names if ".".join(q[-n:]) == lab) == 1:
                break
        out.append(lab)
    return out


def report(d: Discovery, cands: list[Candidate]) -> str:
    labs = labels_for(cands)
    ins = ", ".join(f"{d.params[i].spelling} ({d.params[i].type.spelling})" for i in d.inputs)
    outs = ", ".join(p.spelling for i, p in enumerate(d.params) if i not in d.inputs) or "-"
    out = [f"== Mode fields of {d.controller.spelling}, discovered from its branches",
           f"   input parameters (not written through): {ins}",
           f"   output parameters: {outs}",
           f"   {len(d.conditions)} branch conditions resolved over the CFGs (reaching definitions, "
           f"calls with their contexts)",
           f"   candidates: input paths with a finite domain (enum, bool) that a branch depends on: {len(cands)}",
           ""]
    for lab, c in zip(labs, cands):
        out.append(f"   {lab:<14} {c.c_path:<28} {c.kind:<5} "
                   f"{{{', '.join(c.values)}}}  offset {c.leaf.offset}")
        for w in c.witnesses[:4]:
            out.append(f"        {w}")
        if len(c.witnesses) > 4:
            out.append(f"        (+{len(c.witnesses) - 4} more branches)")
    out.append("")
    out.append("== Other sources of branch conditions (never mode fields)")
    for kind, names in sorted(d.others().items()):
        shown = sorted(names)
        out.append(f"   {kind:<20} {', '.join(shown[:12])}{' ...' if len(shown) > 12 else ''}")
    if d.unresolved:
        out.append("")
        out.append("== Values with several possible definitions (followed as phi; a branch on one is no mode guard)")
        for u in sorted(set(d.unresolved)):
            out.append(f"   {u}")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("-f", "--function", required=True)
    args = ap.parse_args()
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    r = parse_file(args.file)
    fn = next(c for c in function_definitions(r.tu) if c.spelling == args.function)
    d = Discovery(fn)
    sys.stdout.write(report(d, d.candidates()))


if __name__ == "__main__":
    main()
