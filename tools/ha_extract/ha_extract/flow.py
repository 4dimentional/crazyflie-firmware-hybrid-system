"""Per-location update equations by symbolic execution (SSA form), across files.

One call of the controller function is one discrete step. For a location the
decided branches (mode branches, splitting guards) take their arm and the
function body is executed symbolically:

  - every assignment defines a new version   path@L<line>   (SSA); lines in
    other files are written  path@<file>:L<line>,
  - reads use the current version; a read of persistent memory before any
    write in the step refers to the previous step's value, so that path is
    part of the continuous state X,
  - an if that is not a location decision becomes   path@L<line>? = ite(c, a, b)
    (constant conditions such as an inlined `false` argument are folded),
  - after a decision chain every path written in any of its arms gets the
    alias   path@L<line>φ   so code after the chain refers to a name that is
    the same in every location ("the value provided by this location"),
  - a sub-rate block  if (RATE_DO_EXECUTE(R, tick)) {...}  becomes
    path@L<line>? = ite(tick(R), new, held), so values written at rate R are
    held between ticks (sample-and-hold state); the early-return form
    if (!RATE_DO_EXECUTE(R, tick)) return;  makes the whole step run at rate R.
    Definitions are tagged with their rate,
  - calls to functions that have effects (write globals, statics or memory
    behind pointer parameters) are inlined when their definition is found, in
    this file or another one (project.ProjectIndex): parameters are bound to
    the arguments (`p->f` with p = &x is x.f), locals of the callee are
    substituted into expressions instead of named, the return value replaces
    the call. Pure functions (capAngle, constrain, vnormalize, ...) stay as
    function symbols; calls with no definition are opaque:
    call@L<line> = f(args), with pointer arguments as outputs  x = call@L<line>→x.

Variables are classified by their root: globals/statics and fields reached
through non-const pointer parameters are persistent; const-pointer and
by-value parameters are inputs U; everything else is a local.
  X = persistent paths whose previous value is read (state)
  Y = persistent paths written (outputs, including state updates)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import clang.cindex as ci

from ha_extract.ast_util import (arrow_access, binary_op, children, is_anonymous_member, strip,
                                 unary_op)

K = ci.CursorKind
LOOPS = (K.WHILE_STMT, K.FOR_STMT, K.DO_STMT, K.SWITCH_STMT)
_CMP = ("==", "!=", "<=", ">=")
MAX_DEPTH = 8
_TRUE = {"true", "1", "!false", "!(false)", "(true)"}
_FALSE = {"false", "0", "!true", "!(true)", "(false)"}


def is_assign(op: str | None) -> bool:
    return op is not None and op.endswith("=") and op not in _CMP


@dataclass
class Def:
    name: str
    expr: str
    line: int
    owner: tuple | None          # (decision id, arm index) whose arm made it; None = shared code
    rates: tuple
    kind: str                    # let | merge | phi | guard | call | reset (opaque) | inline | inline-reset
    file: str = ""               # file stem when not the entry function's file

    def text(self) -> str:
        rate = f"   @{','.join(self.rates)}" if self.rates else ""
        return f"{self.name} = {self.expr}{rate}"

    def to_dict(self) -> dict:
        return {"name": self.name, "expr": self.expr, "file": self.file, "line": self.line,
                "kind": self.kind, "owner": list(self.owner) if self.owner else None,
                "rate": list(self.rates)}


@dataclass(frozen=True)
class Ver:
    name: str
    rates: frozenset
    carries: frozenset = frozenset()     # persistent paths whose previous value this carries over


def _under(k: str, p: str) -> bool:
    return k.startswith(p) and k[len(p):][:1] in (".", "-")


def read_env(env: dict, p: str) -> str:
    if p in env:
        return env[p].name
    best = max((k for k in env if _under(p, k)), key=len, default=None)
    deeper = sorted(k for k in env if _under(k, p))
    base = env[best].name + p[len(best):] if best is not None else p
    if deeper:
        return f"{base}{{{', '.join(f'{k[len(p):].lstrip(chr(46))}={env[k].name}' for k in deeper)}}}"
    return base


@dataclass
class Flow:
    defs: list[Def]
    updates: dict[str, str]      # persistent path -> final expression (x' / y)
    state: set[str]              # X
    inputs: set[str]             # U
    outputs: set[str]            # Y
    notes: list[str] = field(default_factory=list)
    final: dict = field(default_factory=dict)   # path -> Ver at the end of the step
    held: set[str] = field(default_factory=set)  # values only carried over between rate ticks
    expr_fns: dict = field(default_factory=dict)  # pure f(params) { return expr; }: name -> (params, expr)

    def value(self, p: str) -> str:
        """Expression of path p at the end of the step (p itself if unchanged)."""
        return read_env(self.final, p)


KEEP_KINDS = ("call", "reset", "guard", "inline", "inline-reset")
_NAME = re.compile(r"[A-Za-z_][\w:]*(?:(?:->|\.)[A-Za-z_]\w*)*@(?:\w+:)?L\d+[φ?]?(?:#\d+)?")


def names_in(expr: str) -> set[str]:
    return set(_NAME.findall(expr))


def live_defs(defs: list[Def], updates: dict[str, str]) -> list[Def]:
    """Drop definitions that no update, call or reset depends on."""
    live = set().union(*(names_in(e) for e in updates.values())) if updates else set()
    keep = []
    for d in reversed(defs):
        if d.name in live or d.kind in KEEP_KINDS:
            keep.append(d)
            live |= names_in(d.expr)
    return keep[::-1]


# ---------------------------------------------------------------- token joining
_NO_SPACE_BEFORE = {")", "]", ",", ";", ".", "->", "++", "--"}
_NO_SPACE_AFTER = {"(", "[", ".", "->", "!", "~"}
_OPERATORS = {"=", "+", "-", "*", "/", "%", "<", ">", "<=", ">=", "==", "!=", "&&", "||", "?", ":",
              "+=", "-=", "*=", "/=", "(", "[", ",", "return", "&", "|", "^", "<<", ">>"}


def join_tokens(toks: list[str]) -> str:
    out, prev = "", None
    for t in toks:
        unary = t in ("-", "+", "&", "*") and (prev is None or prev in _OPERATORS)
        if prev is None:
            out = t
        elif t in _NO_SPACE_BEFORE or prev in _NO_SPACE_AFTER or prev == "UNARY":
            out += t
        elif t == "(" and (prev[:1].isalnum() or prev[:1] == "_" or prev == ")"):
            out += t
        else:
            out += " " + t
        prev = "UNARY" if unary else t
    return out


def _paren(expr: str) -> str:
    return expr if " " not in expr else f"({expr})"


_SOURCES: dict[str, bytes] = {}


def _source_slice(c: ci.Cursor) -> str:
    f = c.extent.start.file
    if f is None:
        return ""
    data = _SOURCES.setdefault(f.name, Path(f.name).read_bytes())
    return data[c.extent.start.offset:c.extent.end.offset].decode(errors="replace").strip()


def _c_tokens(x: ci.Cursor) -> list[str]:
    """How a variable reference / member access / call is written, as tokens."""
    x = strip(x)
    if x.kind == K.DECL_REF_EXPR:
        return [x.spelling]
    if x.kind == K.MEMBER_REF_EXPR:
        kids = children(x)
        if not kids:
            return []
        base = _c_tokens(kids[0])
        if is_anonymous_member(x):
            return base
        return base + ["->" if arrow_access(kids[0]) else ".", x.spelling] if base else []
    if unary_op(x) == "*":
        inner = _c_tokens(children(x)[0])
        return ["*"] + inner if inner else []
    if x.kind == K.CALL_EXPR:
        return [x.spelling, "("] if x.spelling else []
    return []


def _decl_key(d: ci.Cursor) -> tuple:
    return (d.spelling, d.location.file.name if d.location.file else "", d.location.line, d.location.column)


def _writes(defn: ci.Cursor, prm: ci.Cursor) -> bool:
    """Does the body of `defn` assign to (a field of) its parameter `prm`?"""
    key = _decl_key(prm)
    for k in defn.walk_preorder():
        if is_assign(binary_op(k)) or unary_op(k) in ("++", "--"):
            for r in children(k)[0].walk_preorder():
                if r.kind == K.DECL_REF_EXPR and r.referenced is not None and _decl_key(r.referenced) == key:
                    return True
    return False


def _enclosing_function(d: ci.Cursor) -> ci.Cursor | None:
    p = d.semantic_parent
    while p is not None and p.kind not in (K.FUNCTION_DECL, K.TRANSLATION_UNIT):
        p = p.semantic_parent
    return p if p is not None and p.kind == K.FUNCTION_DECL else None


class _SameFile:
    """Stand-in for project.ProjectIndex: callees defined in the same file only."""

    def __init__(self):
        self._effect: dict = {}

    def definition(self, call: ci.Cursor) -> ci.Cursor | None:
        ref = call.referenced
        return ref.get_definition() if ref is not None and ref.kind == K.FUNCTION_DECL else None

    def effectful(self, defn: ci.Cursor, _stack: tuple = ()) -> bool:
        from ha_extract.project import ProjectIndex
        return ProjectIndex.effectful(self, defn, _stack)


# ---------------------------------------------------------------- symbolic executor
class FlowBuilder:
    def __init__(self, fn: ci.Cursor, if_nodes: dict, chains: dict, timing: dict, hidden: set,
                 reset_fns: set[str], index=None):
        """
        if_nodes: (file, offset) of an if statement -> CFG Node
        chains:   Node -> (decision id, index in chain, chain length, 'mode' | 'guard')
        timing:   Node -> (executing label, rate)
        hidden:   Nodes skipped entirely (event resets, modelled on edges)
        index:    project.ProjectIndex to find and classify callees in other files
        """
        self.fn, self.if_nodes, self.chains, self.timing = fn, if_nodes, chains, timing
        self.hidden, self.reset_fns = hidden, reset_fns
        self.index = index if index is not None else _SameFile()
        self.body = next(c for c in fn.get_children() if c.kind == K.COMPOUND_STMT)
        self.main = fn.location.file.name
        self.roles: dict[str, str] = {}
        self.global_names: dict[str, str] = {}
        self.pointer_params = {c.spelling for c in fn.get_children() if c.kind == K.PARM_DECL
                               and c.type.get_canonical().kind == ci.TypeKind.POINTER}

    # ---- callees
    def inlinable(self, defn: ci.Cursor) -> bool:
        if defn.spelling in self.stack or len(self.stack) >= MAX_DEPTH:
            return False
        return self.index.effectful(defn) or self.returns_struct(defn)

    def note_expr_fn(self, defn: ci.Cursor) -> None:
        """Record a pure function whose body is one `return <expr>;` (e.g. fsqr): the parameter
        names and the expression, for a reader that does not interpret the function itself."""
        if defn.spelling in self.expr_fns:
            return
        body = next((c for c in defn.get_children() if c.kind == K.COMPOUND_STMT), None)
        stmts = children(body) if body is not None else []
        if len(stmts) != 1 or stmts[0].kind != K.RETURN_STMT or not children(stmts[0]):
            return
        params = [c.spelling for c in defn.get_children() if c.kind == K.PARM_DECL]
        self.expr_fns[defn.spelling] = (params, join_tokens([t.spelling for t in children(stmts[0])[0].get_tokens()]))

    @staticmethod
    def returns_struct(defn: ci.Cursor) -> bool:
        """A function with a body whose result is a struct: executed so that the fields of its
        result are known (a pure scalar function stays a function symbol)."""
        return defn.result_type.get_canonical().kind == ci.TypeKind.RECORD and \
            any(c.kind == K.COMPOUND_STMT for c in defn.get_children())

    def struct_fields(self, t: ci.Type, prefix: str = "") -> list[str]:
        """Field suffixes of a struct type, nested structs expanded: ['.x', '.y', ...]."""
        decl = t.get_canonical().get_declaration()
        out = []
        for f in decl.get_children():
            if f.kind != K.FIELD_DECL:
                continue
            if f.type.get_canonical().kind == ci.TypeKind.RECORD:
                out += self.struct_fields(f.type, f"{prefix}.{f.spelling}")
            else:
                out.append(f"{prefix}.{f.spelling}")
        return out

    def struct_call(self, e: ci.Cursor, at: ci.Cursor) -> str | None:
        """`f(args)` returning a struct, executed: the path of the struct it returns."""
        e = strip(e)
        if e.kind != K.CALL_EXPR or e.type.get_canonical().kind != ci.TypeKind.RECORD:
            return None
        defn = self.index.definition(e)
        if defn is None or not self.returns_struct(defn) or not self.inlinable(defn):
            return None
        self.inline(e, defn, at)
        return self.last_ret_path

    def copy_struct(self, dst: str, src: str, t: ci.Type, at: ci.Cursor) -> None:
        for f in self.struct_fields(t):
            self.write(dst + f, self.read(src + f), at)

    # ---- names and roles
    def role(self, decl: ci.Cursor) -> str:
        if decl.kind == K.PARM_DECL:
            t = decl.type.get_canonical()
            if t.kind == ci.TypeKind.POINTER:
                return "input" if t.get_pointee().is_const_qualified() else "persistent"
            return "input"
        if decl.kind == K.VAR_DECL:
            if decl.semantic_parent.kind == K.TRANSLATION_UNIT or decl.storage_class == ci.StorageClass.STATIC:
                return "persistent"
            return "local"
        return "other"

    def root_name(self, ref: ci.Cursor) -> str:
        """Name of a variable: globals keep their name (file-qualified on a clash), variables of
        inlined functions are qualified with the function name."""
        sp = ref.spelling
        fn = _enclosing_function(ref)
        if fn is None:                                    # file scope
            usr = ref.get_usr() or sp
            prev = self.global_names.setdefault(sp, usr)
            return sp if prev == usr else f"{Path(ref.location.file.name).stem}:{sp}"
        if fn.spelling != self.fn.spelling:
            return f"{fn.spelling}:{sp}"
        return sp

    def path(self, c: ci.Cursor) -> str | None:
        c = strip(c)
        if c.kind == K.DECL_REF_EXPR:
            ref = c.referenced
            if ref is None or ref.kind not in (K.VAR_DECL, K.PARM_DECL):
                return None
            key = _decl_key(ref)
            for frame in reversed(self.alias):
                if key in frame:
                    return frame[key]
            name = self.root_name(ref)
            self.roles[name] = self.role(ref)
            return name
        if c.kind == K.MEMBER_REF_EXPR:
            kids = children(c)
            if not kids:
                return None
            base = strip(kids[0])
            bp = self.path(base)
            if bp is None:
                return None
            if is_anonymous_member(c):
                return bp                                 # anonymous union / struct member
            if bp.startswith("&"):                        # `p->f` with p = &x  is  x.f
                return f"{bp[1:]}.{c.spelling}"
            return f"{bp}{'->' if arrow_access(base) else '.'}{c.spelling}"
        if unary_op(c) == "*":
            inner = self.path(children(c)[0])
            return inner[1:] if inner and inner.startswith("&") else None
        return None

    def root_role(self, p: str) -> str:
        root = p.split(".")[0].split("->")[0]
        return self.roles.get(root, "local")

    def _substituted(self, p: str) -> bool:
        """Locals of inlined functions are substituted, not named (names stay stable)."""
        root = p.split(".")[0].split("->")[0]
        return ":" in root and self.roles.get(root, "local") == "local"

    def tag(self, at: ci.Cursor) -> str:
        f = at.location.file.name if at.location.file else self.main
        return f"L{at.location.line}" if f == self.main else f"{Path(f).stem}:L{at.location.line}"

    # ---- environment
    _under = staticmethod(_under)

    def lookup(self, p: str) -> tuple[str, frozenset]:
        """Current value of p without counting it as a use: (text, previous-step values it carries)."""
        env = self.env
        if p in env:
            return env[p].name, env[p].carries
        best = max((k for k in env if self._under(p, k)), key=len, default=None)
        deeper = sorted(k for k in env if self._under(k, p))
        carries = set()
        if best is not None:
            base = env[best].name + p[len(best):]
            carries |= env[best].carries
        else:
            base = p
            carries.add(p)                                # the previous step's value itself
        if deeper:
            for k in deeper:
                carries |= env[k].carries
            base = f"{base}{{{', '.join(f'{k[len(p):].lstrip(chr(46))}={env[k].name}' for k in deeper)}}}"
        return base, frozenset(carries)

    def read(self, p: str) -> str:
        """Value of p used by the computation: previous-step values it carries become state X."""
        text, carries = self.lookup(p)
        if self.tracking:
            for c in carries:
                r = self.root_role(c)
                if r == "persistent":
                    self.state.add(c)
                elif r == "input":
                    self.inputs.add(c)
        return text

    def carry(self, carries) -> frozenset:
        """Previous-step values passed on unchanged (by a merge or φ): held, not used yet."""
        out = frozenset(c for c in carries if self.root_role(c) == "persistent")
        self.held |= out
        return out

    def fresh(self, base: str) -> str:
        name, n = base, 1
        while name in self.names:
            n += 1
            name = f"{base}#{n}"
        self.names.add(name)
        return name

    def define(self, name: str, expr: str, at: ci.Cursor, kind: str) -> str:
        name = self.fresh(name)
        f = at.location.file.name if at.location.file else self.main
        self.defs.append(Def(name, expr, at.location.line, self.owner[-1] if self.owner else None,
                             tuple(sorted(self.rates)), kind, "" if f == self.main else Path(f).stem))
        return name

    def write(self, p: str, expr: str, at: ci.Cursor, kind: str = "let", suffix: str = "",
              carries: frozenset = frozenset()) -> None:
        for k in [k for k in self.env if k == p or self._under(k, p)]:
            del self.env[k]
        if self._substituted(p) and kind != "phi":        # φ keeps a name so later code is stable
            self.env[p] = Ver(_paren(expr), self.rates, carries)
            return
        name = self.define(f"{p}@{self.tag(at)}{suffix}", expr, at, kind)
        self.env[p] = Ver(name, self.rates, carries)
        if self.root_role(p) == "persistent":
            self.outputs.add(p)

    # ---- expressions
    def render(self, c: ci.Cursor) -> str:
        toks = list(c.get_tokens())
        if not toks:                                      # a macro expansion (e.g. `false`): its source text
            return _source_slice(c)
        reps: dict[int, tuple[int, str]] = {}
        by_start = {t.extent.start.offset: i for i, t in enumerate(toks)}
        spell = [t.spelling for t in toks]
        pending: list[tuple[list[str], str]] = []          # references inside macro calls

        def put(x: ci.Cursor, text: str) -> None:
            s = x.extent.start.offset
            want = _c_tokens(x)
            i = by_start.get(s)
            if i is not None and want and spell[i:i + len(want)] == want and s not in reps:
                reps[s] = (x.extent.end.offset, text)
            elif want and strip(x).kind != K.CALL_EXPR:
                # an argument of a macro call such as isnan(pid->deriv): libclang reports the
                # macro's position, so the reference is found by its tokens instead
                pending.append((want, text))

        def visit(x: ci.Cursor) -> None:
            sx = strip(x)
            if unary_op(sx) == "&":
                return                                    # &x passes an address: an output, not a read
            if sx.kind == K.CALL_EXPR:
                defn = self.index.definition(sx)
                if defn is not None and self.inlinable(defn):
                    ret = self.inline(sx, defn, sx)
                    put(sx, ret if ret is not None else "void")
                    return
                if defn is not None:
                    self.note_expr_fn(defn)
            if sx.kind == K.DECL_REF_EXPR and sx.referenced is not None and \
                    sx.referenced.kind == K.PARM_DECL and \
                    sx.referenced.type.get_canonical().kind == ci.TypeKind.POINTER:
                alias = self.path(sx)
                if alias and alias != sx.spelling:
                    put(sx, alias)
                return                                    # the pointer value, not the memory
            if sx.kind in (K.DECL_REF_EXPR, K.MEMBER_REF_EXPR) or unary_op(sx) == "*":
                p = self.path(sx)
                if p is not None:
                    put(sx, self.read(p))
                    return
            for k in x.get_children():
                visit(k)

        visit(c)
        covered = set()
        for s, (e, _) in reps.items():
            covered |= {i for i, t in enumerate(toks) if s <= t.extent.start.offset < e}
        for want, text in pending:
            n = len(want)
            for i in range(len(toks) - n + 1):
                if spell[i:i + n] == want and not covered & set(range(i, i + n)):
                    reps[toks[i].extent.start.offset] = (toks[i + n - 1].extent.end.offset, text)
                    covered |= set(range(i, i + n))
                    break
        out, skip_to = [], -1
        for t in toks:
            o = t.extent.start.offset
            if o < skip_to:
                continue
            if o in reps:
                skip_to, text = reps[o]
                out.append(text)
            else:
                out.append(t.spelling)
        return join_tokens(out)

    # ---- statements
    def run(self, outcome: dict, stmts=None) -> Flow:
        """One step: the function body (or only `stmts`, e.g. the body of an event reset), with
        the decided branches of `outcome`."""
        self.outcome = outcome
        self.env: dict[str, Ver] = {}
        self.defs: list[Def] = []
        self.names: set[str] = set()
        self.state, self.inputs, self.outputs = set(), set(), set()
        self.rates: frozenset = frozenset()
        self.owner: list[tuple] = []
        self.notes: list[str] = []
        self.alias: list[dict] = []
        self.stack: list[str] = []
        self._ret: str | None = None
        self.expr_fns: dict = {}
        self._ret_path: str | None = None
        self.last_ret_path: str | None = None
        self._gparts: list[str] = []
        self.held: set[str] = set()
        self.tracking = True
        self.seq(children(self.body) if stmts is None else stmts)
        self.tracking = False
        bare = self.pointer_params
        self.state -= bare
        self.outputs -= bare
        paths = {p for p in self.env if self.root_role(p) == "persistent"} | self.state
        updates = {}
        for p in sorted(paths):
            v = self.read(p)
            if v != p:                                    # x' = x is left out
                updates[p] = v
        return Flow(live_defs(self.defs, updates), updates, self.state, self.inputs, self.outputs,
                    self.notes, dict(self.env), self.held, dict(self.expr_fns))

    def seq(self, stmts) -> bool:
        """Execute statements in order; True if a return was reached."""
        for s in stmts:
            if self.stmt(s):
                return True
        return False

    def stmt(self, c: ci.Cursor) -> bool:
        if c.kind == K.COMPOUND_STMT:
            return self.seq(children(c))
        if c.kind == K.RETURN_STMT:
            kids = children(c)
            if self.stack and kids:
                if kids[0].type.get_canonical().kind == ci.TypeKind.RECORD:
                    self._ret_path = self.path(kids[0])
                self._ret = self.render(kids[0])
            return True
        if c.kind == K.DECL_STMT:
            for vd in children(c):
                if vd.kind != K.VAR_DECL or vd.storage_class == ci.StorageClass.STATIC:
                    continue                              # a static local is initialised once
                init = [k for k in children(vd) if k.kind.is_expression()]
                name = self.root_name(vd)
                self.roles[name] = self.role(vd)
                src = self.struct_call(init[-1], c) if init else None
                if src is not None:
                    self.copy_struct(name, src, vd.type, c)
                elif init:
                    self.write(name, self.render(init[-1]), c)
            return False
        if c.kind == K.IF_STMT:
            return self.if_stmt(c)
        if c.kind in LOOPS:
            self.notes.append(f"{self.tag(c)}: {c.kind.name.lower()} is not unrolled; its writes are opaque")
            for k in c.walk_preorder():
                if is_assign(binary_op(k)):
                    p = self.path(children(k)[0])
                    if p:
                        self.write(p, f"loop@{self.tag(c)}({p})", c)
            return False
        if c.kind.is_expression():
            self.expr_stmt(strip(c), c)
        return False

    def expr_stmt(self, e: ci.Cursor, at: ci.Cursor) -> None:
        op = binary_op(e)
        if is_assign(op):
            lhs, rhs = children(e)
            p = self.path(lhs)
            if op == "=" and p is not None:
                src = self.struct_call(rhs, at)
                if src is not None:
                    self.copy_struct(p, src, lhs.type, at)
                    return
            val = self.render(rhs)
            if p is None:
                self.define(f"effect@{self.tag(at)}", self.render(e), at, "call")
                return
            if op != "=":
                val = f"{self.read(p)} {op[:-1]} {_paren(val)}"
            self.write(p, val, at)
            return
        uop = unary_op(e)
        if uop in ("++", "--"):
            p = self.path(children(e)[0])
            if p:
                self.write(p, f"{self.read(p)} {uop[0]} 1", at)
            return
        if e.kind == K.CALL_EXPR:
            self.call(e, at)
            return
        self.define(f"effect@{self.tag(at)}", self.render(e), at, "call")

    def call(self, e: ci.Cursor, at: ci.Cursor) -> None:
        defn = self.index.definition(e)
        if defn is not None and self.inlinable(defn):
            self.inline(e, defn, at)
            return
        is_reset = e.spelling in self.reset_fns
        name = self.define(f"call@{self.tag(at)}", self.render(e), at, "reset" if is_reset else "call")
        for a in e.get_arguments():
            sa = strip(a)
            target = None
            if unary_op(sa) == "&":
                target = self.path(children(sa)[0])
            else:
                t = sa.type.get_canonical()
                if t.kind == ci.TypeKind.POINTER and not t.get_pointee().is_const_qualified():
                    target = self.path(sa)
                    if target and target.startswith("&"):
                        target = target[1:]
            if target is not None and self.root_role(target) in ("persistent", "local"):
                self.write(target, f"{name}→{target}", at, "call")

    def inline(self, e: ci.Cursor, defn: ci.Cursor, at: ci.Cursor) -> str | None:
        """Execute a callee with its parameters bound to the arguments; returns its return value."""
        frame, shown = {}, []
        params = [c for c in defn.get_children() if c.kind == K.PARM_DECL]
        for prm, a in zip(params, e.get_arguments()):
            sa = strip(a)
            key = _decl_key(prm)
            if unary_op(sa) == "&":
                q = self.path(children(sa)[0])
                frame[key] = f"&{q}" if q else None
                shown.append(frame[key] or self.render(sa))
            elif prm.type.get_canonical().kind == ci.TypeKind.POINTER:
                q = self.path(sa)
                frame[key] = q
                shown.append(q or self.render(sa))
            elif prm.type.get_canonical().kind == ci.TypeKind.RECORD and not _writes(defn, prm) and \
                    (self.path(sa) or self.struct_call(sa, at)):
                q = self.path(sa) or self.last_ret_path        # a struct by value, read only
                frame[key] = q
                shown.append(q)
            else:
                val = self.render(sa)
                shown.append(val)
                local = f"{defn.spelling}:{prm.spelling}"
                self.roles[local] = "local"
                for k in [k for k in self.env if k == local or self._under(k, local)]:
                    del self.env[k]
                self.env[local] = Ver(_paren(val), self.rates)
                frame[key] = local
        if not self.stack:                                # record the call made by the entry function
            kind = "inline-reset" if e.spelling in self.reset_fns else "inline"
            self.define(f"call@{self.tag(at)}", f"{defn.spelling}({', '.join(shown)})", at, kind)
        body = next((c for c in defn.get_children() if c.kind == K.COMPOUND_STMT), None)
        saved_ret, self._ret = self._ret, None
        saved_path, self._ret_path = self._ret_path, None
        self.alias.append(frame)
        self.stack.append(defn.spelling)
        if body is not None:
            self.seq(children(body))
        self.stack.pop()
        self.alias.pop()
        ret, self._ret = self._ret, saved_ret
        self.last_ret_path, self._ret_path = self._ret_path, saved_path
        return _paren(ret) if ret is not None else None

    def _written_paths(self, c: ci.Cursor) -> set[str]:
        out = set()
        for k in c.walk_preorder():
            if is_assign(binary_op(k)) or unary_op(k) in ("++", "--"):
                p = self.path(children(k)[0])
                if p:
                    out.add(p)
            elif k.kind == K.CALL_EXPR:
                d = self.index.definition(k)
                if d is not None and self.inlinable(d):
                    continue                              # its writes are seen when it is inlined
                for a in k.get_arguments():
                    sa = strip(a)
                    if unary_op(sa) == "&":
                        q = self.path(children(sa)[0])
                        if q:
                            out.add(q)
        return out

    def _node(self, c: ci.Cursor):
        f = c.location.file.name if c.location.file else self.main
        return self.if_nodes.get((f, c.extent.start.offset))

    def if_stmt(self, c: ci.Cursor) -> bool:
        kids = children(c)
        cond, then = kids[0], kids[1]
        els = kids[2] if len(kids) > 2 else None
        node = self._node(c)
        if node is not None and node in self.hidden:
            return False
        if node is not None and node in self.timing:
            label, rate = self.timing[node]
            if str(label) == "F":                         # if (!RATE_DO_EXECUTE) return;  the rest of
                self.rates = self.rates | {rate}          # the function runs on this rate's ticks
                return self.stmt(els) if els is not None else False
            return self._branch(f"tick({rate})", then, None, c, add_rate=rate)  # held between ticks
        if node is not None and node in self.chains:
            did, idx, n, _ = self.chains[node]
            declared = {k.spelling for k in c.walk_preorder() if k.kind == K.VAR_DECL}
            written = sorted(p for p in self._written_paths(c)
                             if p.split(".")[0].split("->")[0] not in declared)
            self._gparts = []
            r, arm = self._chain(c, node, did, idx, n)
            self.owner.append((did, arm))
            for p in written:                             # stable names for the code after the chain
                text, carries = self.lookup(p)
                self.write(p, text, c, "phi", suffix="φ", carries=self.carry(carries))
            self.owner.pop()
            return r
        # not a decision: both branches, merged with ite
        return self._branch(self.render(cond), then, els, c)

    def _branch(self, ctext: str, then, els, at: ci.Cursor, add_rate: str | None = None) -> bool:
        if ctext.strip() in _TRUE:                        # constant condition (e.g. inlined `false`)
            return self.stmt(then)
        if ctext.strip() in _FALSE:
            return self.stmt(els) if els is not None else False
        env0 = dict(self.env)
        saved = self.rates
        if add_rate:
            self.rates = self.rates | {add_rate}
        rt = self.stmt(then)
        self.rates = saved
        env_t = self.env
        self.env = dict(env0)
        rf = self.stmt(els) if els is not None else False
        env_f = self.env
        if rt != rf:
            self.notes.append(f"{self.tag(at)}: early return under an unknown condition is not modelled")
        changed = sorted({k for k in set(env_t) | set(env_f) if env_t.get(k) != env_f.get(k)}, key=len)
        merged = []
        for k in changed:                                 # selecting a value is not a use of it
            self.env = env_t
            a, ca = self.lookup(k)
            self.env = env_f
            b, cb = self.lookup(k)
            merged.append((k, f"ite({ctext}, {a}, {b})", ca | cb))
        self.env = dict(env0)
        for k, expr, carries in merged:
            self.write(k, expr, at, "merge", suffix="?", carries=self.carry(carries))
        return False

    def _chain(self, c, node, did, idx, n) -> tuple[bool, int]:
        """Follow an if / else-if chain to the arm this location takes; (returned, arm index)."""
        kids = children(c)
        then, els = kids[1], (kids[2] if len(kids) > 2 else None)
        taken = str(self.outcome.get(node)) == "T"
        if self.chains[node][3] == "guard":               # the guard reads values: keep them live
            ctext = self.render(kids[0])
            self._gparts.append(ctext if taken else f"!({ctext})")
        if taken:
            arm, body = idx, then
        else:
            nxt = self._node(els) if els is not None and els.kind == K.IF_STMT else None
            if idx + 1 < n and nxt is not None and nxt in self.chains:
                return self._chain(els, nxt, did, idx + 1, n)
            arm, body = n, els
        self.owner.append((did, arm))
        if self._gparts:
            self.define(f"guard@{self.tag(c)}", " && ".join(self._gparts), c, "guard")
            self._gparts = []
        r = self.stmt(body) if body is not None else False
        self.owner.pop()
        return r, arm
