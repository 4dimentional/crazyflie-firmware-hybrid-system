"""Step 5: linear dynamics of each location, following Park et al. (TACAS'17) §3, checked
against the compiled C code.

Park et al. symbolically execute a controller's step function to get *transition
equations*  v_new = f(v_1, ..., v_t)  over the values before the call (their eq. 8),
require f to be linear (eq. 10, nonlinear code is rejected), and group the coefficients by
state and input variables into

    x_{k+1} = A x_k + B u_k ,   y_k = C x_k + D u_k          (their eq. 1 / 17)

This module does the same for each location of the automaton (flow.py has already
executed the step function symbolically for that location):

  - the SSA chains are substituted back to the values before the call (eq. 8);
  - gains, filter coefficients and macros are replaced by their values in the firmware,
    read from the compiled C after <entry>Init() (one firmware configuration);
  - the step function is not linear everywhere. Each branch that is not a location
    decision is resolved to its *nominal* side and the opposite condition is recorded
    as part of the location's region (invariant):
        constrain / clamp / saturateSignedInt16 / capAngle   -> unsaturated, bounds recorded
        if (c) { exceptional case }                          -> c false (no wrap, no clamp)
        x == x, isnan, isfinite                              -> the value is finite
        parameter conditions (enableDFilter, iLimit != 0)    -> decided by the parameter value
        tick(R)                                              -> one map per tick pattern
  - variables that this location never writes but that multiply other variables
    (filter coefficients after their last reset) are frozen at their value;
  - A = ∂f/∂x, B = ∂f/∂u at u = 0, plus an offset and, when present, a nonlinear input
    term n(u) (e.g. the yaw rotation of the position setpoint). Rows that are still
    nonlinear in the state are rejected, as in the paper.

Validation (instead of the paper's similarity check against a specification, which we do
not have): the original C code is compiled on the host (harness.py) and run for one step
from random states and inputs inside the location's region; its new state and outputs are
compared with the extracted equations.

Sampled-data hybrid automaton: between ticks the controller memory is constant, so each
location's continuous dynamics are  ẋ = 0, τ̇ = 1  with jumps  x := A x + B u + ...  when
the clock τ reaches the tick period of the rates that fire.

    python -m ha_extract.lti src/modules/src/controller/controller_pid.c -f controllerPid
"""
from __future__ import annotations

import argparse
import json
import math
import itertools
import random
import re
import signal
import sys
from dataclasses import dataclass, field
from pathlib import Path

import clang.cindex as ci
import sympy as sp

from ha_extract.automaton import Automaton, Location, automaton_for
from ha_extract.cdg import function_definitions
from ha_extract.cexpr import ParseError, leaf_paths, parse
from ha_extract.harness import Harness, HarnessError
from ha_extract.parse import TOOL_ROOT, parse_file

FLOAT_EPS = 2.0 ** -24                     # float32 unit roundoff
SATURATIONS = {"constrain", "clamp"}
_FUNCS = {"cosf": sp.cos, "cos": sp.cos, "sinf": sp.sin, "sin": sp.sin, "tanf": sp.tan,
          "sqrtf": sp.sqrt, "sqrt": sp.sqrt, "fabsf": sp.Abs, "fabs": sp.Abs, "atan2f": sp.atan2,
          "atan2": sp.atan2, "asinf": sp.asin, "acosf": sp.acos, "fmaxf": sp.Max, "fminf": sp.Min,
          "powf": sp.Pow, "expf": sp.exp}


class Unsupported(Exception):
    pass


@dataclass
class Site:
    """A saturation (or other data-dependent branch) inside one step: a small automaton whose
    side is chosen at every tick by guards on its argument.

        sat     s = lo  if arg < lo;   arg  if lo <= arg <= hi;   hi  if arg > hi
        wrap    s = arg - 360 if arg > 180;  arg + 360 if arg < -180;  arg otherwise
        branch  s = a if cond else b
    """
    name: str
    kind: str
    sym: sp.Symbol
    arg: sp.Expr | None = None
    lo: sp.Expr | None = None
    hi: sp.Expr | None = None
    cond: sp.Basic | None = None
    a: sp.Expr | None = None
    b: sp.Expr | None = None
    quant: bool = False

    def sides(self) -> list[tuple[str, sp.Basic, sp.Expr]]:
        """(side, guard, value)."""
        if self.kind == "sat":
            return [("low", sp.Lt(self.arg, self.lo), self.lo),
                    ("linear", sp.And(sp.Ge(self.arg, self.lo), sp.Le(self.arg, self.hi)), self.arg),
                    ("high", sp.Gt(self.arg, self.hi), self.hi)]
        if self.kind == "wrap":
            return [("minus", sp.Gt(self.arg, 180), self.arg - 360),
                    ("linear", sp.And(sp.Ge(self.arg, -180), sp.Le(self.arg, 180)), self.arg),
                    ("plus", sp.Lt(self.arg, -180), self.arg + 360)]
        return [("true", self.cond, self.a), ("false", sp.Not(self.cond), self.b)]

    def text(self) -> dict:
        return {"name": self.name, "kind": self.kind, "symbol": str(self.sym),
                "sides": [{"side": n, "guard": str(g), "value": str(v)} for n, g, v in self.sides()],
                **({"quantized": 1.0} if self.quant else {})}


@dataclass
class TickMap:
    """One pattern of rate ticks firing in a call, e.g. ('ATTITUDE_RATE',)."""
    name: str
    rates: frozenset
    step: int                              # a stabilizerStep value with exactly these ticks


@dataclass
class Linear:
    """Discrete-time affine model of one location under one tick pattern."""
    location: str
    tick: str
    states: list[str]
    inputs: list[str]
    outputs: list[str]
    A: sp.Matrix
    B: sp.Matrix
    C: sp.Matrix
    D: sp.Matrix
    ex: sp.Matrix
    ey: sp.Matrix
    nx: dict                               # state row -> nonlinear input term n(u)
    ny: dict                               # output row -> nonlinear input term
    region: list[tuple]                    # (sympy condition, text)
    frozen: dict[str, float]
    held: list[str]
    unchanged: list[str]                   # states with identity rows (held in this location)
    rejected: dict[str, str]               # row -> reason
    quantized: dict[str, float]            # output -> absolute error bound
    exprs: dict[str, sp.Expr] = field(default_factory=dict, repr=False)
    sites: list[Site] = field(default_factory=list)    # saturations, in evaluation order
    G: sp.Matrix | None = None             # state rows x sites
    Gy: sp.Matrix | None = None            # output rows x sites

    @property
    def lpv(self) -> list[str]:
        """Inputs that A or C depend on (scheduling variables)."""
        syms = set().union(*(e.free_symbols for e in list(self.A) + list(self.C)))
        return sorted(str(s) for s in syms)

    def linear_side(self) -> dict[str, sp.Expr]:
        """Every row with each saturation on its linear side (wrap: no wrap; a data-dependent
        branch: its else side), the sites substituted in evaluation order."""
        sub: dict = {}
        for x in self.sites:
            v = x.arg if x.kind in ("sat", "wrap") else x.b
            sub[x.sym] = v.xreplace(sub) if v is not None else x.sym
        return {r: self.exprs[r].xreplace(sub) for r in self.states + self.outputs if r in self.exprs}

    def park(self) -> dict:
        """The LTI model of Park et al. (TACAS'17 §3) for this location and tick: all saturations
        on their linear side, x' = A x + B u + ex, y = C x + D u + ey. (Computed once.)"""
        if getattr(self, "_park", None) is not None:
            return self._park
        S = [sp.Symbol(p, real=True) for p in self.states]
        U = [sp.Symbol(u, real=True) for u in self.inputs]
        col = {v: i for i, v in enumerate(S + U)}
        zero = {v: 0 for v in S + U}
        e = self.linear_side()

        def row(ex):
            """Coefficients of an affine expression: read off the expanded terms; a term whose
            coefficient depends on another variable (not affine) falls back to derivatives."""
            if ex is sp.nan:
                return [sp.nan] * len(col), sp.nan
            coef, off = [sp.Integer(0)] * len(col), sp.Integer(0)
            for k, c in sp.expand(ex).as_coefficients_dict().items():
                if k == 1:
                    off += c
                elif k in col:
                    coef[col[k]] += c
                else:                                          # not a plain `number * variable`
                    return [sp.diff(ex, v) for v in S + U], ex.subs(zero)
            return coef, off

        def rows(names):
            M, N, off = [], [], []
            for n in names:
                c, o = row(e.get(n, sp.nan))
                M.append(c[:len(S)]); N.append(c[len(S):]); off.append(o)
            return M, N, off
        A, B, ex = rows(self.states)
        C, D, ey = rows(self.outputs)
        self._park = {"A": A, "B": B, "C": C, "D": D, "ex": ex, "ey": ey}
        return self._park

    def to_dict(self) -> dict:
        def mat(m):
            return [[_num(x) for x in m.row(i)] for i in range(m.rows)]
        pk = self.park()
        return {"location": self.location, "tick": self.tick, "states": self.states,
                "inputs": self.inputs, "outputs": self.outputs,
                "park": {"form": "all saturations on their linear side: x' = A x + B u + ex, y = C x + D u + ey",
                         **{k: [[_num(x) for x in r] for r in pk[k]] for k in ("A", "B", "C", "D")},
                         "ex": [_num(x) for x in pk["ex"]], "ey": [_num(x) for x in pk["ey"]]},
                "pwa": "saturations as sites: x' = A x + B u + G s + ex, y = C x + D u + Gy s + ey, "
                       "s = sat(...) per site",
                "A": mat(self.A), "B": mat(self.B), "C": mat(self.C), "D": mat(self.D),
                "ex": [_num(x) for x in self.ex], "ey": [_num(x) for x in self.ey],
                "nonlinear_input_terms": {k: str(v) for k, v in {**self.nx, **self.ny}.items()},
                "scheduling": self.lpv,
                "G": mat(self.G) if self.G is not None else [], "Gy": mat(self.Gy) if self.Gy is not None else [],
                "sites": [x.text() for x in self.sites],
                "region": [t for _, t in self.region], "frozen": self.frozen, "held": self.held,
                "unchanged": self.unchanged, "rejected": self.rejected, "quantized": self.quantized}


def _num(x):
    try:
        return float(x)
    except TypeError:
        return str(x)


# ---------------------------------------------------------------- tick patterns
def tick_maps(a: Automaton, consts: dict[str, float]) -> list[TickMap]:
    """Tick patterns of the rates used by the function (RATE_DO_EXECUTE: step % (main/rate) == 0)."""
    rates = sorted({t["rate"] for t in a.timing if t["form"] == "block"})
    early = sorted({t["rate"] for t in a.timing if t["form"] == "early return"})
    main = consts.get("RATE_MAIN_LOOP")
    if not rates:
        return [TickMap("step", frozenset(early), 0)]
    periods = {r: int(round(main / consts[r])) for r in rates + early}
    maps, seen = [], set()
    for step in range(1, max(periods.values()) * 2 + 1):
        fired = frozenset(r for r in rates + early if step % periods[r] == 0)
        if early and not set(early) <= fired:
            continue
        if fired and fired not in seen:
            seen.add(fired)
            maps.append(TickMap("+".join(sorted(fired)), fired, step))
    return maps


def phase_maps(a: Automaton, consts: dict[str, float]) -> list[TickMap]:
    """The rate pattern of every call of the step function, one per phase j = step mod L
    (L = lcm of the rate periods in main-loop steps), j = 0 .. L-1; calls where no rate fires
    get the pattern 'none'. From RATE_DO_EXECUTE: rate R fires when step % (main / R) == 0."""
    if any(t["form"] == "early return" for t in a.timing):
        raise Unsupported("early-return rate gates: phases not supported")
    rates = sorted({t["rate"] for t in a.timing if t["form"] == "block"})
    if not rates:
        return [TickMap("step", frozenset(), 0)]
    main = consts["RATE_MAIN_LOOP"]
    periods = {r: int(round(main / consts[r])) for r in rates}
    L = math.lcm(*periods.values())
    out = []
    for j in range(L):
        step = j or L                                    # a step with phase j (steps start at 1)
        fired = frozenset(r for r in rates if step % periods[r] == 0)
        out.append(TickMap("+".join(sorted(fired)) or "none", fired, step))
    return out


# ---------------------------------------------------------------- translation to sympy
class Translator:
    def __init__(self, q: Location, a: Automaton, values: dict[str, float], tick: TickMap,
                 frozen: dict[str, float], constant: set[str] = frozenset()):
        self.defs = {d.name: d.expr for d in q.flow.defs}
        self.constant = constant              # state not written in this location
        self.decided_by: dict[str, float] = {}   # constants that decided a branch
        self.inputs, self.state, self.held = set(a.inputs), set(a.state), set(a.held)
        self.values, self.tick, self.frozen = values, tick, frozen
        self.memo: dict[str, sp.Expr] = {}
        self.region: dict[str, tuple] = {}
        self.sites: dict[str, Site] = {}          # in creation order (arguments before uses)
        self.quant: set = set()               # SSA names / exprs passing through int16 casts
        self.expr_fns = q.flow.expr_fns
        self.bound: list[dict] = []

    def symbol(self, path: str) -> sp.Symbol:
        return sp.Symbol(path, real=True)

    def ssa(self, name: str):
        if name not in self.memo:
            if name not in self.defs:
                raise Unsupported(f"{name} has no definition")
            try:
                self.memo[name] = self.ev(parse(self.defs[name]))
            except ParseError as e:
                raise Unsupported(f"{name}: {e}")
        return self.memo[name]

    def path(self, p: str):
        if self.bound and p in self.bound[-1]:            # a parameter of an expanded function
            return self.bound[-1][p]
        if p in self.frozen:
            return sp.Float(self.frozen[p])
        if p in self.inputs or p in self.state or p in self.held:
            return self.symbol(p)                         # held: a value written by an earlier call
        if p in ("true", "false"):
            return sp.true if p == "true" else sp.false
        if p in self.values:
            return sp.Float(self.values[p])
        raise Unsupported(f"no value for {p}")

    def site(self, kind: str, key: str, **kw) -> sp.Symbol:
        name = f"{kind}[{key}]"
        if name not in self.sites:
            self.sites[name] = Site(name, kind, sp.Symbol(name, real=True), **kw)
        return self.sites[name].sym

    def note(self, cond, text: str) -> None:
        if cond is sp.true:
            return
        if cond is sp.false:
            raise Unsupported(f"region empty: {text}")
        self.region.setdefault(str(cond), (cond, text))

    def truth(self, c):
        """A condition's value if it is decided by parameters / frozen values / ticks."""
        if isinstance(c, sp.logic.boolalg.BooleanAtom):
            return bool(c)
        if c.is_Number:
            return not c.is_zero
        return None

    def ev(self, n):
        kind = n[0]
        if kind == "num":
            v = n[1]
            return sp.Integer(int(v)) if v == int(v) else sp.Float(v)
        if kind == "ref":
            if n[1] is not None:
                if n[2]:
                    raise Unsupported(f"field {n[2]} of a computed struct {n[1]}")
                return self.ssa(n[1])
            return self.path(n[2])
        if kind == "cast":
            x = self.ev(n[2])
            if "int16" in n[1] or "int32" in n[1] or n[1] in ("int", "long"):
                self.quant.add(n[1])
            return x
        if kind == "un":
            op, x = n[1], self.ev(n[2])
            if op == "-":
                return -x
            if op == "+":
                return x
            if op == "!":
                t = self.truth(x)
                if t is not None:
                    return sp.false if t else sp.true
                return sp.Not(x) if isinstance(x, sp.logic.boolalg.Boolean) else sp.Eq(x, 0)
            raise Unsupported(f"operator {op}")
        if kind == "bin":
            return self.binop(n[1], n[2], n[3])
        if kind == "tern":
            return self.ite(n[1], n[2], n[3], "?:")
        if kind == "call":
            return self.call(n[1], n[2])
        raise Unsupported(kind)

    def binop(self, op, an, bn):
        if op in ("&&", "||"):
            a = self.cond(self.ev(an))
            ta = self.truth(a)
            if op == "&&" and ta is False or op == "||" and ta is True:
                return a
            b = self.cond(self.ev(bn))
            return sp.And(a, b) if op == "&&" else sp.Or(a, b)
        a, b = self.ev(an), self.ev(bn)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            return a / b
        rel = {"<": sp.Lt, ">": sp.Gt, "<=": sp.Le, ">=": sp.Ge, "==": sp.Eq, "!=": sp.Ne}.get(op)
        if rel is not None:
            if op in ("==", "!=") and sp.simplify(a - b) == 0:   # x == x: not NaN
                return sp.true if op == "==" else sp.false
            return rel(a, b)
        raise Unsupported(f"operator {op}")

    def cond(self, c):
        if isinstance(c, sp.logic.boolalg.Boolean):
            return c
        if c.is_Number:
            return sp.false if c.is_zero else sp.true
        return sp.Ne(c, 0)

    def ite(self, cn, an, bn, what):
        c = self.cond(self.ev(cn))
        t = self.truth(c)
        if t is None:                                    # decided by state this location never writes?
            known = {s: sp.Float(self.values[str(s)]) for s in c.free_symbols
                     if str(s) in self.constant and str(s) in self.values}
            if known:
                t = self.truth(self.cond(c.xreplace(known)))
                if t is not None:
                    self.decided_by.update({str(s): float(v) for s, v in known.items()})
        if t is None:                                    # data-dependent: both sides, as a site
            a, b = self.ev(an), self.ev(bn)
            if isinstance(a, sp.logic.boolalg.Boolean) or isinstance(b, sp.logic.boolalg.Boolean):
                self.note(sp.Not(c), f"!({_txt(cn)})")   # boolean-valued: keep the nominal side
                return b
            if a == b:
                return a
            return self.site("if", _txt(cn), cond=c, a=a, b=b)
        return self.ev(an if t else bn)

    def call(self, name, args):
        if name == "ite":
            return self.ite(args[0], args[1], args[2], "ite")
        if name == "tick":
            rate = args[0][2] if args[0][0] == "ref" else None
            return sp.true if rate in self.tick.rates else sp.false
        if name in ("isnan", "__builtin_isnan"):
            return sp.false
        if name in ("isfinite", "__builtin_isfinite", "isinf") or name.startswith("__builtin_is"):
            return sp.true if "finite" in name else sp.false
        xs = [self.ev(x) for x in args]
        if name in SATURATIONS:
            x, lo, hi = xs
            return self.site("sat", _txt(args[0]), arg=x, lo=lo, hi=hi)
        if name == "saturateSignedInt16":
            lim = sp.Float(self.values.get("INT16_MAX", 32767.0))
            self.quant.add("int16")
            return self.site("sat", f"int16({_txt(args[0])})", arg=xs[0], lo=-lim, hi=lim, quant=True)
        if name == "capAngle":
            return self.site("wrap", _txt(args[0]), arg=xs[0])
        if name == "radians":
            return xs[0] * sp.pi / 180
        if name == "degrees":
            return xs[0] * 180 / sp.pi
        if name in _FUNCS:
            return _FUNCS[name](*xs)
        if not args and name + "()" in self.values:       # pure getter of a parameter
            return sp.Float(self.values[name + "()"])
        if name in self.expr_fns:                         # f(p) { return expr; } from the code
            params, body = self.expr_fns[name]
            try:
                tree = parse(body)
            except ParseError as e:
                raise Unsupported(f"{name}: {e}")
            self.bound.append(dict(zip(params, xs)))
            try:
                return self.ev(tree)
            finally:
                self.bound.pop()
        return sp.Function(name)(*xs)


def _txt(n) -> str:
    k = n[0]
    if k == "num":
        return f"{n[1]:g}"
    if k == "ref":
        return (n[1] or "") + n[2]
    if k == "call":
        return f"{n[1]}({', '.join(_txt(x) for x in n[2])})"
    if k == "un":
        return f"{n[1]}{_txt(n[2])}"
    if k == "bin":
        return f"({_txt(n[2])} {n[1]} {_txt(n[3])})"
    if k == "cast":
        return _txt(n[2])
    return "?"


# ---------------------------------------------------------------- extraction
def output_paths(a: Automaton, harness: Harness) -> list[str]:
    """Outputs of the controller: written fields of non-const pointer parameters."""
    roots = [p.name for p in harness.params if p.pointer]
    out = [y for y in a.outputs if any(y.startswith(r + "->") for r in roots)]
    return [y for y in out if y not in a.state] + [y for y in out if y in a.state]


def invariant_state(reps: list[Location], a: Automaton, values: dict[str, float],
                    maps: list[TickMap]) -> set[str]:
    """State that keeps its value after Init on every step: in every location it is either not
    written or written with that same constant (e.g. filter coefficients recomputed by a
    re-initialisation with the parameters Init used). Such state is a constant of the automaton."""
    out = set()
    for p in a.state:
        if p not in values:
            continue
        ok = True
        for q in reps:
            text = q.flow.value(p)
            if text == p:
                continue
            for t in maps:
                try:
                    v = sp.sympify(Translator(q, a, values, t, {}).ev(parse(text)))
                except (Unsupported, ParseError, TypeError):
                    ok = False
                    break
                if not (v.is_Number and abs(float(v) - values[p]) <= 1e-6 * max(1.0, abs(values[p]))):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            out.add(p)
    return out


def extract(q: Location, a: Automaton, values: dict[str, float], tick: TickMap,
            outputs: list[str], invariant: set[str] = frozenset()) -> Linear:
    X = list(a.state)
    unchanged_text = {p for p in X if q.flow.value(p) == p or p in invariant}
    frozen: dict[str, float] = {}
    for _ in range(5):                                   # freeze until linear in the state
        tr = Translator(q, a, values, tick, frozen, unchanged_text)
        exprs, rejected, quant = {}, {}, {}
        for p in X + [o for o in outputs if o not in X]:
            tr.quant = set()
            try:
                exprs[p] = sp.sympify(tr.ev(parse(q.flow.value(p))))
            except (Unsupported, ParseError) as e:
                rejected[p] = str(e)
                continue
            if tr.quant and p in outputs:
                quant[p] = 1.0
        guards = [d for d in q.flow.defs if d.kind == "guard"]
        for d in guards:                                  # the location's own guard
            try:
                c = tr.cond(tr.ev(parse(d.expr)))
                tr.note(c, d.expr)
            except (Unsupported, ParseError) as e:
                rejected[d.name] = str(e)
        syms = {sp.Symbol(p, real=True) for p in X}
        new = {}
        for p, e in exprs.items():
            for t in sp.Add.make_args(sp.expand(e)):
                st = [s for s in t.free_symbols if s in syms]
                if len(st) > 1 or any(sp.degree(t, s) > 1 for s in st):
                    for s in st:
                        if str(s) in unchanged_text and str(s) in values:
                            new[str(s)] = values[str(s)]
        new.update({p: v for p, v in tr.decided_by.items() if p not in frozen})
        if not new:
            break
        frozen.update(new)

    sites = list(tr.sites.values())
    site_exprs = [e for x in sites for e in (x.arg, x.lo, x.hi, x.cond, x.a, x.b) if e is not None]
    used = set().union(*(e.free_symbols for e in list(exprs.values()) + site_exprs)) if exprs else set()
    X += [p for p in a.held if sp.Symbol(p, real=True) in used and p not in X]   # kept from an earlier call
    states = [p for p in X if p not in frozen and p not in rejected
              and (p not in unchanged_text or sp.Symbol(p, real=True) in used)]
    held = [p for p in X if p not in frozen and p not in states]
    S = [sp.Symbol(p, real=True) for p in states]
    Z = [x.sym for x in sites]
    in_syms = sorted({s for s in used if str(s) in a.inputs}, key=str)
    U = list(in_syms)
    zero_u = {u: 0 for u in U}
    lin_vars = set(S) | set(Z)

    def split(e, name):
        """e = A x + G s + B u + off + n(u)  (A, G may depend on inputs: LPV)."""
        row = [sp.diff(e, v) for v in S]
        g = [sp.diff(e, z) for z in Z]
        if any(any(v in r.free_symbols for v in lin_vars) for r in row + g):
            raise Unsupported("nonlinear in the state")
        r = sp.expand(e - sum((ai * si for ai, si in zip(row + g, S + Z)), sp.Integer(0)))
        if any(v in r.free_symbols for v in lin_vars):
            raise Unsupported("nonlinear in the state")
        b = [sp.diff(r, u).subs(zero_u) for u in U]
        off = r.subs(zero_u)
        n = sp.expand(r - sum((bi * ui for bi, ui in zip(b, U)), sp.Integer(0)) - off)
        return row, g, b, off, n

    A, G, B, ex, nx = [], [], [], [], {}
    for p, v in zip(states, S):
        try:
            row, g, b, off, n = split(exprs[p], p)
        except Unsupported as e:
            rejected[p] = str(e)
            row, g, b, off, n = [sp.nan] * len(S), [sp.nan] * len(Z), [sp.nan] * len(U), sp.nan, 0
        A.append(row); G.append(g); B.append(b); ex.append(off)
        if n != 0:
            nx[p] = n
    C, Gy, D, ey, ny, outs = [], [], [], [], {}, []
    for o in outputs:
        if o not in exprs:
            continue
        try:
            row, g, b, off, n = split(exprs[o], o)
        except Unsupported as e:
            rejected[o] = str(e)
            continue
        if all(x == 0 for x in row + g + b) and n == 0:
            continue                                     # constant output (e.g. controlMode)
        outs.append(o); C.append(row); Gy.append(g); D.append(b); ey.append(off)
        if n != 0:
            ny[o] = n
    for x in sites:                                      # site arguments must be linear too
        for e in (x.arg, x.lo, x.hi, x.a, x.b):
            if e is not None:
                try:
                    split(e, x.name)
                except Unsupported as err:
                    rejected[x.name] = str(err)
    mk = lambda rows, w: sp.Matrix(rows) if rows else sp.zeros(0, w)
    region = list(tr.region.values())
    unchanged = [p for p, v in zip(states, S) if exprs.get(p) == v]
    return Linear(q.id, tick.name, states, [str(u) for u in U], outs,
                  mk(A, len(S)), mk(B, len(U)), mk(C, len(S)), mk(D, len(U)),
                  sp.Matrix(ex), sp.Matrix(ey) if ey else sp.zeros(0, 1), nx, ny, region,
                  frozen, held, unchanged, rejected, quant, exprs, sites, mk(G, len(Z)), mk(Gy, len(Z)))


# ---------------------------------------------------------------- validation against C
@dataclass
class Check:
    location: str
    tick: str
    trials: int
    in_region: int
    passed: int
    max_err: float
    worst: str
    saturated: int = 0                     # in-region trials where some site left its linear side
    sites_hit: int = 0                     # sites seen on a non-linear side
    sites: int = 0
    empty: bool = False                    # region proved empty in this tick (never executed)

    @property
    def ok(self) -> bool:
        return self.empty or (self.in_region > 0 and self.passed == self.in_region)

    @property
    def status(self) -> str:
        if self.empty:
            return "empty region"                        # proved: this tick never runs here
        if self.in_region == 0:
            return "no sample"                           # region not hit (possibly empty)
        return "match" if self.passed == self.in_region else "MISMATCH"


def _scale(path: str, wide: bool) -> tuple[float, float]:
    p = path.lower()
    if "thrust" in p:
        return (0.0, 70000.0) if wide else (20000.0, 40000.0)
    return (-60.0, 60.0) if wide else (-1.0, 1.0)


class PWA:
    """Numeric evaluation of a piecewise-affine model: sites in order, then the equations."""

    def __init__(self, lin: Linear):
        self.lin = lin
        S = [sp.Symbol(x, real=True) for x in lin.states]
        U = [sp.Symbol(u, real=True) for u in lin.inputs]
        Z = [x.sym for x in lin.sites]
        self.args = S + U + Z
        lam = lambda e: sp.lambdify(self.args, e, "math")
        self.sites = [[(name, lam(g), lam(v)) for name, g, v in x.sides()] for x in lin.sites]
        self.targets = lin.states + lin.outputs
        self.f = lam([lin.exprs[t] for t in self.targets])
        self.region = [(lam(c), t) for c, t in lin.region]

    def __call__(self, xu: list[float]):
        z = [0.0] * len(self.sites)
        hit = set()
        for k, sides in enumerate(self.sites):
            vals = xu + z
            for name, g, v in sides:
                if g(*vals):
                    z[k] = float(v(*vals))
                    if name != "linear" and name not in ("true", "false"):
                        hit.add(k)
                    break
        vals = xu + z
        inside = all(bool(fn(*vals)) for fn, _ in self.region)
        return inside, self.f(*vals), hit


def region_empty(lin: Linear, max_combos: int = 729) -> bool:
    """True if no state/input satisfies the location's region in this tick: for every
    combination of sides of the sites the region depends on, the linear constraints (side
    guards and region, strict inequalities closed) are infeasible (sympy LP). False when that
    cannot be shown (feasible, nonlinear, or too many combinations)."""
    from sympy.solvers.simplex import InfeasibleLPError, lpmin
    if not lin.region:
        return False
    by_sym = {x.sym: x for x in lin.sites}
    need, todo = [], [s for c, _ in lin.region for s in c.free_symbols if s in by_sym]
    while todo:                                           # sites the region depends on
        x = by_sym[todo.pop()]
        if x in need:
            continue
        need.append(x)
        for e in (x.arg, x.lo, x.hi, x.cond, x.a, x.b):
            if e is not None:
                todo += [s for s in e.free_symbols if s in by_sym]
    need.sort(key=lambda x: lin.sites.index(x))           # evaluation order
    combos = 1
    for x in need:
        combos *= len(x.sides())
    if combos > max_combos:
        return False
    fixed = {sp.Symbol(k, real=True): sp.Float(v) for k, v in lin.frozen.items()}
    region = sp.And(*(c for c, _ in lin.region))
    closed = {sp.StrictLessThan: sp.LessThan, sp.StrictGreaterThan: sp.GreaterThan}
    for choice in itertools.product(*(x.sides() for x in need)):
        sub, conds = {}, []
        for x, (_, g, v) in zip(need, choice):
            conds.append(g.xreplace(sub))
            sub[x.sym] = v.xreplace(sub)
        g = sp.And(region.xreplace(sub), *conds).xreplace(fixed)
        if g is sp.false:
            continue
        if g is sp.true:
            return False
        for d in sp.Or.make_args(sp.to_dnf(g)):
            atoms = [a for a in sp.And.make_args(d) if a is not sp.true]
            if any(a is sp.false for a in atoms):
                continue
            if any(isinstance(a, sp.Ne) or not isinstance(a, sp.core.relational.Relational) for a in atoms):
                return False
            atoms = [closed.get(type(a), type(a))(a.lhs, a.rhs) if type(a) in closed else a for a in atoms]
            atoms = [a.xreplace({f: sp.Rational(f) for f in a.atoms(sp.Float)}) for a in atoms]   # exact LP
            try:
                lpmin(0, atoms)
                return False                             # a feasible combination
            except InfeasibleLPError:
                continue
            except Exception:                             # nonlinear or unsupported: not shown
                return False
    return True


def validate(lins: list[Linear], q: Location, a: Automaton, harness: Harness, run_step,
             modes: list[str], all_states: list[str], all_inputs: list[str], outputs: list[str],
             values: dict, tick_steps: dict, trials: int = 40, seed: int = 0) -> list[Check]:
    """Run the C step function from random states/inputs (half of them in wide ranges, to
    reach the saturated sides) and compare with the piecewise-affine model."""
    rng = random.Random(seed)
    vec = dict(zip(a.domain.fields, min(q.vectors))) if a.domain.fields else {}
    mode_vals = []
    for f, m in zip(a.domain.fields, modes):              # modes = a.domain.c_paths(), same order
        vals = a.domain.values.get(f, [])
        mode_vals.append(float(vals.index(vec[f])) if f in vec and vals[0] != "false"
                         else float(vec.get(f) == "true"))
    checks = []
    for lin in lins:
        model = PWA(lin)
        eqs = [c for c, _ in lin.region if isinstance(c, sp.Eq)]
        in_region_vars = {str(x) for c, _ in lin.region for x in c.free_symbols}
        batch, cases = [], []
        for i in range(trials):
            wide = i % 2 == 1
            sv = {s: (values.get(s, 0.0) if s in lin.unchanged and s not in in_region_vars
                      else rng.uniform(*_scale(s, wide)))
                  for s in lin.states}                   # held states keep their initial value
            uv = {u: rng.uniform(*_scale(u, wide)) for u in all_inputs}
            for p_, v in lin.frozen.items():
                sv[p_] = v
            for p_ in all_states:
                sv.setdefault(p_, values.get(p_, 0.0))
            for cond in eqs:                             # e.g. thrust == 0: make it hold
                e = cond.lhs - cond.rhs
                for x in sorted(e.free_symbols, key=str):
                    if str(x) in lin.frozen or (str(x) not in sv and str(x) not in uv):
                        continue
                    k = sp.diff(e, x)
                    if k.free_symbols or k == 0:
                        continue
                    rest = e.subs(x, 0).subs({y: (sv.get(str(y), uv.get(str(y), 0.0))) for y in e.free_symbols})
                    if rest.free_symbols:
                        continue
                    (sv if str(x) in sv else uv)[str(x)] = float(-rest / k)
                    break
            xu = [sv[s_] for s_ in lin.states] + [uv.get(u, 0.0) for u in lin.inputs]
            batch.append((tick_steps[lin.tick], mode_vals, [sv[s_] for s_ in all_states],
                          [uv[u] for u in all_inputs]))
            cases.append(model(xu))
        results = run_step(batch)
        idx = {o: i for i, o in enumerate(outputs)}
        n_in = n_ok = n_sat = 0
        hit_all: set = set()
        worst, worst_err = "", 0.0
        for (inside, pred, hit), res in zip(cases, results):
            if not inside:
                continue
            n_in += 1
            n_sat += bool(hit)
            hit_all |= hit
            good = True
            for t, m in zip(model.targets, pred):
                c = res[idx[t]]
                tol = 1e-4 * max(1.0, abs(c)) + lin.quantized.get(t, 0.0)
                err = abs(float(m) - c)
                if err > tol:
                    good = False
                rel = err / max(1.0, abs(c))
                if rel > worst_err:
                    worst_err, worst = rel, t
            n_ok += good
        checks.append(Check(lin.location, lin.tick, trials, n_in, n_ok, worst_err, worst,
                            n_sat, len(hit_all), len(lin.sites), n_in == 0 and region_empty(lin)))
    return checks


# ---------------------------------------------------------------- driver
@dataclass
class LTIResult:
    automaton: Automaton
    maps: list[TickMap]
    values: dict[str, float]
    lins: dict[str, list[Linear]]          # flat location id -> one Linear per tick map
    checks: list[Check]
    networks: dict[str, dict]              # flat location id -> {component: local location}
    rates: dict[str, float]
    invariant: set = field(default_factory=set)   # state that keeps its Init value (constants)


def _c_paths(paths) -> list[str]:
    return [p for p in paths if ":" not in p.split(".")[0].split("->")[0]]


def _parallel(job, items, workers: int | None):
    """Map `job` over items in forked worker processes (the parsed code is inherited)."""
    import multiprocessing as mp
    import os
    n = workers if workers is not None else min(len(items), os.cpu_count() or 1)
    if n <= 1 or len(items) <= 1:
        return [job(x) for x in items]
    global _JOB
    _JOB = (job, items)
    ctx = mp.get_context("fork")
    with ctx.Pool(n) as pool:
        return pool.map(_run_job, range(len(items)), chunksize=1)


_JOB = None


def _run_job(i):
    job, items = _JOB
    return job(items[i])


def build(tu: ci.TranslationUnit, fn: ci.Cursor, trials: int = 40, locations: list[str] | None = None,
          check: bool = True, a: Automaton | None = None, workers: int | None = None,
          phases: bool = False) -> LTIResult:
    """Per-location linear models, one per tick pattern; phases=True adds the calls where no
    rate fires (one model per distinct pattern of phase_maps)."""
    if a is None:
        a, _ = automaton_for(tu, fn)
    from ha_extract.project import ProjectIndex
    h = Harness(fn, [fn.location.file.name] + a.callee_files, ProjectIndex(tu))

    reps = [q for q in a.product if q.flow is not None]
    reps.sort(key=lambda q: q.id != a.base)              # the base location first
    every = list(reps)                                   # constants and invariants: all locations
    if locations:
        reps = [q for q in reps if q.id in locations]
    leaves = set()
    for q in every:
        for d in q.flow.defs:
            try:
                leaves |= leaf_paths(parse(d.expr))
            except ParseError:
                pass
    wanted = sorted((leaves - set(a.inputs)) | set(_c_paths(a.state)) | set(_c_paths(a.params))
                    | set(_c_paths(a.held))
                    | {"RATE_MAIN_LOOP", "INT16_MAX"} | {t["rate"] for t in a.timing})
    wanted += [f"{n}()" for n in ("attitudeControllerGetYawMaxDelta",)]
    values = h.constants([w for w in wanted if "->" not in w or not w.split("->")[0] in
                          {p.name for p in h.params}])
    maps = tick_maps(a, values)
    if phases:
        maps = list({t.name: t for t in reversed(phase_maps(a, values))}.values())[::-1]
    outputs = output_paths(a, h)

    modes = a.domain.c_paths()
    st = _c_paths(a.state) + [h for h in _c_paths(a.held) if h not in a.state]   # held: set too
    ins = _c_paths(a.inputs)
    outs = list(dict.fromkeys(st + outputs))
    run = h.stepper(modes, st, ins, outs) if check else None
    steps = {t.name: t.step for t in maps}

    invariant = invariant_state(every, a, values, maps)

    def job(q):
        ls = [extract(q, a, values, t, outputs, invariant) for t in maps]
        cs = validate(ls, q, a, h, run, modes, st, ins, outs, values, steps, trials) if check else []
        return ls, cs

    lins: dict[str, list[Linear]] = {}
    checks: list[Check] = []
    for q, (ls, cs) in zip(reps, _parallel(job, reps, workers)):
        lins[q.id] = ls
        checks += cs

    networks = {}
    for q in reps:
        networks[q.id] = {c.id: next((loc.id for loc in c.locations
                                      if loc.part == tuple(x for x in q.signature if x[0] in c.ids)), "?")
                          for c in a.components}
    rates = {t.name: 1.0 / min(values[r] for r in t.rates) for t in maps if t.rates}
    return LTIResult(a, maps, values, lins, checks, networks, rates, invariant)


# ---------------------------------------------------------------- report
def _group(path: str) -> str:
    """Object a state belongs to: pidRollRate.integ -> pidRollRate, this.pidX.pid.integ -> this.pidX."""
    for key in (".pid.", ".dFilter."):
        if key in path:
            path = path.split(key)[0]
    return path.rsplit(".", 1)[0] if "." in path and not path.startswith("this.") else path


def _fmt(x) -> str:
    try:
        v = float(x)
        return "0" if v == 0 else f"{v:.6g}"
    except TypeError:
        return str(x)


def report(res: LTIResult, max_rows: int = 200) -> str:
    a = res.automaton
    out = [f"== Linear dynamics per location: {a.function}   (Park et al., TACAS'17 §3)",
           f"tick maps      " + ", ".join(f"{t.name} (stabilizerStep={t.step})" for t in res.maps),
           (f"locations      {len(res.lins)} (every flat location of the commander-reachable mode vectors)"
            if a.reachable else
            f"locations      {len(res.lins)} (one per local location of each automaton, the others at "
            f"the base location {a.base})")]
    if res.checks:
        ok = sum(c.status == "match" for c in res.checks)
        bad = [c for c in res.checks if c.status == "MISMATCH"]
        none = [c for c in res.checks if c.status == "no sample"]
        n_in = sum(c.in_region for c in res.checks)
        n_sat = sum(c.saturated for c in res.checks)
        out.append(f"validation     {ok}/{len(res.checks)} location×tick maps match the compiled C, "
                   f"{len(bad)} mismatch, {len(none)} with no trial inside the location guard "
                   f"({n_in} trials, {n_sat} of them with a saturated side; tolerance 1e-4 relative, "
                   f"+1 for int16 outputs)")
        for c in bad:
            out.append(f"               MISMATCH: {c.location} {c.tick} {c.passed}/{c.in_region} at {c.worst}")
        for c in none:
            out.append(f"               no sample: {c.location} {c.tick} (region not hit by {c.trials} random trials)")
    out.append("")
    hy = hybrid_spec(res)
    out.append("sampled-data hybrid automaton, in every location q:")
    out.append(f"  flow       {hy['flow']}        (controller memory is held between ticks)")
    out.append(f"  invariant  {hy['invariant']}")
    for j in hy["jumps"]:
        out.append(f"  jump       {j['guard']}:  {j['reset']}   [{j['tick']}]")
    out.append("")
    base_id = a.base if a.base in res.lins else next(iter(res.lins), None)
    for qid, lins in res.lins.items():
        net = ", ".join(f"{k}={v}" for k, v in res.networks[qid].items())
        out.append(f"--- {qid}   [{net}]")
        for lin in lins:
            nnz = sum(1 for x in lin.A if x != 0)
            out.append(f"  {lin.tick}: {len(lin.states)} states, {len(lin.inputs)} inputs, "
                       f"{len(lin.outputs)} outputs, A has {nnz} nonzeros, "
                       f"{len(lin.unchanged)} identity rows, {len(lin.sites)} saturation sites")
            if lin.lpv:
                out.append(f"    A/C depend on inputs (LPV): {', '.join(lin.lpv)}")
            if lin.nx or lin.ny:
                out.append(f"    nonlinear input terms in rows: {', '.join(list(lin.nx) + list(lin.ny))}")
            if lin.frozen:
                out.append(f"    frozen (not written here): {len(lin.frozen)} values, e.g. "
                           f"{', '.join(list(lin.frozen)[:3])}")
            if lin.rejected:
                out.append(f"    rejected rows: " + "; ".join(f"{k}: {v}" for k, v in list(lin.rejected.items())[:4]))
            if qid != base_id and base_id is not None:
                base = next(b for b in res.lins[base_id] if b.tick == lin.tick)
                diff = _changed_rows(base, lin)
                out.append(f"    rows different from {base_id}: {', '.join(diff) if diff else 'none'}")
        for c in res.checks:
            if c.location == qid:
                out.append(f"  check {c.tick} [{c.status}]: {c.passed}/{c.in_region} trials match C "
                           f"({c.saturated} saturated, sites driven off their linear side: "
                           f"{c.sites_hit}/{c.sites}); max rel. error {c.max_err:.2g}"
                           + (f" at {c.worst}" if c.worst else ""))
    out.append("")
    if base_id is not None:
        out.append(f"=== equations of {base_id} (base location), {res.lins[base_id][0].tick}")
        out += _equations(res.lins[base_id][0], max_rows)
    return "\n".join(out) + "\n"


def _changed_rows(base: Linear, lin: Linear) -> list[str]:
    """State/output rows whose equation differs (constants frozen in either model are skipped)."""
    out = []
    keep = (set(base.states) | set(base.outputs)) & (set(lin.states) | set(lin.outputs))
    moving = (keep - set(base.unchanged)) | (keep - set(lin.unchanged))   # not held in both
    for p in sorted(moving):
        if p in base.exprs and p in lin.exprs and sp.expand(base.exprs[p] - lin.exprs[p]) == 0:
            continue
        out.append(p)
    return out


def _equations(lin: Linear, max_rows: int) -> list[str]:
    out = []
    S = [sp.Symbol(s, real=True) for s in lin.states]
    U = [sp.Symbol(u, real=True) for u in lin.inputs]
    alias = {x.sym: sp.Symbol(f"s{k + 1}") for k, x in enumerate(lin.sites)}

    def row_text(arow, brow, off, n, grow=()):
        terms = [f"{_fmt(c)}·{v}" for c, v in zip(arow, S) if c != 0]
        terms += [f"{_fmt(c)}·{alias[x.sym]}" for c, x in zip(grow, lin.sites) if c != 0]
        terms += [f"{_fmt(c)}·{v}" for c, v in zip(brow, U) if c != 0]
        if off != 0:
            terms.append(_fmt(off))
        if n != 0:
            terms.append(f"n(u)={n}")
        return " + ".join(terms) or "0"

    groups: dict[str, list[int]] = {}
    for i, s in enumerate(lin.states):
        groups.setdefault(_group(s), []).append(i)
    k = 0
    for g, rows in groups.items():
        out.append(f"  [{g}]")
        for i in rows:
            if k >= max_rows:
                out.append("  ...")
                return out
            out.append(f"    {lin.states[i]}' = " + row_text(list(lin.A.row(i)), list(lin.B.row(i)),
                                                            lin.ex[i], lin.nx.get(lin.states[i], 0),
                                                            list(lin.G.row(i)) if lin.G is not None else ()))
            k += 1
    out.append("  [outputs]")
    for i, o in enumerate(lin.outputs):
        q = f"   (± {lin.quantized[o]:g}, int16)" if o in lin.quantized else ""
        out.append(f"    {o} = " + row_text(list(lin.C.row(i)), list(lin.D.row(i)), lin.ey[i],
                                            lin.ny.get(o, 0),
                                            list(lin.Gy.row(i)) if lin.Gy is not None else ()) + q)
    out.append("  saturation sites (each picks its side at the tick, in this order):")
    for k, x in enumerate(lin.sites):
        sides = "; ".join(f"{n}: {_short_expr(g.xreplace(alias))} -> {_short_expr(v.xreplace(alias))}"
                          for n, g, v in x.sides())
        out.append(f"    s{k + 1} = {x.kind}  [{x.name[:90]}]")
        out.append(f"         {sides}")
    out.append("  location guard:")
    for _, t in lin.region:
        out.append(f"    {t}")
    return out


def _short_expr(e, n: int = 160) -> str:
    t = str(e)
    t = re.sub(r"(\d+\.\d{5})\d+", r"\1", t)
    return t if len(t) <= n else t[: n - 1] + "…"


def attach(res: LTIResult) -> None:
    """Add the sampled-data dynamics to the automaton: the clock/jump description, and for each
    local location the linear model of the flat location that represents it."""
    a = res.automaton
    a.continuous = to_dict(res)["hybrid"]
    found: dict[str, dict] = {}
    for qid, lins in res.lins.items():
        for lin in lins:
            for x in lin.sites:
                d = found.setdefault(x.name, {"name": x.name, "kind": x.kind, "locations": set(),
                                              "regions": [{"side": n, "guard": str(g), "value": str(v)}
                                                          for n, g, v in x.sides()]})
                d["locations"].add(qid)
    a.saturations = [dict(d, id=f"S{k + 1}", locations=sorted(d["locations"]))
                     for k, d in enumerate(sorted(found.values(), key=lambda d: d["name"]))]
    base = {lin.tick: lin for lin in res.lins.get(a.base, [])}
    checks = {(c.location, c.tick): c for c in res.checks}
    for comp in a.components:
        for loc in comp.locations:
            qid = next((q for q, net in res.networks.items() if net.get(comp.id) == loc.id
                        and all(v == res.networks[a.base].get(k) for k, v in net.items() if k != comp.id)),
                       None) if a.base in res.networks else None
            if qid is None:
                continue
            lins = res.lins[qid]
            changed = sorted(set().union(*(set(_changed_rows(base[l.tick], l)) for l in lins
                                           if l.tick in base))) if qid != a.base else []
            cs = [checks[(qid, l.tick)] for l in lins if (qid, l.tick) in checks]
            loc.dynamics = {"model": qid, "states": len(lins[0].states), "changed_rows": changed,
                            "check": ", ".join(f"{c.tick} {c.status} {c.passed}/{c.in_region}" for c in cs)}


def hybrid_spec(res: LTIResult) -> dict:
    """Sampled-data timing: one clock per rate; a jump applies the map of the rates that fire."""
    rates = sorted({r for t in res.maps for r in t.rates}, key=lambda r: res.values[r], reverse=True)
    period = {r: 1.0 / res.values[r] for r in rates}
    jumps = []
    for t in res.maps:
        guard = [f"tau_{r} = {period[r]:g}" for r in rates if r in t.rates]
        guard += [f"tau_{r} < {period[r]:g}" for r in rates if r not in t.rates]
        jumps.append({"tick": t.name, "guard": " && ".join(guard),
                      "reset": "s := sat(...) per site; x := A x + B u + G s + ex (+ n(u)); "
                               "y := C x + D u + Gy s + ey; "
                               + ", ".join(f"tau_{r} := 0" for r in rates if r in t.rates)})
    return {"clocks": {f"tau_{r}": period[r] for r in rates},
            "flow": "x' = 0 (held), " + ", ".join(f"tau_{r}' = 1" for r in rates),
            "invariant": " && ".join(f"tau_{r} <= {period[r]:g}" for r in rates),
            "jumps": jumps}


def dumps(res: LTIResult) -> str:
    """6_lti.json: indented, but every matrix row (a list of numbers) on one line."""
    import re
    text = json.dumps(to_dict(res), indent=1, ensure_ascii=False)
    num = r'(?:-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|NaN|-?Infinity|null|"nan")'
    return re.sub(r"\[\s*(" + num + r"(?:,\s*" + num + r")*)\s*\]",
                  lambda m: "[" + re.sub(r",\s*", ", ", m.group(1)) + "]", text)


def matrices_report(res: LTIResult) -> str:
    """6_lti_matrices.txt: the Park et al. A, B, C, D of every location and tick, as labelled
    nonzero entries (rows and columns named by the state / input / output they belong to)."""
    out = [f"== A, B, C, D per location: {res.automaton.function}   (Park et al., TACAS'17 §3)",
           "   x' = A x + B u + ex,  y = C x + D u + ey   with every saturation on its linear side",
           "   (the saturated sides are the guards of the saturation automata in 6_lti.txt)",
           "   listed: nonzero entries [row, column] = value; a state with only A[x, x] = 1 is held", ""]

    def fmt(v):
        try:
            return f"{float(v):.6g}"
        except TypeError:
            return str(v)
    for qid, lins in res.lins.items():
        for lin in lins:
            pk = lin.park()
            out.append(f"--- {qid}  {lin.tick}   [{res.networks[qid]}]")
            out.append(f"    x: {len(lin.states)} states, u: {len(lin.inputs)} inputs, y: {len(lin.outputs)} outputs")
            held = [s for i, s in enumerate(lin.states)
                    if all((pk['A'][i][j] == (1 if i == j else 0)) for j in range(len(lin.states)))
                    and all(b == 0 for b in pk['B'][i]) and pk['ex'][i] == 0]
            for name, M, rows, cols in (("A", pk["A"], lin.states, lin.states), ("B", pk["B"], lin.states, lin.inputs),
                                        ("C", pk["C"], lin.outputs, lin.states), ("D", pk["D"], lin.outputs, lin.inputs)):
                ents = [(rows[i], cols[j], v) for i, r in enumerate(M) for j, v in enumerate(r)
                        if v != 0 and not (name == "A" and rows[i] in held)]
                out.append(f"    {name} ({len(rows)}x{len(cols)}): {len(ents)} nonzero" + (":" if ents else ""))
                for r, c, v in ents:
                    out.append(f"      [{r}, {c}] = {fmt(v)}")
            for name, vec, rows in (("ex", pk["ex"], lin.states), ("ey", pk["ey"], lin.outputs)):
                ents = [(rows[i], v) for i, v in enumerate(vec) if v != 0]
                if ents:
                    out.append(f"    {name}: " + ", ".join(f"{r} = {fmt(v)}" for r, v in ents))
            if held:
                out.append(f"    held (A row = identity, not listed in A): {len(held)} states: "
                           f"{', '.join(held[:8])}{', ...' if len(held) > 8 else ''}")
            out.append("")
    return "\n".join(out) + "\n"


def to_dict(res: LTIResult) -> dict:
    return {
        "function": res.automaton.function,
        "method": "Park et al., TACAS'17 §3: symbolic execution -> transition equations -> A,B,C,D",
        "tick_maps": [{"name": t.name, "rates": sorted(t.rates), "stabilizerStep": t.step,
                       "period_s": res.rates[t.name]} for t in res.maps],
        "hybrid": hybrid_spec(res),
        "parameters": res.values,
        "locations": [{"flat": qid, "network": res.networks[qid],
                       "maps": [lin.to_dict() for lin in lins]} for qid, lins in res.lins.items()],
        "validation": [c.__dict__ | {"ok": c.ok, "status": c.status} for c in res.checks],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("-f", "--function", required=True)
    ap.add_argument("--trials", type=int, default=40, help="random C runs per location and tick map")
    ap.add_argument("--no-check", action="store_true", help="skip the comparison with the C code")
    ap.add_argument("--modes", choices=["all", "commander"], default="commander",
                    help="mode vectors: all combinations, or only those the commander side can produce")
    ap.add_argument("--workers", type=int, help="parallel worker processes (default: CPU count)")
    ap.add_argument("--fields", choices=["discover", "pattern"], default="discover",
                    help="mode fields: discovered from the branches over the input parameters, or "
                         "chosen by the name-based patterns (earlier method)")
    ap.add_argument("--json", help="write the models as JSON to this path")
    args = ap.parse_args()
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    r = parse_file(args.file)
    fn = next((c for c in function_definitions(r.tu) if c.spelling == args.function), None)
    if fn is None:
        raise SystemExit(f"function {args.function!r} not defined in {Path(args.file).name}")
    try:
        a = None
        if args.modes == "commander":
            from ha_extract.commander import search_for
            a0, _ = automaton_for(r.tu, fn, fields=args.fields)
            ms = search_for(fn, a0.domain)
            ms.solve()
            a, _ = automaton_for(r.tu, fn, modes=ms.reachable(), fields=args.fields)
        else:
            a, _ = automaton_for(r.tu, fn, fields=args.fields)
        res = build(r.tu, fn, args.trials, check=not args.no_check, a=a, workers=args.workers)
    except HarnessError as e:
        raise SystemExit(str(e))
    sys.stdout.write(report(res))
    if args.json:
        Path(args.json).write_text(dumps(res))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
