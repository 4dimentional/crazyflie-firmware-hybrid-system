"""Build a CORA hybrid automaton (MATLAB, TUMcps/CORA) from the extracted per-call models.

One CORA jump sequence per call of the C step function (period T = 1 / RATE_MAIN_LOOP).

State (one vector for every location):
    x  memory: C state read and written by the calls
    y  output registers (written fields of the output parameters)
    p  previous-mode registers (the static copy a mode-change check compares with)
    s  site registers: the value of each saturation / wrap / branch inside a call
    n  phase counter: call number mod L (L = lcm of the rate periods), selects the rates that fire
    z  one integrator per CORA input channel: the C inputs, and the input-only nonlinear terms
       w = n(u) of the models (e.g. v*cos(yaw)) as further channels
    c  call clock;  mu  micro-step clock

Flow everywhere: x' = y' = p' = s' = n' = 0, z' = (inputs), c' = 1, mu' = 1.
The input given to CORA per call k is 2*u_k on the first half of the period and 0 on the second
(z = u_k*T at the call; see api.simulate), and c starts at T/4, so call k happens at k*T - T/4,
inside the zero-input half: a call is a chain of micro steps of length delta (guard mu = delta),
all within that half:

    H_q   --c = T, n = j-->            the rates of phase j fire          (H_q: last location q)
    MC    --mode fields vs p-->        mode-change check; p := mode       (if the code has one)
    R     --> reset of the event       (only when the mode changed)
    DM    --mode vector from z/T-->    the chain of the location group of that vector
    E_0 .. E_K                         one site per step: s_k := its value on the side whose
                                       guard holds (<= 3 transitions instead of 3^K jumps)
    E_K   --region of q-->  H_q        x := update of q, y := outputs, z := 0, s := 0

Guards and resets are linear in the state (inputs read as z/T, input-only nonlinear terms as
their own channel), so CORA's own simulate executes them. Strict inequalities are closed (CORA
polytopes are closed); on a shared boundary CORA takes the first transition.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import sympy as sp

from ha_extract.cexpr import ParseError, parse
from ha_extract.lti import LTIResult, Translator, Unsupported, phase_maps, region_empty

CORA_ROOT = Path(os.environ.get("HA_EXTRACT_CORA", Path.home() / "tools" / "CORA"))


def _sym(name: str) -> sp.Symbol:
    return sp.Symbol(name, real=True)


# ---------------------------------------------------------------- the network (numbers only)
@dataclass
class Tr:
    """Transition src -> dst: guard {A v <= b, Ae v = be}; reset v+_i = R_i . v + r_i for the
    rows i in R (all other rows keep their value). Rows are {column: coefficient}."""
    src: int
    dst: int
    label: str
    A: list[dict] = field(default_factory=list)
    b: list[float] = field(default_factory=list)
    Ae: list[dict] = field(default_factory=list)
    be: list[float] = field(default_factory=list)
    R: dict[int, dict[int, float]] = field(default_factory=dict)
    r: dict[int, float] = field(default_factory=dict)


@dataclass
class Net:
    names: list[str]
    memory: list[str]
    outputs: list[str]
    modes: list[str]                       # C paths of the mode fields (inputs)
    inputs: list[str]                      # C input paths (CORA channels, in this order)
    features: dict[str, sp.Expr]           # further channels: name -> n(u) over the inputs
    T: float
    delta: float
    phases: list[str]                      # rate pattern of phase j = call mod L
    locs: list[tuple[str, str]]            # (name, 'hold' | 'step')
    trans: list[Tr]
    start: int
    x0: list[float]
    hold: dict[str, int]                   # flat location -> its hold location
    notes: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def channels(self) -> list[str]:
        return self.inputs + list(self.features)

    def col(self, name: str) -> int:
        return self.names.index(name)


class _Builder:
    def __init__(self, res: LTIResult, mode_values: dict[str, dict[str, float]]):
        self.res, self.a = res, res.automaton
        a = self.a
        if "RATE_MAIN_LOOP" not in res.values:
            raise Unsupported("no RATE_MAIN_LOOP: the call period is unknown")
        self.T = 1.0 / res.values["RATE_MAIN_LOOP"]
        self.phases = phase_maps(a, res.values)
        self.notes: list[str] = []
        self.features: dict = {}                       # n(u) -> symbol w[k]
        self.input_syms = {_sym(u) for u in a.inputs}
        self.modes = a.domain.c_paths()
        self.mode_values = mode_values                 # field c-path -> {value name: number}
        self.constants = set(getattr(res, "invariant", set()))

        # models per (flat location, pattern); regions proved empty are never executed
        self.models: dict[tuple[str, str], object] = {}
        for qid, lins in res.lins.items():
            for lin in lins:
                if lin.rejected:
                    raise Unsupported(f"{qid} {lin.tick}: rows not modelled: {lin.rejected}")
                if lin.region and region_empty(lin):
                    continue
                self.models[(qid, lin.tick)] = lin
        writes_anywhere = self._written()
        for (qid, t), lin in self.models.items():
            bad = [p for p in lin.frozen if p in writes_anywhere and p not in self.constants]
            if bad:
                raise Unsupported(f"{qid} {t}: frozen at their Init value but written elsewhere: {bad}")

        # the mode-change event: compared fields and its reset (from the event's body)
        self.event = None
        for k, e in enumerate(a.event_resets):
            if e["event"] == "mode_change" and k in a.event_flows:
                self.event = (e.get("fields", []), self._event_rows(a.event_flows[k]))

    # ---- helpers on the models
    def _written(self) -> set[str]:
        out = set()
        for q in self.a.product:
            if q.flow is not None:
                out |= {p for p in self.a.state if q.flow.value(p) != p}
        for fl in self.a.event_flows.values():
            out |= {p for p in self.a.state if fl.value(p) != p}
        return out

    def _event_rows(self, flow) -> dict[str, sp.Expr]:
        q = SimpleNamespace(flow=flow, id="event")
        frozen = {p: self.res.values[p] for p in self.constants if p in self.res.values}
        tr = Translator(q, self.a, self.res.values, self.phases[0], frozen)
        rows = {}
        for p in self.a.state:
            text = flow.value(p)
            if text == p or p in self.constants:
                continue
            try:
                rows[p] = sp.sympify(tr.ev(parse(text)))
            except (Unsupported, ParseError) as e:
                raise Unsupported(f"mode-change reset of {p}: {e}")
        if tr.sites:
            raise Unsupported(f"mode-change reset has data-dependent branches: {list(tr.sites)}")
        return rows

    def feature(self, e):
        """Input-only nonlinear terms of e -> their channel symbols (terms of an expanded sum)."""
        if isinstance(e, sp.logic.boolalg.BooleanAtom):
            return e
        if isinstance(e, sp.core.relational.Relational):
            return type(e)(self.feature(e.lhs - e.rhs), 0)
        if isinstance(e, (sp.And, sp.Or, sp.Not)):
            return type(e)(*(self.feature(x) for x in e.args))
        out = sp.Integer(0)
        for t in sp.Add.make_args(sp.expand(e)):
            coeff, rest = t.as_coeff_Mul()
            fs = rest.free_symbols
            if fs and fs <= self.input_syms and not rest.is_Symbol:
                if rest not in self.features:
                    self.features[rest] = _sym(f"w[{len(self.features)}]")
                out += coeff * self.features[rest]
            else:
                out += t
        return out

    # ---- chains: union of the sites of the models of a location group, in evaluation order
    def chain(self, lins: list) -> tuple[list, dict]:
        seq, by_name, rename = [], {}, {}
        for lin in lins:
            ren = {}
            for x in lin.sites:
                text = x.text()
                if x.name in by_name and by_name[x.name][1] != text:
                    ren[x.sym] = _sym(f"{x.name}#{len(seq)}")             # same name, other value
                    seq.append((x, ren))
                elif x.name not in by_name:
                    by_name[x.name] = (len(seq), text)
                    seq.append((x, {}))
            rename[id(lin)] = ren
        return seq, rename

    # ---- build
    def build(self) -> Net:
        a = self.a
        pats = [t.name for t in self.phases]
        uniq = list(dict.fromkeys(pats))
        groups: dict[frozenset, list[str]] = {}
        for q in a.product:
            if q.flow is not None and any((q.id, t) in self.models for t in uniq):
                groups.setdefault(frozenset(q.vectors), []).append(q.id)

        # pass 1: prepared expressions (sites -> registers, input-only terms -> channels)
        chains = {}
        K = 0
        for gk, (vecs, qids) in enumerate(groups.items()):
            for t in uniq:
                lins = [(qid, self.models[(qid, t)]) for qid in qids if (qid, t) in self.models]
                if not lins:
                    continue
                seq, rename = self.chain([l for _, l in lins])
                reg = {}
                steps = []
                for k, (x, ren) in enumerate(seq):
                    sym = ren.get(x.sym, x.sym)
                    sides = []
                    for side, g, v in x.sides():
                        sides.append((side, self.feature(g.xreplace(ren).xreplace(reg)),
                                      self.feature(sp.sympify(v).xreplace(ren).xreplace(reg))))
                    reg[sym] = _sym(f"s[{k}]")
                    steps.append((x.name, sides))
                finals = []
                for qid, lin in lins:
                    sub = {s: reg[s] for s in reg}
                    sub.update({s: reg.get(r, r) for s, r in rename[id(lin)].items()})   # its own sites
                    region = sp.And(*(c for c, _ in lin.region)) if lin.region else sp.true
                    rows = {p: self.feature(sp.sympify(e).xreplace(sub)) for p, e in lin.exprs.items()}
                    finals.append((qid, self.feature(region.xreplace(sub)), rows, lin))
                chains[(gk, t)] = (vecs, steps, finals)
                K = max(K, len(steps))
        ev_rows = {p: self.feature(e) for p, e in self.event[1].items()} if self.event else {}

        # state layout
        mem = list(dict.fromkeys(p for (_, _, fs) in chains.values() for (_, _, _, lin) in fs
                                 for p in lin.states))
        mem += [p for p in ev_rows if p not in mem]
        outs = list(dict.fromkeys(p for (_, _, fs) in chains.values() for (_, _, rows, _) in fs
                                  for p in rows if p not in a.state and p not in mem))
        used_in = set()
        for (_, steps, finals) in chains.values():
            for _, sides in steps:
                for _, g, v in sides:
                    used_in |= (g.free_symbols | sp.sympify(v).free_symbols)
            for _, rg, rows, _ in finals:
                used_in |= rg.free_symbols | set().union(*(e.free_symbols for e in rows.values()))
        for e in ev_rows.values():
            used_in |= e.free_symbols
        inputs = sorted({str(s) for s in used_in if s in self.input_syms} | set(self.modes)
                        | {str(s) for e in self.features for s in e.free_symbols})   # read by a channel
        feats = {str(w): e for e, w in self.features.items()}
        ev_fields = self.event[0] if self.event else []
        names = (mem + outs + [f"prev[{f}]" for f in ev_fields] + [f"s[{k}]" for k in range(K)]
                 + ["phase"] + [f"z[{u}]" for u in inputs] + [f"z[{w}]" for w in feats] + ["c", "mu"])
        col = {nm: i for i, nm in enumerate(names)}
        T = self.T
        steps_max = K + 5
        delta = (T / 4) / (steps_max + 3)
        held = {_sym(u): _sym(f"z[{u}]") / T for u in inputs}
        held.update({w: _sym(f"z[{w}]") / T for w in map(_sym, feats)})
        cols = [_sym(nm) for nm in names]
        cidx = {s: i for i, s in enumerate(cols)}

        def aff(e, what):
            e = sp.sympify(e).xreplace(held)
            row, off = {}, 0.0
            for k, cf in sp.expand(e).as_coefficients_dict().items():
                if k == 1:
                    off += float(cf)
                elif k in cidx:
                    row[cidx[k]] = row.get(cidx[k], 0.0) + float(cf)
                else:
                    raise Unsupported(f"{what}: not affine in the CORA state ({k})")
            return row, off

        def conj(g) -> list[list]:
            g = g.replace(lambda x: isinstance(x, sp.Ne), lambda x: sp.Or(sp.Lt(x.lhs, x.rhs), sp.Gt(x.lhs, x.rhs)))
            if g is sp.true:
                return [[]]
            if g is sp.false:
                return []
            out = []
            for d in sp.Or.make_args(sp.to_dnf(g)):
                atoms = [x for x in sp.And.make_args(d) if x is not sp.true]
                if not any(x is sp.false for x in atoms):
                    out.append(atoms)
            return out

        def guard(tr: Tr, atoms, what):
            for x in atoms:
                if isinstance(x, (sp.StrictLessThan, sp.LessThan)):
                    row, off = aff(x.lhs - x.rhs, what)
                elif isinstance(x, (sp.StrictGreaterThan, sp.GreaterThan)):
                    row, off = aff(x.rhs - x.lhs, what)
                elif isinstance(x, sp.Eq):                  # as two inequalities: CORA's event
                    row, off = aff(x.lhs - x.rhs, what)     # function takes one equality (the clock)
                    tr.A.append(row); tr.b.append(-off)
                    tr.A.append({k: -v for k, v in row.items()}); tr.b.append(off)
                    continue
                else:
                    raise Unsupported(f"{what}: guard atom {x} is not a linear relation")
                tr.A.append(row); tr.b.append(-off)

        def at(tr: Tr, name: str, value: float):          # name = value (equality)
            tr.Ae.append({col[name]: 1.0}); tr.be.append(value)

        def near(tr: Tr, row: dict, value: float):        # |row . v - value| <= 1/2 (integers)
            tr.A.append(dict(row)); tr.b.append(value + 0.5)
            tr.A.append({k: -v for k, v in row.items()}); tr.b.append(-(value - 0.5))

        def setrow(tr: Tr, name: str, row: dict, off: float = 0.0):
            tr.R[col[name]] = row
            if off:
                tr.r[col[name]] = off

        zin = lambda u: {col[f"z[{u}]"]: 1.0 / T}         # u_k = z/T at the call

        # locations
        locs: list[tuple[str, str]] = []
        trans: list[Tr] = []

        def loc(name, kind):
            locs.append((name, kind))
            return len(locs) - 1

        hold = {qid: loc(f"H:{qid}", "hold") for _, qids in groups.items() for qid in qids}
        mc = {t: loc(f"MC:{t}", "step") for t in uniq} if self.event else {}
        rs = {t: loc(f"R:{t}", "step") for t in uniq} if self.event else {}
        dm = {t: loc(f"DM:{t}", "step") for t in uniq}
        e0 = {}
        for (gk, t), (vecs, steps, finals) in chains.items():
            e0[(gk, t)] = [loc(f"E:g{gk}:{t}:{k}", "step") for k in range(len(steps) + 1)]

        mu_reset = lambda tr: setrow(tr, "mu", {})
        # hold -> phase pattern
        L = len(self.phases)
        for qid, h in hold.items():
            for j, t in enumerate(self.phases):
                tr = Tr(h, mc[t.name] if self.event else dm[t.name], f"call, phase {j}: {t.name}")
                at(tr, "c", T)
                near(tr, {col["phase"]: 1.0}, float(j))
                setrow(tr, "phase", {}, float((j + 1) % L))
                setrow(tr, "c", {})
                mu_reset(tr)
                trans.append(tr)
        # mode-change check and reset
        if self.event:
            fields, _ = self.event
            for t in uniq:
                upd = lambda tr: [setrow(tr, f"prev[{f}]", zin(f)) for f in fields]
                for f in fields:                            # changed: some field differs
                    for sgn in (1.0, -1.0):
                        tr = Tr(mc[t], rs[t], f"mode changed: {f}")
                        at(tr, "mu", delta)
                        d = {**{k: sgn * v for k, v in zin(f).items()}, col[f"prev[{f}]"]: -sgn}
                        tr.A.append({k: -v for k, v in d.items()}); tr.b.append(-0.5)   # sgn*(u - p) >= 1/2
                        upd(tr); mu_reset(tr)
                        trans.append(tr)
                tr = Tr(mc[t], dm[t], "mode unchanged")
                at(tr, "mu", delta)
                for f in fields:
                    near(tr, {**zin(f), col[f"prev[{f}]"]: -1.0}, 0.0)
                upd(tr); mu_reset(tr)
                trans.append(tr)
                tr = Tr(rs[t], dm[t], "mode-change reset")
                at(tr, "mu", delta)
                for p, e in ev_rows.items():
                    if p in col:
                        row, off = aff(e, f"reset {p}")
                        setrow(tr, p, row, off)
                mu_reset(tr)
                trans.append(tr)
        # dispatch on the mode vector
        fields = a.domain.fields
        for (gk, t), (vecs, steps, finals) in chains.items():
            for v in sorted(vecs):
                tr = Tr(dm[t], e0[(gk, t)][0], "mode " + ", ".join(f"{f}={x}" for f, x in zip(fields, v)))
                at(tr, "mu", delta)
                for path, f, x in zip(self.modes, fields, v):
                    near(tr, zin(path), self.mode_values[path][x])
                mu_reset(tr)
                trans.append(tr)
        # sites and final updates
        for (gk, t), (vecs, steps, finals) in chains.items():
            es = e0[(gk, t)]
            for k, (name, sides) in enumerate(steps):
                for side, g, v in sides:
                    for part in conj(g):
                        tr = Tr(es[k], es[k + 1], f"{name}={side}")
                        at(tr, "mu", delta)
                        guard(tr, part, f"{name}={side}")
                        row, off = aff(v, f"{name}={side} value")
                        setrow(tr, f"s[{k}]", row, off)
                        mu_reset(tr)
                        trans.append(tr)
            for qid, region, rows, lin in finals:
                for part in conj(region):
                    tr = Tr(es[-1], hold[qid], f"update {qid} {t}")
                    at(tr, "mu", delta)
                    guard(tr, part, f"region of {qid}")
                    for p in mem + outs:
                        if p in rows:
                            r, off = aff(rows[p], f"{qid} {t}: {p}")
                            setrow(tr, p, r, off)
                    for nm in names:
                        if nm.startswith("z[") or nm.startswith("s["):
                            setrow(tr, nm, {})
                    mu_reset(tr)
                    trans.append(tr)

        bad = [t.label for t in trans if len(t.Ae) != 1]
        if bad:
            raise Unsupported(f"guards with other than one equality (CORA events): {bad[:5]}")
        x0 = [0.0] * len(names)
        for p in mem:
            x0[col[p]] = float(self.res.values.get(p, 0.0))
        x0[col["phase"]] = 1.0 % L                          # the first call is step 1
        x0[col["c"]] = T / 4
        start = hold.get(a.base, next(iter(hold.values())))
        return Net(names, mem, outs, list(self.modes), inputs, feats, T, delta, pats, locs, trans,
                   start, x0, hold, self.notes)


def network(res: LTIResult, mode_values: dict[str, dict[str, float]]) -> Net:
    return _Builder(res, mode_values).build()


# ---------------------------------------------------------------- CORA objects (MATLAB)
_ENGINE = None


def engine():
    """One MATLAB session per process, with CORA on the path."""
    global _ENGINE
    if _ENGINE is None:
        import matlab.engine
        if not (CORA_ROOT / "hybridDynamics").is_dir():
            raise RuntimeError(f"CORA not found at {CORA_ROOT} (set HA_EXTRACT_CORA)")
        _ENGINE = matlab.engine.start_matlab("-nodesktop -nosplash")
        _ENGINE.addpath(_ENGINE.genpath(str(CORA_ROOT)), nargout=0)
    return _ENGINE


def mat(rows, ncols: int):
    import matlab
    return matlab.double(rows) if rows else matlab.double(size=(0, ncols))


def col(v):
    import matlab
    return matlab.double([[x] for x in v]) if v else matlab.double(size=(0, 1))


_BUILD = r"""
n = {p}n; m = {p}m;
{p}sys = linearSys(sparse(n,n), sparse({p}Bi, {p}Bj, 1, n, m), full(sparse({p}Ci, 1, 1, n, 1)));
invH = polytope(full(sparse(1, {p}iC, 1, 1, n)), {p}T);
invM = polytope(full(sparse(1, {p}iMu, 1, 1, n)), {p}d);
ntr = size({p}TR, 1);
for k = 1:ntr
  s = {p}GAs(k):{p}GAe(k); A = full(sparse({p}GA(s,1), {p}GA(s,2), {p}GA(s,3), {p}GAn(k), n));
  s = {p}GBs(k):{p}GBe(k); b = {p}GB(s); b = b(:);
  s = {p}EAs(k):{p}EAe(k); Ae = full(sparse({p}EA(s,1), {p}EA(s,2), {p}EA(s,3), {p}EAn(k), n));
  s = {p}EBs(k):{p}EBe(k); be = {p}EB(s); be = be(:);
  g = polytope(A, b, Ae, be);
  R = speye(n); s = {p}RRs(k):{p}RRe(k); R({p}RR(s), :) = 0;
  s = {p}RVs(k):{p}RVe(k); R = R + sparse({p}RV(s,1), {p}RV(s,2), {p}RV(s,3), n, n);
  s = {p}RCs(k):{p}RCe(k); c = full(sparse({p}RC(s,1), 1, {p}RC(s,2), n, 1));
  trs(k) = transition(g, linearReset(R, [], c), {p}TR(k,2));
end
nl = numel({p}names);
locs(nl) = location();
for i = 1:nl
  idx = find({p}TR(:,1) == i);
  if {p}kind(i) == 1, inv = invH; else, inv = invM; end
  locs(i) = location({p}names{{i}}, inv, trs(idx), {p}sys);
end
{p}HA = hybridAutomaton(locs);
clear trs locs invH invM A b Ae be g R c s idx k i n m ntr nl inv
"""


class CoraBuilder:
    """Creates the CORA objects in the MATLAB session from a Net: the numbers are handed over
    as a few tables, the objects are made by one MATLAB loop. Objects live in the session's
    workspace under `prefix`."""
    _count = 0

    def __init__(self, eng):
        self.eng = eng
        CoraBuilder._count += 1
        self.prefix = f"ha{CoraBuilder._count}_"

    def _put(self, name: str, value) -> None:
        self.eng.workspace[self.prefix + name] = value

    def build(self, net: Net) -> str:
        import matlab
        n, m = net.n, len(net.channels)
        zc = [net.col(f"z[{u}]") + 1 for u in net.channels]
        self._put("n", float(n)); self._put("m", float(m))
        self._put("Bi", matlab.double([float(i) for i in zc]))
        self._put("Bj", matlab.double([float(j + 1) for j in range(m)]))
        self._put("Ci", matlab.double([float(net.col("c") + 1), float(net.col("mu") + 1)]))
        self._put("iC", float(net.col("c") + 1)); self._put("iMu", float(net.col("mu") + 1))
        self._put("T", net.T); self._put("d", net.delta)
        tables = {k: [] for k in ("GA", "GB", "EA", "EB", "RR", "RV", "RC")}
        ranges = {k: ([], []) for k in tables}
        counts = {"GAn": [], "EAn": []}
        TR = []
        for tr in net.trans:
            TR.append([float(tr.src + 1), float(tr.dst + 1)])
            parts = {
                "GA": [[float(i + 1), float(j + 1), v] for i, row in enumerate(tr.A) for j, v in row.items()],
                "GB": [[float(x)] for x in tr.b],
                "EA": [[float(i + 1), float(j + 1), v] for i, row in enumerate(tr.Ae) for j, v in row.items()],
                "EB": [[float(x)] for x in tr.be],
                "RR": [[float(i + 1)] for i in tr.R],
                "RV": [[float(i + 1), float(j + 1), v] for i, row in tr.R.items() for j, v in row.items()],
                "RC": [[float(i + 1), v] for i, v in tr.r.items()],
            }
            for k, rows in parts.items():
                start = len(tables[k]) + 1
                tables[k] += rows
                ranges[k][0].append(float(start)); ranges[k][1].append(float(start + len(rows) - 1))
            counts["GAn"].append(float(len(tr.A))); counts["EAn"].append(float(len(tr.Ae)))
        widths = {"GA": 3, "GB": 1, "EA": 3, "EB": 1, "RR": 1, "RV": 3, "RC": 2}
        for k, rows in tables.items():
            self._put(k, mat(rows, widths[k]))
            self._put(k + "s", matlab.double(ranges[k][0])); self._put(k + "e", matlab.double(ranges[k][1]))
        for k, v in counts.items():
            self._put(k, matlab.double(v))
        self._put("TR", mat(TR, 2))
        self._put("names", [nm for nm, _ in net.locs])
        self._put("kind", matlab.double([1.0 if kd == "hold" else 2.0 for _, kd in net.locs]))
        self.eng.eval(_BUILD.format(p=self.prefix), nargout=0)
        for k in list(tables) + [k + s for k in tables for s in "se"] + list(counts) + ["TR", "kind"]:
            self.eng.eval(f"clear {self.prefix}{k}", nargout=0)
        return f"{self.prefix}HA"
