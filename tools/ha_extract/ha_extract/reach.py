"""Reachable sets of the closed loop (controller + plant) for one mode vector, with CORA.

The simulation automaton (cora.network(..., plant=...)) runs a call as a chain of micro steps, one
per saturation / branch site, so every side of every site is available. For reachability that chain
would split the set at every site of every call. This module builds the *reach view* of the same
extracted models instead, for one mode vector and with every site on its nominal side
(lti.Linear.linear_side: saturations unsaturated, wraps not wrapping, data-dependent ifs on their
else side). Then a call is one affine map and the automaton is small:

    locations   H_j, j = phase of the next call (call k uses rate pattern j = k mod L), and H_start
                before the first call; the flow is the same everywhere:
                  plant'  = findeoms h(plant, G @ outputs)          (plant.linear_actuator)
                  zeta'   = grad n(plant) . plant'                   (tracked nonlinear terms)
                  c'      = 1,   everything else 0
    transitions H_j -> H_{j+1}, guard c = T and the region of the location q the call takes
                (thrust == 0 or not), reset = the nominal map of (q, pattern j) composed with the
                gyro filter's update; the first call also applies the mode-change reset
                (controllerPidReinitialize), since the previous mode starts at 0.

Terms that are nonlinear in the plant state (body-frame rotations such as v_x cos(yaw)) are not
resets CORA can take linearly; each distinct term n(plant) is a state zeta of its own, kept equal
to n(plant) by its flow grad n . h. Every reset is then linear in the reach state.

What makes the result sound for the C code, and is checked on the computed sets (check_sets):
  - every site stays on its nominal side, in every call (the set before the call lies inside the
    side's guard);
  - every motor command stays in [lo, hi] of plant.linear_actuator, where the linear thrust
    relation is exact up to the chain's integer truncations;
  - each call's set lies inside one location region (no set straddles thrust == 0).
A violation is reported, not hidden: the guards themselves carry only the regions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import sympy as sp

from ha_extract import plant as pl
from ha_extract.cora import _Builder, _sym
from ha_extract.lti import LTIResult, Unsupported

EPS = 0.5          # margin of an equality region (thrust == 0): |e| <= EPS; its complement |e| >= EPS


@dataclass
class Constraint:
    row: dict[int, float]                 # row . x + off <= 0
    off: float
    text: str


@dataclass
class RTr:
    src: int
    dst: int
    label: str
    guard: list[Constraint]               # with c = T
    reset: dict[int, tuple[dict[int, float], float]]   # x+_i = row . x + off (rows not listed: kept)
    checks: list[Constraint]              # must hold on the whole set before the call


@dataclass
class ReachNet:
    names: list[str]
    plant: pl.Plant
    actuator: dict
    vector: tuple
    setpoint: dict[str, float]
    T: float
    phases: list[str]
    zeta: dict[str, sp.Expr]              # zeta name -> n(plant)
    flow: dict[str, sp.Expr]              # state name -> flow expression (others 0)
    locs: list[str]
    start: int
    trans: list[RTr]
    x0: list[float]
    notes: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.names)

    def col(self, name: str) -> int:
        return self.names.index(name)

    def motor_rows(self) -> list[dict[int, float]]:
        """Each motor's command as a row over the state (the outputs through the mixer)."""
        cols = [self.col(r) for r in self.plant.registers]
        return [{c: m for c, m in zip(cols, row) if m} for row in self.actuator["mixer"]]


def _atoms(g) -> list[list]:
    """DNF of a guard as lists of atoms."""
    g = sp.sympify(g)
    if g is sp.true:
        return [[]]
    if g is sp.false:
        return []
    return [[x for x in sp.And.make_args(d) if x is not sp.true] for d in sp.Or.make_args(sp.to_dnf(g))]


def hover_point(plant: pl.Plant, position=(0.0, 0.0, 0.5)) -> tuple[list[float], list[float]]:
    """Plant state at rest at `position` (firmware frame, level, yaw 0) and the controller outputs
    (thrust, roll, pitch, yaw) that hold it there through the linear actuator: thrust = m g / G_43."""
    G = pl.linear_actuator(plant)["G"]
    thrust = plant.params["m"] * plant.params["g"] / G[3][0]
    return plant.hover(position), [thrust, 0.0, 0.0, 0.0]


def build(res: LTIResult, mode_values: dict[str, dict[str, float]], plant: pl.Plant, vector: tuple,
          setpoint: dict[str, float], linear_at: tuple | None = None) -> ReachNet:
    """The reach view of the closed loop for mode vector `vector` (field values in the order of
    the automaton's domain) and constant exogenous inputs `setpoint` (C path -> value; the mode
    fields are taken from `vector`).

    linear_at = (plant state x*, outputs u*) (see hover_point): the plant side is linearized there
    instead: the findeoms flow f(x, G u) by its first-order Taylor expansion at (x*, u*), and every
    term of the controller's inputs that is nonlinear in the plant state (the body-frame rotations)
    by its expansion at x*; no zeta states are needed then."""
    B = _Builder(res, mode_values, plant)
    a = res.automaton
    paths = a.domain.c_paths()
    qids = [q.id for q in a.product if vector in q.vectors and q.flow is not None]
    if not qids:
        raise Unsupported(f"no location of mode vector {vector}")
    pats = [t.name for t in B.phases]
    L = len(pats)
    models = {(q, t): B.models[(q, t)] for q in qids for t in set(pats) if (q, t) in B.models}
    act = pl.linear_actuator(plant)

    # ---- values of the C inputs: mode fields, setpoint constants, sensors of the plant
    psym = {x: _sym(f"plant.{x}") for x in plant.states}
    psub = {sp.Symbol(x, real=True): psym[x] for x in plant.states}
    val: dict[sp.Symbol, sp.Expr] = {}
    filt_rows: dict[str, sp.Expr] = {}
    inputs = sorted(set(a.inputs) | {u for lin in models.values() for u in lin.inputs})
    for u in inputs:
        if u in plant.sensors:
            raw = plant.sensors[u].xreplace(psub)
            if u in plant.filters:
                c = plant.filters[u]
                d1, d2 = _sym(f"lpf[{u}].d1"), _sym(f"lpf[{u}].d2")
                d0 = raw - c["a1"] * d1 - c["a2"] * d2
                val[_sym(u)] = c["b0"] * d0 + c["b1"] * d1 + c["b2"] * d2
                filt_rows[f"lpf[{u}].d1"], filt_rows[f"lpf[{u}].d2"] = d0, d1
            else:
                val[_sym(u)] = raw
        elif u in paths:
            x = vector[paths.index(u)]
            val[_sym(u)] = sp.Float(mode_values[u][x])
        else:
            val[_sym(u)] = sp.Float(setpoint.get(u, 0.0))

    locs = [f"H{j}" for j in range(L)] + ["H_start"]
    start_loc = len(locs) - 1

    # ---- the nominal map and the constraints of each (location, pattern)
    def nominal(lin):
        sub, checks = {}, []
        for x in lin.sites:
            side = next(s for s in x.sides() if s[0] in ("linear", "false"))
            checks.append((side[1].xreplace(sub), f"{x.name} on its {side[0]} side"))
            v = x.arg if x.kind in ("sat", "wrap") else x.b
            sub[x.sym] = v.xreplace(sub)
        rows = lin.linear_side()
        region = [(c.xreplace(sub), t) for c, t in lin.region]
        return rows, region, checks

    ev_rows = {}
    if B.event:
        fields, ev = B.event
        changed = any(float(mode_values[f][vector[paths.index(f)]]) != 0.0 for f in fields)
        if changed:                       # prev registers start at 0: the first call resets
            ev_rows = {_sym(p): e.xreplace(val) for p, e in ev.items()}

    # ---- state layout
    ctrl = list(dict.fromkeys(p for lin in models.values() for p in list(lin.states) + list(lin.outputs)
                              if p in lin.exprs or p in lin.states))
    ctrl += [r for r in plant.registers if r not in ctrl]
    ctrl += [str(s) for s in ev_rows if str(s) not in ctrl]
    names = ctrl + [f"plant.{x}" for x in plant.states] + list(filt_rows)
    zeta: dict[sp.Expr, str] = {}

    xstar = {psym[x]: float(v) for x, v in zip(plant.states, linear_at[0])} if linear_at else None

    def lin_in_state(e, what):
        """Replace plant-nonlinear terms by zeta states (or, with linear_at, by their first-order
        expansion at x*); return the affine expression."""
        e = sp.expand(sp.sympify(e))
        out = sp.Integer(0)
        pset = set(psym.values())
        for t in sp.Add.make_args(e):
            coeff, rest = t.as_coeff_Mul()
            fs = rest.free_symbols
            if fs and fs <= pset and not rest.is_Symbol and xstar is not None:
                lin = rest.xreplace(xstar) + sum(sp.diff(rest, v).xreplace(xstar) * (v - xstar[v]) for v in fs)
                out += coeff * sp.expand(lin)
            elif fs and fs <= pset and not rest.is_Symbol:
                if rest not in zeta:
                    zeta[rest] = f"zeta[{len(zeta)}]"
                out += coeff * _sym(zeta[rest])
            elif any(s in pset for s in fs) and not rest.is_Symbol:
                raise Unsupported(f"{what}: term {t} mixes the plant nonlinearly with other states")
            else:
                out += t
        return out

    # ---- pass 1: every transition symbolically (rows, region, checks over the reach state)
    sym_trans = []
    for j in range(L):
        t = pats[j]
        for first in (False, True):
            if first and j != 1 % L:
                continue
            for q in qids:
                if (q, t) not in models:
                    continue
                rows, region, checks = nominal(models[(q, t)])
                rows = {p: sp.sympify(e).xreplace(val) for p, e in rows.items()}
                rows.update(filt_rows)
                region = [(c.xreplace(val), txt) for c, txt in region]
                checks = [(c.xreplace(val), txt) for c, txt in checks]
                if first and ev_rows:            # the mode-change reset runs before the update
                    rows = {p: e.xreplace(ev_rows) for p, e in rows.items()}
                    for sym, e in ev_rows.items():
                        rows.setdefault(str(sym), e)
                    region = [(c.xreplace(ev_rows), txt) for c, txt in region]
                    checks = [(c.xreplace(ev_rows), txt) for c, txt in checks]
                label = f"call j={j} {t} -> {q}" + (" (first call: mode-change reset)" if first and ev_rows else "")
                sym_trans.append((start_loc if first else j, (j + 1) % L, label, q, t, rows, region, checks))

    def relations(c):
        c = c.replace(lambda x: isinstance(x, sp.Ne), lambda x: sp.Or(sp.Lt(x.lhs, x.rhs), sp.Gt(x.lhs, x.rhs)))
        return [x for atoms in _atoms(c) for x in atoms]

    for _, _, label, q, t, rows, region, checks in sym_trans:     # collect the zeta terms
        for p, e in rows.items():
            lin_in_state(e, f"{label}: {p}")
        for c, txt in region + checks:
            for x in relations(c):
                lin_in_state(x.lhs - x.rhs, txt)

    names += list(zeta.values()) + ["c"]
    col = {nm: i for i, nm in enumerate(names)}

    def aff(e, what) -> tuple[dict[int, float], float]:
        e = lin_in_state(sp.sympify(e), what)
        row, off = {}, 0.0
        for k, cf in sp.expand(e).as_coefficients_dict().items():
            if k == 1:
                off += float(cf)
            elif k.is_Symbol and str(k) in col:
                row[col[str(k)]] = row.get(col[str(k)], 0.0) + float(cf)
            else:
                raise Unsupported(f"{what}: not affine in the reach state ({k})")
        return row, off

    def constraints(g, what, margin: bool) -> list[list[Constraint]]:
        """DNF of g as lists of closed constraints row . x + off <= 0. With margin, an
        equality e == 0 becomes |e| <= EPS and a strict e < 0 becomes e <= -EPS (so e != 0
        is |e| >= EPS)."""
        g = g.replace(lambda x: isinstance(x, sp.Ne),
                      lambda x: sp.Or(sp.Lt(x.lhs, x.rhs), sp.Gt(x.lhs, x.rhs)))
        out = []
        for atoms in _atoms(g):
            cs = []
            for x in atoms:
                if isinstance(x, sp.Eq):
                    row, off = aff(x.lhs - x.rhs, what)
                    m = EPS if margin else 0.0
                    cs.append(Constraint(row, off - m, f"{what}: {x} (<=)"))
                    cs.append(Constraint({k: -v for k, v in row.items()}, -off - m, f"{what}: {x} (>=)"))
                    continue
                if isinstance(x, (sp.StrictLessThan, sp.LessThan)):
                    row, off = aff(x.lhs - x.rhs, what)
                elif isinstance(x, (sp.StrictGreaterThan, sp.GreaterThan)):
                    row, off = aff(x.rhs - x.lhs, what)
                else:
                    raise Unsupported(f"{what}: atom {x} is not a linear relation")
                strict = isinstance(x, (sp.StrictLessThan, sp.StrictGreaterThan))
                cs.append(Constraint(row, off + (EPS if margin and strict else 0.0), f"{what}: {x}"))
            out.append(cs)
        return out

    # ---- pass 2: numbers
    trans: list[RTr] = []
    for src, dst, label, q, t, rows, region, checks in sym_trans:
        reset = {col[p]: aff(e, f"{label}: reset {p}") for p, e in rows.items()}
        reset[col["c"]] = ({}, 0.0)
        chk = []
        for c, txt in checks:
            dnf = constraints(c, txt, margin=False)
            if len(dnf) != 1:
                raise Unsupported(f"{label}: nominal side of {txt} is not one convex set")
            chk += dnf[0]
        reg = sp.And(*(c for c, _ in region)) if region else sp.true
        for k, part in enumerate(constraints(reg, f"region {q}", margin=True)):
            trans.append(RTr(src, dst, label + (f" [{k}]" if k else ""), part, reset, chk))

    # ---- flow
    hold_u = [sum(act["G"][i][k] * _sym(plant.registers[k]) for k in range(4)) for i in range(4)]
    us = sp.symbols(pl.INPUTS, real=True)
    xs = sp.symbols(pl.STATES, real=True)
    usub = dict(zip(us, hold_u))
    fp = [e.xreplace(usub).xreplace(psub) for e in plant.rhs]
    if linear_at:                         # first-order expansion at (x*, u*)
        at = dict(xstar)
        at.update({_sym(r): float(v) for r, v in zip(plant.registers, linear_at[1])})
        fp = [sp.expand(e.xreplace(at) + sum(sp.diff(e, v).xreplace(at) * (v - at[v])
                                             for v in e.free_symbols if v in at)) for e in fp]
        f0 = max(abs(float(e.xreplace(at))) for e in fp)
        if f0 > 1e-9:
            raise Unsupported(f"linear_at is not an equilibrium of the plant (|f| = {f0})")
    flow = {f"plant.{x}": e for x, e in zip(plant.states, fp)}
    for ex, zn in zeta.items():
        flow[zn] = sp.expand(sum(sp.diff(ex, psym[x]) * f for x, f in zip(plant.states, fp)))
    flow["c"] = sp.Integer(1)

    # ---- initial point (the centre of the initial set; the set is made in initial_set)
    x0 = [0.0] * len(names)
    for p in ctrl:
        x0[col[p]] = float(res.values.get(p, 0.0))
    x0[col["c"]] = B.T / 2
    notes = [f"{len(qids)} locations of the mode vector, {len(zeta)} tracked nonlinear terms"]
    net = ReachNet(names, plant, act, vector, dict(setpoint), B.T, pats,
                   {zn: ex for ex, zn in zeta.items()}, flow, locs, start_loc, trans, x0, notes)
    return net


def point(net: ReachNet, xp: list[float]) -> list[float]:
    """The reach state for plant state xp (zeta = n(xp), the rest from x0)."""
    x = list(net.x0)
    sub = {}
    for name, v in zip(net.plant.states, xp):
        x[net.col(f"plant.{name}")] = float(v)
        sub[_sym(f"plant.{name}")] = float(v)
    for zn, ex in net.zeta.items():
        x[net.col(zn)] = float(ex.xreplace(sub))
    return x


# ---------------------------------------------------------------- CORA objects
_BUILD = r"""
n = {p}n;
{p}sys = nonlinearSys('{sysname}', @{flow}, n, 1);
inv = polytope(full(sparse(1, {p}iC, 1, 1, n)), {p}T);
for k = 1:size({p}TR, 1)
  s = {p}GAs(k):{p}GAe(k); A = full(sparse({p}GA(s,1), {p}GA(s,2), {p}GA(s,3), {p}GAn(k), n));
  s = {p}GBs(k):{p}GBe(k); b = {p}GB(s); b = b(:);
  g = polytope(A, b, full(sparse(1, {p}iC, 1, 1, n)), {p}T);
  R = speye(n); s = {p}RRs(k):{p}RRe(k); R({p}RR(s), :) = 0;
  s = {p}RVs(k):{p}RVe(k); R = R + sparse({p}RV(s,1), {p}RV(s,2), {p}RV(s,3), n, n);
  s = {p}RCs(k):{p}RCe(k); c = full(sparse({p}RC(s,1), 1, {p}RC(s,2), n, 1));
  trs(k) = transition(g, linearReset(full(R), zeros(n, 1), c), {p}TR(k,2));
end
for i = 1:numel({p}names)
  idx = find({p}TR(:,1) == i);
  if isempty(idx), t = transition(); t(1) = []; else, t = trs(idx); end
  locs(i) = location({p}names{{i}}, inv, t, {p}sys);
end
{p}HA = hybridAutomaton('{sysname}HA', locs);
clear trs locs inv A b g R c s idx k i n t
"""


def flow_function(net: ReachNet, directory) -> str:
    """The hold flow as a MATLAB function CORA can differentiate symbolically (plain arithmetic
    and trigonometry; dx starts as 0*x so a symbolic x gives a symbolic dx)."""
    import hashlib
    from ha_extract.plant import _mcode
    names = {_sym(nm): f"x({i + 1})" for i, nm in enumerate(net.names)}
    lines = [f"dx({net.col(nm) + 1}) = {_mcode(e, names)};" for nm, e in net.flow.items()]
    text = ("function dx = NAME(x, u)\n% reach view hold flow (generated by ha_extract.reach)\n"
            "dx = 0*x;\n" + "\n".join(lines) + "\nend\n")
    name = "reach_hold_" + hashlib.sha1(text.encode()).hexdigest()[:10]
    directory.mkdir(parents=True, exist_ok=True)
    f = directory / f"{name}.m"
    if not f.exists():
        f.write_text(text.replace("NAME", name))
    return name


class CoraReach:
    """The reach view as a CORA hybridAutomaton in the MATLAB session (workspace prefix rv<k>_)."""
    _count = 0

    def __init__(self, eng):
        self.eng = eng
        CoraReach._count += 1
        self.p = f"rv{CoraReach._count}_"

    def build(self, net: ReachNet) -> str:
        import matlab
        from ha_extract.closed_loop import M_DIR
        from ha_extract.cora import mat
        flow = flow_function(net, M_DIR)
        self.eng.addpath(str(M_DIR), nargout=0)
        self.eng.eval("rehash;", nargout=0)
        put = lambda k, v: self.eng.workspace.__setitem__(self.p + k, v)
        put("n", float(net.n)); put("iC", float(net.col("c") + 1)); put("T", net.T)
        tables = {k: [] for k in ("GA", "GB", "RR", "RV", "RC")}
        ranges = {k: ([], []) for k in tables}
        GAn, TR = [], []
        for tr in net.trans:
            TR.append([float(tr.src + 1), float(tr.dst + 1)])
            parts = {
                "GA": [[float(i + 1), float(j + 1), v] for i, c in enumerate(tr.guard) for j, v in c.row.items()],
                "GB": [[-c.off] for c in tr.guard],
                "RR": [[float(i + 1)] for i in tr.reset],
                "RV": [[float(i + 1), float(j + 1), v] for i, (row, _) in tr.reset.items() for j, v in row.items()],
                "RC": [[float(i + 1), off] for i, (_, off) in tr.reset.items() if off],
            }
            for k, rows in parts.items():
                s = len(tables[k]) + 1
                tables[k] += rows
                ranges[k][0].append(float(s)); ranges[k][1].append(float(s + len(rows) - 1))
            GAn.append(float(len(tr.guard)))
        widths = {"GA": 3, "GB": 1, "RR": 1, "RV": 3, "RC": 2}
        for k, rows in tables.items():
            put(k, mat(rows, widths[k]))
            put(k + "s", matlab.double(ranges[k][0])); put(k + "e", matlab.double(ranges[k][1]))
        put("GAn", matlab.double(GAn)); put("TR", mat(TR, 2)); put("names", list(net.locs))
        self.eng.eval(_BUILD.format(p=self.p, flow=flow, sysname=f"{self.p}hold"), nargout=0)
        return f"{self.p}HA"


def simulate(eng, var: str, net: ReachNet, x0: list[float], calls: int, rel_tol: float = 1e-10) -> list[dict]:
    """CORA's simulate of the reach view from one point: per call, the state right after it
    (plant at the call, controller after it) and the location it enters."""
    from ha_extract.cora import col
    p = var + "_s"
    eng.workspace[p + "x0"] = col(x0)
    eng.eval(f"[{p}t, {p}x, {p}l] = simulate({var}, struct('x0', {p}x0, 'startLoc', {net.start + 1}, "
             f"'finalLoc', 0, 'tStart', 0, 'tFinal', {calls * net.T!r}, 'RelTol', {rel_tol!r}, "
             f"'AbsTol', {rel_tol * 1e-2!r}));"
             f"{p}i = find(diff({p}l) ~= 0) + 1; {p}X = {p}x(:, {p}i); {p}tt = {p}t({p}i); {p}L = {p}l({p}i);",
             nargout=0, stdout=__import__('io').StringIO())
    X = [list(r) for r in eng.workspace[p + "X"]]
    tt = eng.workspace[p + "tt"]
    L = eng.workspace[p + "L"]
    tt = [tt] if isinstance(tt, float) else list(tt[0])
    L = [L] if isinstance(L, float) else list(L[0])
    out = []
    for k in range(len(tt)):
        out.append({"k": k + 1, "t": tt[k], "location": net.locs[int(L[k]) - 1],
                    "x": [X[i][k] for i in range(net.n)]})
    eng.eval(f"clear {p}t {p}x {p}l {p}i {p}X {p}tt {p}L", nargout=0)
    return out


# ---------------------------------------------------------------- initial set, reach, checks
def initial_set(net: ReachNet, xp: list[float], radius: dict[str, float]) -> tuple[list[float], list[list[float]]]:
    """Zonotope (centre, generators as columns) of the reach state for the plant box
    xp +- radius (by findeoms state name). Each zeta = n(plant) gets the Jacobian image of the
    box and an independent generator bounding the second-order remainder:
    |n(x) - n(c) - J (x - c)| <= 1/2 sum_ij max|H_ij| r_i r_j over the box (mpmath interval
    arithmetic)."""
    import mpmath
    c = point(net, xp)
    unc = [(x, r) for x, r in radius.items() if r > 0]
    cols = []
    box = {}
    for x, r in unc:
        i = net.plant.states.index(x)
        box[_sym(f"plant.{x}")] = mpmath.iv.mpf([xp[i] - r, xp[i] + r])
    centre = {_sym(f"plant.{x}"): xp[net.plant.states.index(x)] for x in net.plant.states}
    for x, r in unc:
        g = [0.0] * net.n
        g[net.col(f"plant.{x}")] = r
        s = _sym(f"plant.{x}")
        for zn, ex in net.zeta.items():
            g[net.col(zn)] = float(sp.diff(ex, s).xreplace(centre)) * r
        cols.append(g)
    ivmod = [{"sin": mpmath.iv.sin, "cos": mpmath.iv.cos, "tan": mpmath.iv.tan}, "math"]
    for zn, ex in net.zeta.items():
        rem = 0.0
        syms = [s for s in box if s in ex.free_symbols]
        for a in syms:
            for b in syms:
                h = sp.diff(ex, a, b)
                if h == 0:
                    continue
                v = sp.lambdify(list(box), h, ivmod)(*box.values())
                hmax = max(abs(float(v.a)), abs(float(v.b))) if hasattr(v, "a") else abs(float(v))
                rem += hmax * (float(box[a].delta) / 2) * (float(box[b].delta) / 2) / 2
        if rem > 0:
            g = [0.0] * net.n
            g[net.col(zn)] = rem * (1 + 1e-9)          # outward for the float sum
            cols.append(g)
    return c, cols


_REACH = r"""
{p}p = struct('R0', zonotope({p}c, {p}G), 'startLoc', {start}, 'finalLoc', 0, 'tStart', 0, 'tFinal', {tf});
{p}o = struct('alg', 'lin', 'tensorOrder', 2, 'timeStep', {dt}, 'taylorTerms', {taylor}, ...
             'zonotopeOrder', {order}, 'guardIntersect', '{gi}', 'enclose', {{{{'box', 'pca'}}}}, ...
             'guardOrder', {gorder}, 'verbose', false);
{p}tic = tic; {p}R = reach({ha}, {p}p, {p}o); {p}time = toc({p}tic);
{p}nv = numel({p}R); {p}loc = zeros(1, {p}nv); {p}par = zeros(1, {p}nv); {p}t0 = zeros(1, {p}nv);
{p}lo = zeros({n}, {p}nv); {p}hi = zeros({n}, {p}nv); {p}tlo = zeros({n}, {p}nv); {p}thi = zeros({n}, {p}nv);
{p}nset = zeros(1, {p}nv);
for i = 1:{p}nv
  {p}loc(i) = {p}R(i).loc; {p}par(i) = {p}R(i).parent; {p}t0(i) = {p}R(i).timePoint.time{{1}};
  I = interval({p}R(i).timePoint.set{{1}}); {p}lo(:, i) = infimum(I); {p}hi(:, i) = supremum(I);
  J = I;
  for k = 1:numel({p}R(i).timeInterval.set)
    J = J | interval({p}R(i).timeInterval.set{{k}});
  end
  {p}tlo(:, i) = infimum(J); {p}thi(:, i) = supremum(J);
  {p}nset(i) = numel({p}R(i).timeInterval.set);
end
"""

_CHECK = r"""
% sup over the sets of visit i that reach c = T (the states a call can start from) of each row
{p}sup = -inf(size({p}A, 1), {p}nv);
for i = 1:{p}nv
  S = {p}R(i).timeInterval.set;
  for k = 1:numel(S)
    Ic = interval(project(S{{k}}, {ic}));
    if supremum(Ic) >= {T} - 1e-12
      for r = 1:size({p}A, 1)
        {p}sup(r, i) = max({p}sup(r, i), supportFunc(S{{k}}, {p}A(r, :)', 'upper'));
      end
    end
  end
end
% the motor commands over every set of the visit (outputs are constant while holding)
{p}msup = -inf(4, {p}nv); {p}minf = inf(4, {p}nv);
for i = 1:{p}nv
  S = {p}R(i).timeInterval.set;
  for k = 1:numel(S)
    for r = 1:4
      {p}msup(r, i) = max({p}msup(r, i), supportFunc(S{{k}}, {p}M(r, :)', 'upper'));
      {p}minf(r, i) = min({p}minf(r, i), supportFunc(S{{k}}, {p}M(r, :)', 'lower'));
    end
  end
end
"""


@dataclass
class ReachResult:
    net: ReachNet
    time_s: float
    visits: list[dict]            # per location visit (one per call): loc, parent, t, bounds
    violations: list[str]
    checked: int


def run(eng, var: str, net: ReachNet, centre: list[float], gens: list[list[float]], calls: int,
        time_step: float | None = None, zonotope_order: int = 10, taylor: int = 4,
        guard: str = "zonoGirard", guard_order: int = 5) -> ReachResult:
    """CORA's reach of the reach view for `calls` calls, then the checks of the module docstring
    on the computed sets."""
    import matlab
    from ha_extract.cora import col, mat
    p = var + "_r"
    dt = time_step or net.T / 4
    eng.workspace[p + "c"] = col(centre)
    eng.workspace[p + "G"] = matlab.double([[g[i] for g in gens] for i in range(net.n)]) if gens \
        else matlab.double(size=(net.n, 0))
    eng.eval(_REACH.format(p=p, start=net.start + 1, tf=repr(calls * net.T), dt=repr(dt), taylor=taylor,
                           order=zonotope_order, gi=guard, gorder=guard_order, ha=var, n=net.n),
             nargout=0, stdout=__import__("io").StringIO())
    nv = int(eng.workspace[p + "nv"])
    rowlist = lambda name: [list(r) for r in eng.workspace[p + name]]
    lo, hi, tlo, thi = rowlist("lo"), rowlist("hi"), rowlist("tlo"), rowlist("thi")
    one = lambda name: [eng.workspace[p + name]] if nv == 1 else list(eng.workspace[p + name][0])
    loc, par, t0 = one("loc"), one("par"), one("t0")
    visits = [{"i": i, "loc": net.locs[int(loc[i]) - 1], "parent": int(par[i]), "t": t0[i],
               "lo": [lo[k][i] for k in range(net.n)], "hi": [hi[k][i] for k in range(net.n)],
               "tube_lo": [tlo[k][i] for k in range(net.n)], "tube_hi": [thi[k][i] for k in range(net.n)]}
              for i in range(nv)]
    # ---- checks: every transition out of a visited location, rows of guard and checks
    rows, meta = [], []
    for ti, tr in enumerate(net.trans):
        for kind, cs in (("region", tr.guard), ("site", tr.checks)):
            for ci, c in enumerate(cs):
                rows.append([c.row.get(j, 0.0) for j in range(net.n)])
                meta.append((ti, kind, ci))
    eng.workspace[p + "A"] = mat(rows, net.n)
    M = [[0.0] * net.n for _ in range(4)]
    for r, row in enumerate(net.motor_rows()):
        for j, v in row.items():
            M[r][j] = v
    eng.workspace[p + "M"] = matlab.double(M)
    eng.eval(_CHECK.format(p=p, ic=net.col("c") + 1, T=repr(net.T)), nargout=0)
    sup = rowlist("sup")
    msup, minf = rowlist("msup"), rowlist("minf")
    violations, checked = [], 0
    for i in range(nv):
        L = net.locs.index(visits[i]["loc"])
        out = [ti for ti, tr in enumerate(net.trans) if tr.src == L]
        children = [v for v in visits if v["parent"] == i + 1]
        if not children:                 # last visit: the horizon ended before its call
            continue
        # regions: the set must lie inside exactly one target region (no straddling)
        inside = []
        for ti in out:
            tr = net.trans[ti]
            ok = all(sup[r][i] + tr.guard[ci].off <= 1e-9
                     for r, (t2, kind, ci) in enumerate(meta) if t2 == ti and kind == "region")
            if ok:
                inside.append(ti)
        if len(inside) != 1:
            violations.append(f"call {i + 1} ({visits[i]['loc']}): the set is inside {len(inside)} "
                              f"target regions, not exactly one")
            continue
        ti = inside[0]
        for r, (t2, kind, ci) in enumerate(meta):
            if t2 == ti and kind == "site":
                checked += 1
                c = net.trans[ti].checks[ci]
                if sup[r][i] + c.off > 1e-9:
                    violations.append(f"call {i + 1}: {c.text} (by {sup[r][i] + c.off:.3g})")
        for m in range(4):
            checked += 1
            if minf[m][i] < net.actuator["lo"] and msup[m][i] > 0 or msup[m][i] > net.actuator["hi"]:
                if not (msup[m][i] <= 0 and minf[m][i] >= 0):            # motors off is exact too
                    violations.append(f"call {i + 1}: motor {m + 1} command in [{minf[m][i]:.0f}, "
                                      f"{msup[m][i]:.0f}], linear range [{net.actuator['lo']:.0f}, "
                                      f"{net.actuator['hi']:.0f}]")
    return ReachResult(net, float(eng.workspace[p + "time"]), visits, violations, checked)
