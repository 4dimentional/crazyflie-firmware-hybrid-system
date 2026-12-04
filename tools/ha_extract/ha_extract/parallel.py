"""The closed loop as CORA's parallel composition of two hybrid automata, and its reachable set
by CORA's set propagation (reach of a parallelHybridAutomaton).

    controller   the extracted controller automaton (reach view of reach.py for one mode vector,
                 sites on their nominal side): states = controller memory and outputs, the gyro
                 filter, the call clock c; locations H_j (rate phase of the next call) and H_start;
                 flow c' = 1, the rest 0; a call is a transition at c = T whose reset is linear in
                 the controller's states and its inputs (the plant's outputs); outputs = the four
                 control_t registers (thrust, roll, pitch, yaw)
    plant        the quadrotor (findeoms.m) linearized at hover (reach.build(..., linear_at=)):
                 one location, x' = A x + B u + c, u = the controller's outputs, outputs = x

Both are linearSys, which CORA's composition needs to resolve a reset's inputs (linearReset/
resolve). The composition binds the controller's inputs to the plant's outputs and the plant's
inputs to the controller's outputs. The plant has a fifth input with no effect, bound to a global
input: CORA's simulate builds its input vector from the global inputs and needs at least one.

CORA guards may read only their own component's states. A location region that reads the plant
(thrust != 0 in the position phase) is therefore no guard: all transitions of a phase that share
target and reset are merged into one, and their regions are checked on the computed sets, like the
nominal sides of the sites and the motor ranges (check_sets).
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

from ha_extract.lti import Unsupported
from ha_extract.reach import Constraint, ReachNet


@dataclass
class PTr:
    src: int
    dst: int
    label: str
    guard: list[Constraint]               # over the controller's states (local indices), with c = T
    A: dict[int, dict[int, float]]        # reset rows over controller states (others: kept)
    B: dict[int, dict[int, float]]        # reset rows over the plant's outputs (= plant states)
    r: dict[int, float]
    regions: list[list[Constraint]]       # over the global state: the set must lie in one of them
    checks: list[Constraint]              # over the global state, before the call


@dataclass
class Parallel:
    net: ReachNet
    ctrl: list[str]
    plant: list[str]
    regs: list[int]                       # controller-local indices of the four output registers
    Ap: list[list[float]]
    Bp: list[list[float]]
    cp: list[float]
    trans: list[PTr]
    notes: list[str] = field(default_factory=list)
    locs: list[str] = None                # controller locations (default: the reach view's)
    start: int = None

    def __post_init__(self):
        if self.locs is None:
            self.locs, self.start = list(self.net.locs), self.net.start

    @property
    def names(self) -> list[str]:         # global state order of the composition
        return self.ctrl + self.plant


def split(net: ReachNet) -> Parallel:
    if net.zeta:
        raise Unsupported("the reach view has zeta states: build it with linear_at (linearized plant)")
    ctrl = [n for n in net.names if not n.startswith("plant.")]
    plant = [n for n in net.names if n.startswith("plant.")]
    lc = {net.col(n): i for i, n in enumerate(ctrl)}
    lp = {net.col(n): i for i, n in enumerate(plant)}
    g = {net.col(n): i for i, n in enumerate(ctrl + plant)}
    to_global = lambda c: Constraint({g[k]: v for k, v in c.row.items()}, c.off, c.text)
    # the plant: affine flow over plant states and the output registers
    import sympy as sp
    from ha_extract.cora import _sym
    regs = [ctrl.index(r) for r in net.plant.registers]
    Ap, Bp, cp = [], [], []
    for n in plant:
        e = sp.expand(net.flow[n])
        row, brow, off = [0.0] * len(plant), [0.0] * 4, 0.0
        for k, cf in e.as_coefficients_dict().items():
            if k == 1:
                off += float(cf)
            elif str(k) in plant:
                row[plant.index(str(k))] += float(cf)
            elif str(k) in net.plant.registers:
                brow[list(net.plant.registers).index(str(k))] += float(cf)
            else:
                raise Unsupported(f"plant flow of {n} is not affine in plant states and outputs ({k})")
        Ap.append(row); Bp.append(brow); cp.append(off)
    # controller transitions: merge those of one source that share target and reset
    groups: dict = {}
    for t in net.trans:
        key = (t.src, t.dst, tuple(sorted((i, tuple(sorted(r.items())), o) for i, (r, o) in t.reset.items())))
        groups.setdefault(key, []).append(t)
    trans = []
    by_src: dict[int, list] = {}
    for key, ts in groups.items():
        by_src.setdefault(key[0], []).append(ts)
    for src, tgroups in by_src.items():
        for ts in tgroups:
            t0 = ts[0]
            A, B, r = {}, {}, {}
            for i, (row, off) in t0.reset.items():
                if i not in lc:
                    raise Unsupported(f"{t0.label}: resets a plant state ({net.names[i]})")
                A[lc[i]] = {lc[k]: v for k, v in row.items() if k in lc}
                B[lc[i]] = {lp[k]: v for k, v in row.items() if k in lp}
                if off:
                    r[lc[i]] = off
            regions = [[to_global(c) for c in t.guard] for t in ts]
            checks = [to_global(c) for c in t0.checks]
            if len(tgroups) == 1:            # one target and reset: the regions are only checked
                label = t0.label + (f" (+{len(ts) - 1} merged)" if len(ts) > 1 else "")
                trans.append(PTr(src, t0.dst, label, [], A, B, r, regions, checks))
                continue
            # several resets from this source: the controller-only part of each region is the
            # CORA guard (it decides the location, e.g. thrust == 0 or not); the part that reads
            # the plant (e.g. the yaw error within +-180 deg) is checked on the sets
            for t in ts:
                own = [c for c in t.guard if all(k in lc for k in c.row)]
                if not own:
                    raise Unsupported(f"{t.label}: the location choice reads only the plant")
                guard = [Constraint({lc[k]: v for k, v in c.row.items()}, c.off, c.text) for c in own]
                trans.append(PTr(src, t.dst, t.label, guard, A, B, r, [[to_global(c) for c in t.guard]], checks))
    return Parallel(net, ctrl, plant, regs, Ap, Bp, cp, trans,
                    [f"controller {len(ctrl)} states, {len(net.locs)} locations, {len(trans)} transitions; "
                     f"plant {len(plant)} states"])


# ---------------------------------------------------------------- CORA objects
_BUILD = r"""
nc = {p}nc; np = {p}np;
Cc = full(sparse(1:4, {p}regs, 1, 4, nc));
{p}csys = linearSys('{p}ctrl', zeros(nc), zeros(nc, np), full(sparse({p}iC, 1, 1, nc, 1)), Cc);
inv = polytope(full(sparse(1, {p}iC, 1, 1, nc)), {p}T);
for k = 1:size({p}TR, 1)
  s = {p}GAs(k):{p}GAe(k); A = full(sparse({p}GA(s,1), {p}GA(s,2), {p}GA(s,3), {p}GAn(k), nc));
  s = {p}GBs(k):{p}GBe(k); b = {p}GB(s); b = b(:);
  g = polytope(A, b, full(sparse(1, {p}iC, 1, 1, nc)), {p}T);
  R = eye(nc); s = {p}RRs(k):{p}RRe(k); R({p}RR(s), :) = 0;
  s = {p}RAs(k):{p}RAe(k); R = R + full(sparse({p}RA(s,1), {p}RA(s,2), {p}RA(s,3), nc, nc));
  s = {p}RBs(k):{p}RBe(k); Bm = full(sparse({p}RB(s,1), {p}RB(s,2), {p}RB(s,3), nc, np));
  s = {p}RCs(k):{p}RCe(k); c = full(sparse({p}RC(s,1), 1, {p}RC(s,2), nc, 1));
  trs(k) = transition(g, linearReset(R, Bm, c), {p}TR(k,2));
end
for i = 1:numel({p}names)
  idx = find({p}TR(:,1) == i);
  if isempty(idx), t = transition(); t(1) = []; else, t = trs(idx); end
  locs(i) = location({p}names{{i}}, inv, t, {p}csys);
end
{p}HAc = hybridAutomaton('{p}controller', locs);
{p}psys = linearSys('{p}quad', {p}Ap, [{p}Bp, zeros(np, 1)], {p}cp, eye(np));
t = transition(); t(1) = [];
{p}HAp = hybridAutomaton('{p}plant', location('fly', fullspace(np), t, {p}psys));
{p}PHA = parallelHybridAutomaton('{p}closedloop', [{p}HAc; {p}HAp], ...
    {{[2 * ones(np, 1), (1:np)'], [ones(4, 1), (1:4)'; 0, 1]}});
clear trs locs inv A b g R Bm c s idx k i t nc np Cc
"""


def cora(eng, P: Parallel, prefix: str = "pl_") -> str:
    """The two hybridAutomaton objects and their parallelHybridAutomaton in the MATLAB session."""
    import matlab
    from ha_extract.cora import mat
    put = lambda k, v: eng.workspace.__setitem__(prefix + k, v)
    nc, np_ = len(P.ctrl), len(P.plant)
    ic = P.ctrl.index("c")
    put("nc", float(nc)); put("np", float(np_)); put("iC", float(ic + 1)); put("T", P.net.T)
    put("regs", matlab.double([float(i + 1) for i in P.regs]))
    tables = {k: [] for k in ("GA", "GB", "RR", "RA", "RB", "RC")}
    ranges = {k: ([], []) for k in tables}
    GAn, TR = [], []
    for t in P.trans:
        TR.append([float(t.src + 1), float(t.dst + 1)])
        parts = {
            "GA": [[float(i + 1), float(j + 1), v] for i, c in enumerate(t.guard) for j, v in c.row.items()],
            "GB": [[-c.off] for c in t.guard],
            "RR": [[float(i + 1)] for i in t.A],
            "RA": [[float(i + 1), float(j + 1), v] for i, row in t.A.items() for j, v in row.items()],
            "RB": [[float(i + 1), float(j + 1), v] for i, row in t.B.items() for j, v in row.items()],
            "RC": [[float(i + 1), v] for i, v in t.r.items()],
        }
        for k, rows in parts.items():
            s = len(tables[k]) + 1
            tables[k] += rows
            ranges[k][0].append(float(s)); ranges[k][1].append(float(s + len(rows) - 1))
        GAn.append(float(len(t.guard)))
    widths = {"GA": 3, "GB": 1, "RR": 1, "RA": 3, "RB": 3, "RC": 2}
    for k, rows in tables.items():
        put(k, mat(rows, widths[k]))
        put(k + "s", matlab.double(ranges[k][0])); put(k + "e", matlab.double(ranges[k][1]))
    put("GAn", matlab.double(GAn)); put("TR", mat(TR, 2)); put("names", list(P.locs))
    put("Ap", matlab.double(P.Ap)); put("Bp", matlab.double(P.Bp)); put("cp", matlab.double([[v] for v in P.cp]))
    eng.eval(_BUILD.format(p=prefix), nargout=0)
    return prefix + "PHA"


def point(P: Parallel, xp: list[float]) -> list[float]:
    """Global state for plant state xp, the controller at its Init values (net.x0)."""
    x = [P.net.x0[P.net.col(n)] for n in P.ctrl] + list(xp)
    return x


def simulate(eng, var: str, P: Parallel, x0: list[float], calls: int, rel_tol: float = 1e-10) -> list[dict]:
    """CORA's simulate of the composition: per call, the global state right after it."""
    from ha_extract.cora import col
    p = var + "_s"
    eng.workspace[p + "x0"] = col(x0)
    eng.eval(f"[{p}t, {p}x, {p}l] = simulate({var}, struct('x0', {p}x0, 'startLoc', [{P.start + 1}; 1], "
             f"'finalLoc', [0; 0], 'tStart', 0, 'tFinal', {calls * P.net.T!r}, 'RelTol', {rel_tol!r}, "
             f"'AbsTol', {rel_tol * 1e-2!r}));"
             f"{p}L = {p}l(1, :); {p}i = find(diff({p}L) ~= 0) + 1; {p}X = {p}x(:, {p}i); {p}tt = {p}t({p}i);",
             nargout=0, stdout=io.StringIO())
    X = [list(r) for r in eng.workspace[p + "X"]]
    tt = eng.workspace[p + "tt"]
    tt = [tt] if isinstance(tt, float) else list(tt[0])
    return [{"k": k + 1, "t": tt[k], "x": [X[i][k] for i in range(len(P.names))]} for k in range(len(tt))]


# ---------------------------------------------------------------- reach (set propagation)
_REACH = r"""
{p}p = struct('R0', zonotope({p}c, {p}G), 'startLoc', [{start}; 1], 'finalLoc', [0; 0], ...
              'tStart', 0, 'tFinal', {tf}, 'U', zonotope(0));
{p}o = struct('timeStep', {dt}, 'taylorTerms', {taylor}, 'zonotopeOrder', {order}, ...
              'guardIntersect', '{gi}', 'enclose', {{{{'box', 'pca'}}}}, 'guardOrder', {gorder}, ...
              'verbose', false);
{p}tic = tic;
try, {p}R = reach({ha}, {p}p, {p}o); catch {p}err, error('CORA reach failed: %s', getReport({p}err, 'extended', 'hyperlinks', 'off')); end
{p}time = toc({p}tic);
{p}nv = numel({p}R); {p}loc = zeros(1, {p}nv); {p}par = zeros(1, {p}nv); {p}t0 = zeros(1, {p}nv);
{p}lo = zeros({n}, {p}nv); {p}hi = zeros({n}, {p}nv); {p}tlo = zeros({n}, {p}nv); {p}thi = zeros({n}, {p}nv);
{p}sup = -inf(size({p}A, 1), {p}nv); {p}msup = -inf(4, {p}nv); {p}minf = inf(4, {p}nv);
for i = 1:{p}nv
  {p}loc(i) = {p}R(i).loc(1); {p}par(i) = {p}R(i).parent;
  tt = {p}R(i).timePoint.time{{1}}; if isa(tt, 'interval'), tt = infimum(tt); end; {p}t0(i) = tt;
  {p}lo(:, i) = NaN; {p}hi(:, i) = NaN; J = [];
  P1 = {p}R(i).timePoint.set;
  if ~isempty(P1)
    I = interval(P1{{1}});
    if numel(infimum(I)) == {n}, {p}lo(:, i) = infimum(I); {p}hi(:, i) = supremum(I); J = I; end
  end
  S = {p}R(i).timeInterval.set;
  for k = 1:numel(S)
    Ik = interval(S{{k}});
    if numel(infimum(Ik)) ~= {n}, continue; end               % empty: cut off by the invariant
    if isempty(J), J = Ik; else, J = J | Ik; end
    for r = 1:4                                   % motor commands while holding
      {p}msup(r, i) = max({p}msup(r, i), supportFunc(S{{k}}, {p}M(r, :)', 'upper'));
      {p}minf(r, i) = min({p}minf(r, i), supportFunc(S{{k}}, {p}M(r, :)', 'lower'));
    end
    if supremum(Ik({ic})) >= {T} - 1e-12          % sets a call can start from
      for r = 1:size({p}A, 1)
        {p}sup(r, i) = max({p}sup(r, i), supportFunc(S{{k}}, {p}A(r, :)', 'upper'));
      end
    end
  end
  if isempty(J), {p}tlo(:, i) = NaN; {p}thi(:, i) = NaN; else, {p}tlo(:, i) = infimum(J); {p}thi(:, i) = supremum(J); end
end
"""


@dataclass
class ReachResult:
    P: Parallel
    time_s: float
    visits: list[dict]
    violations: list[str]
    checked: int


def run(eng, var: str, P: Parallel, centre: list[float], gens: list[list[float]], calls: int,
        time_step: float | None = None, zonotope_order: int = 10, taylor: int = 10,
        guard: str = "conZonotope", guard_order: int = 5) -> ReachResult:
    """CORA's reach of the parallel automaton for `calls` calls, then the checks on the sets: each
    call's set lies in the region of exactly one of its transitions (with that transition's
    plant-dependent part), every site on its nominal side, every motor command in the linear
    range (or exactly 0: motors off)."""
    import matlab
    from ha_extract.cora import col, mat
    n = len(P.names)
    p = var + "_r"
    rows, meta = [], []
    for ti, t in enumerate(P.trans):
        for gi, reg in enumerate(t.regions):
            for ci, c in enumerate(reg):
                rows.append([c.row.get(j, 0.0) for j in range(n)]); meta.append((ti, "region", gi, c))
        for c in t.checks:
            rows.append([c.row.get(j, 0.0) for j in range(n)]); meta.append((ti, "site", 0, c))
    eng.workspace[p + "A"] = mat(rows, n)
    M = [[0.0] * n for _ in range(4)]
    for r, row in enumerate(P.net.actuator["mixer"]):
        for k, v in enumerate(row):
            M[r][P.regs[k]] = v
    eng.workspace[p + "M"] = matlab.double(M)
    eng.workspace[p + "c"] = col(centre)
    eng.workspace[p + "G"] = matlab.double([[g[i] for g in gens] for i in range(n)])
    eng.eval(_REACH.format(p=p, start=P.start + 1, tf=repr(calls * P.net.T), dt=repr(time_step or P.net.T / 4),
                           taylor=taylor, order=zonotope_order, gi=guard, gorder=guard_order, ha=var, n=n,
                           ic=P.ctrl.index("c") + 1, T=repr(P.net.T)),
             nargout=0, stdout=io.StringIO())
    nv = int(eng.workspace[p + "nv"])
    mtx = lambda k: [list(r) for r in eng.workspace[p + k]]
    one = lambda k: [eng.workspace[p + k]] if nv == 1 else list(eng.workspace[p + k][0])
    lo, hi, tlo, thi, sup, msup, minf = (mtx(k) for k in ("lo", "hi", "tlo", "thi", "sup", "msup", "minf"))
    loc, par_, t0 = one("loc"), one("par"), one("t0")
    visits = [{"i": i, "loc": P.locs[int(loc[i]) - 1], "parent": int(par_[i]), "t": t0[i],
               "lo": [lo[k][i] for k in range(n)], "hi": [hi[k][i] for k in range(n)],
               "tube_lo": [tlo[k][i] for k in range(n)], "tube_hi": [thi[k][i] for k in range(n)]}
              for i in range(nv)]
    violations, checked = [], 0
    act = P.net.actuator
    for i, v in enumerate(visits):
        for m_ in range(4):
            checked += 1
            off = msup[m_][i] <= 0 and minf[m_][i] >= 0
            if not off and (minf[m_][i] < act["lo"] or msup[m_][i] > act["hi"]):
                violations.append(f"visit {i + 1} ({v['loc']}): motor {m_ + 1} in [{minf[m_][i]:.0f}, {msup[m_][i]:.0f}]")
        if not any(w["parent"] == i + 1 for w in visits):
            continue                                   # the horizon ended before this call
        L = P.locs.index(v["loc"])
        inside = []
        for ti, t in enumerate(P.trans):
            if t.src != L:
                continue
            for gi in range(len(t.regions)):
                if all(sup[r][i] + c.off <= 1e-9 for r, (t2, kind, g2, c) in enumerate(meta)
                       if t2 == ti and kind == "region" and g2 == gi):
                    inside.append(ti)
                    break
        if len(inside) != 1:
            violations.append(f"visit {i + 1} ({v['loc']}): the set lies in {len(inside)} regions, not one")
            continue
        for r, (t2, kind, _, c) in enumerate(meta):
            if t2 == inside[0] and kind == "site":
                checked += 1
                if sup[r][i] + c.off > 1e-9:
                    violations.append(f"visit {i + 1}: {c.text} (by {sup[r][i] + c.off:.3g})")
    return ReachResult(P, float(eng.workspace[p + "time"]), visits, violations, checked)


# ---------------------------------------------------------------- location choice in the locations
def refine(eng, P: Parallel) -> Parallel:
    """Carry the controller-only location choices (e.g. thrust == 0 or not) in the controller's
    locations, so that every CORA guard is the hyperplane c = T alone.

    A choice guard g (a conjunction of controller-state constraints) is tracked as true / false
    in the locations: at H_start from the controller's Init values; a call that leaves g's
    variables unchanged keeps it; a call that writes them gets it from linear programs over the
    states that satisfy that call's checks: g(after) infeasible -> false, not g(after) infeasible
    -> true (a call whose checks admit both is unsupported). A choice transition is kept only
    where its guard is true."""
    import matlab
    nc, n = len(P.ctrl), len(P.names)
    key = lambda cs: tuple((tuple(sorted(c.row.items())), round(c.off, 12)) for c in cs)
    pcons = {key(t.guard): t.guard for t in P.trans if t.guard}
    preds = sorted(pcons, key=lambda g: pcons[g][0].text)          # stable order of the tags
    x0 = [P.net.x0[P.net.col(nm)] for nm in P.ctrl]
    holds = lambda cs, x: all(sum(v * x[k] for k, v in c.row.items()) + c.off <= 1e-9 for c in cs)
    val0 = tuple(holds(pcons[g], x0) for g in preds)

    def after(t: PTr, c: Constraint) -> Constraint:
        """c over the controller state after t, as a constraint over the global state before it."""
        row, off = {}, c.off
        for k, v in c.row.items():
            if k in t.A:
                for kk, a in t.A[k].items():
                    row[kk] = row.get(kk, 0.0) + v * a
                for kk, b in t.B.get(k, {}).items():
                    row[nc + kk] = row.get(nc + kk, 0.0) + v * b
                off += v * t.r.get(k, 0.0)
            else:
                row[k] = row.get(k, 0.0) + v
        return Constraint(row, off, c.text)

    def feasible(cs: list[Constraint]) -> bool:
        A = [[c.row.get(j, 0.0) for j in range(n)] for c in cs]
        b = [[-c.off] for c in cs]
        eng.workspace["rf_A"], eng.workspace["rf_b"] = matlab.double(A), matlab.double(b)
        eng.eval("[~, ~, rf_f] = linprog(zeros(%d, 1), rf_A, rf_b, [], [], [], [], "
                 "optimoptions('linprog', 'Display', 'none'));" % n, nargout=0)
        return int(eng.workspace["rf_f"]) == 1

    def keeps(t: PTr, cs: list[Constraint]) -> bool:
        vs = {k for c in cs for k in c.row}
        return all(k not in t.A or (t.A[k] == {k: 1.0} and not t.B.get(k) and not t.r.get(k)) for k in vs)

    memo = {}

    def truth(t: PTr, g) -> bool:
        if (id(t), g) not in memo:
            cs = [after(t, c) for c in pcons[g]]
            if not feasible(t.checks + cs):
                memo[(id(t), g)] = False
            elif all(not feasible(t.checks + [Constraint({k: -v for k, v in c.row.items()}, -c.off, c.text)])
                     for c in cs):
                memo[(id(t), g)] = True
            else:
                raise Unsupported(f"{t.label}: after it, the location choice {pcons[g][0].text} is not decided")
        return memo[(id(t), g)]

    tag = lambda val: "".join("T" if v else "F" for v in val)
    states = {(P.start, val0): 0}
    order = [(P.start, val0)]
    new_trans = []
    i = 0
    while i < len(order):
        src, val = order[i]
        i += 1
        for t in P.trans:
            if t.src != src:
                continue
            if t.guard and not val[preds.index(key(t.guard))]:
                continue
            nval = tuple(val[j] if keeps(t, pcons[g]) else truth(t, g) for j, g in enumerate(preds))
            dst = (t.dst, nval)
            if dst not in states:
                states[dst] = len(order)
                order.append(dst)
            new_trans.append(PTr(states[(src, val)], states[dst], t.label, [], t.A, t.B, t.r, t.regions, t.checks))
    locs = [f"{P.locs[j]}|{tag(v)}" for j, v in order]
    notes = P.notes + [f"location choices carried in {len(locs)} locations ({len(preds)} choice guards: "
                       + "; ".join(pcons[g][0].text for g in preds) + ")"]
    return Parallel(P.net, P.ctrl, P.plant, P.regs, P.Ap, P.Bp, P.cp, new_trans, notes, locs, 0)
