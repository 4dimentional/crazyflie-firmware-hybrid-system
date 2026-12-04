"""Lyapunov sets of the closed loop (controller + plant) around hover, from the reach view.

The reach view (reach.py, validated against the full closed-loop simulation) is a periodic
sampled-data system: per call j (j = phase, L = 10 calls per rate period)

    hold      the plant flows T with the controller's outputs held     x -> H(x)
    call j    the nominal (unsaturated) map of the controller         x -> C_j(x)

so x_{k+1} = C_j(H(x_k)). Its tracked terms zeta = n(plant) are replaced here by n(plant) itself
(as states they would add a direction of eigenvalue 1: zeta - n(plant) is conserved), and states
that no call changes are constants. What remains is the reduced state: controller memory and
outputs, the 12 plant states, the gyro filter.

Part 1 (this file so far): the reduced model, its hover equilibrium x* of the period map
F = C_9 o H o ... o C_0 o H (x* = F(x*), Newton), and the Jacobians Phi_j = dC_j dH at the
equilibrium orbit (plant variational equations over each hold).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import sympy as sp

from ha_extract.cora import _sym
from ha_extract.reach import ReachNet

LYAP_DIR = None            # set from closed_loop.M_DIR on first use


@dataclass
class Reduced:
    net: ReachNet
    names: list[str]                       # reduced state
    const: dict[str, float]                # states no call changes: their values
    calls: list[dict[str, sp.Expr]]        # per phase j: state -> expression of the state before
    labels: list[str]                      # the reach-view transition used for each phase
    checks: list[list[tuple[sp.Expr, str]]]  # per phase: expr <= 0 must hold before the call
    flow: dict[str, sp.Expr]               # plant state -> derivative (others: 0 while holding)
    motors: list[sp.Expr]                  # motor commands (over the outputs)
    notes: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.names)


def reduce(net: ReachNet, guess: list[float]) -> Reduced:
    """The reduced model. For each phase the transition used is the one of net whose region
    holds at `guess` (a reach-view state near the equilibrium; the region decides thrust == 0
    or not)."""
    zcols = {net.col(z): e for z, e in net.zeta.items()}
    keep = [i for i, nm in enumerate(net.names) if not nm.startswith("zeta[") and nm != "c"]
    L = len(net.phases)
    calls, labels, checks = [], [], []
    for j in range(L):
        cand = [t for t in net.trans if t.src == j]
        ok = [t for t in cand if all(sum(v * guess[k] for k, v in c.row.items()) + c.off <= 0 for c in t.guard)]
        if len(ok) != 1:
            raise ValueError(f"phase {j}: {len(ok)} transitions hold at the guess: {[t.label for t in ok]}")
        t = ok[0]
        labels.append(t.label)

        def expr(row, off):
            e = sp.Float(off)
            for k, v in row.items():
                e += v * (zcols[k] if k in zcols else _sym(net.names[k]))
            return e
        calls.append({net.names[i]: expr(*t.reset[i]) for i in keep if i in t.reset})
        checks.append([(expr(c.row, c.off), c.text) for c in t.checks])
    same = lambda p, e: sp.expand(e - _sym(p)) == 0          # the row keeps the value (1.0*x)
    changed = {p for m in calls for p, e in m.items() if not same(p, e)} | {k for k in net.flow if k.startswith("plant.")}
    # states that influence the plant (directly or through other states); the others (e.g. an
    # integrator whose gain is 0) are accumulators nothing reads: not part of the closed loop
    reads: dict[str, set[str]] = {}
    for mp in calls:
        for p, e in mp.items():
            reads.setdefault(p, set()).update(str(x) for x in sp.sympify(e).free_symbols)
    for k, e in net.flow.items():
        if k.startswith("plant."):
            reads.setdefault(k, set()).update(str(x) for x in e.free_symbols)
    relevant, todo = set(), [k for k in net.flow if k.startswith("plant.")]
    while todo:
        v = todo.pop()
        if v in relevant:
            continue
        relevant.add(v)
        todo += [u for u in reads.get(v, ()) if u not in relevant]
    unread = [net.names[i] for i in keep if net.names[i] in changed and net.names[i] not in relevant]
    names = [net.names[i] for i in keep if net.names[i] in changed and net.names[i] in relevant]
    const = {net.names[i]: guess[i] for i in keep if net.names[i] not in changed}
    dropped_checks = []
    csub = {_sym(p): v for p, v in const.items()}
    calls = [{p: sp.sympify(e).xreplace(csub) for p, e in m.items() if p in names} for m in calls]
    kept_checks = []
    for cs in checks:
        out = []
        for e, txt in cs:
            e = sp.sympify(e).xreplace(csub)
            if {str(x) for x in e.free_symbols} & set(unread):
                dropped_checks.append(txt)          # a saturation of a state nothing reads
            else:
                out.append((e, txt))
        kept_checks.append(out)
    checks = kept_checks
    flow = {k: e.xreplace(csub) for k, e in net.flow.items() if k.startswith("plant.")}
    motors = [sum(v * _sym(net.names[k]) for k, v in row.items()) for row in net.motor_rows()]
    return Reduced(net, names, const, calls, labels, checks, flow, motors,
                   [f"{len(names)} states, {len(const)} constant, {len(unread)} not read by the loop "
                    f"{unread}, phases {L}",
                    f"site checks on those states left out: {sorted(set(dropped_checks))}"])


# ---------------------------------------------------------------- MATLAB code
def _mcode_vec(exprs: list[sp.Expr], names: dict[sp.Symbol, str]) -> list[str]:
    from ha_extract.plant import _mcode
    return [_mcode(e, names) for e in exprs]


def matlab_functions(m: Reduced, directory) -> dict[str, str]:
    """lyap_call_<key>(x, j) -> [x+, J] for phase j (0-based), lyap_flow_<key>(x) -> [f, J] of
    the plant rows (the other rows have zero flow). Jacobians are symbolic (sympy)."""
    X = [_sym(n) for n in m.names]
    names = {s: f"x({i + 1})" for i, s in enumerate(X)}
    out = {}
    parts = []
    for j, mp in enumerate(m.calls):
        rows = [(m.names.index(p), e) for p, e in mp.items()]
        body = [f"  case {j}"]
        for i, e in rows:
            body.append(f"    y({i + 1}) = {_mcode_vec([e], names)[0]};")
        for i, e in rows:
            body.append(f"    J({i + 1},:) = 0;")
            for k, s in enumerate(X):
                d = sp.diff(e, s)
                if d != 0:
                    body.append(f"    J({i + 1},{k + 1}) = {_mcode_vec([d], names)[0]};")
        parts.append("\n".join(body))
    call = (f"function [y, J] = NAME(x, j)\n% reduced closed loop: call of phase j (generated by ha_extract.lyapunov)\n"
            f"y = x; J = eye({m.n});\n"
            "switch j\n" + "\n".join(parts) + "\nend\nend\n")
    pidx = [m.names.index(p) for p in m.flow]
    fl = ["function [f, J] = NAME(x)\n% reduced closed loop: plant flow while holding (generated)",
          f"f = zeros({m.n}, 1); J = zeros({m.n});"]
    for p, e in m.flow.items():
        i = m.names.index(p)
        fl.append(f"f({i + 1}) = {_mcode_vec([e], names)[0]};")
        for k, s in enumerate(X):
            d = sp.diff(e, s)
            if d != 0:
                fl.append(f"J({i + 1},{k + 1}) = {_mcode_vec([d], names)[0]};")
    fl.append("end\n")
    flow = "\n".join(fl)
    directory.mkdir(parents=True, exist_ok=True)
    for kind, text in (("call", call), ("flow", flow)):
        name = f"lyap_{kind}_" + hashlib.sha1(text.encode()).hexdigest()[:10]
        f = directory / f"{name}.m"
        if not f.exists():
            f.write_text(text.replace("NAME", name))
        out[kind] = name
    return out


_PERIOD = r"""
function [x, Phis, xs, Ss, xhs] = NAME(x, T, L, callf, flowf, tol)
% one rate period of the reduced closed loop from x (the state at phase 0, before its hold):
% per phase j: hold T (plant + variational equations), then call j.
% Phis{j+1} = d(state after call j) / d(state before the hold of j); xs(:, j+1) = state before
% hold j; Ss{j+1} = d(state after hold j) / d(state before it); xhs(:, j+1) = state after hold j.
n = numel(x); Phis = cell(1, L); Ss = cell(1, L); xs = zeros(n, L); xhs = zeros(n, L);
opts = odeset('RelTol', tol, 'AbsTol', tol * 1e-2);
for j = 0:L-1
  xs(:, j+1) = x;
  [~, Y] = ode45(@(t, y) aux_var(y, n, flowf), [0 T], [x; reshape(eye(n), [], 1)], opts);
  y = Y(end, :)'; xh = y(1:n); S = reshape(y(n+1:end), n, n);
  xhs(:, j+1) = xh; Ss{j+1} = S;
  [x, Jc] = feval(callf, xh, j);
  Phis{j+1} = Jc * S;
end
end

function dy = aux_var(y, n, flowf)
x = y(1:n); S = reshape(y(n+1:end), n, n);
[f, J] = feval(flowf, x);
dy = [f; reshape(J * S, [], 1)];
end
"""


def period_function(directory) -> str:
    name = "lyap_period_" + hashlib.sha1(_PERIOD.encode()).hexdigest()[:10]
    directory.mkdir(parents=True, exist_ok=True)
    f = directory / f"{name}.m"
    if not f.exists():
        f.write_text(_PERIOD.replace("NAME", name, 1))
    return name


# ---------------------------------------------------------------- equilibrium and Jacobians
@dataclass
class Orbit:
    model: Reduced
    xstar: list[float]                     # state at phase 0 (before its hold), F(x*) = x*
    xs: list[list[float]]                  # state before the hold of each phase on the orbit
    Phis: list[list[list[float]]]          # Jacobian of each call (hold + call) at the orbit
    residual: float
    eig: list[complex]                     # eigenvalues of the period map's Jacobian
    Ss: list = None                        # Jacobian of each hold alone
    xhs: list = None                       # state after each hold (before the call) on the orbit


def equilibrium(eng, m: Reduced, guess: list[float], tol: float = 1e-12, iters: int = 30) -> Orbit:
    """Newton on F(x) = x with F the period map; the Jacobian is the product of the Phi_j."""
    import matlab
    from ha_extract.closed_loop import M_DIR
    fn = matlab_functions(m, M_DIR)
    per = period_function(M_DIR)
    eng.addpath(str(M_DIR), nargout=0)
    eng.eval("rehash;", nargout=0)
    eng.workspace["ly_x"] = matlab.double([[v] for v in guess])
    code = f"""
ly_T = {m.net.T!r}; ly_L = {len(m.calls)};
for ly_it = 1:{iters}
  [ly_F, ly_Ph, ly_xs] = {per}(ly_x, ly_T, ly_L, '{fn['call']}', '{fn['flow']}', {tol!r});
  ly_P = eye(numel(ly_x)); for ly_j = 1:ly_L, ly_P = ly_Ph{{ly_j}} * ly_P; end
  ly_r = ly_F - ly_x; ly_res = norm(ly_r, inf);
  if ly_res < 1e-10 * max(1, norm(ly_x, inf)), break; end
  ly_x = ly_x - pinv(ly_P - eye(numel(ly_x))) * ly_r;
end
[ly_F, ly_Ph, ly_xs, ly_S, ly_xhs] = {per}(ly_x, ly_T, ly_L, '{fn['call']}', '{fn['flow']}', {tol!r});
ly_P = eye(numel(ly_x)); for ly_j = 1:ly_L, ly_P = ly_Ph{{ly_j}} * ly_P; end
ly_res = norm(ly_F - ly_x, inf); ly_e = eig(ly_P);
ly_Phall = cat(3, ly_Ph{{:}}); ly_Sall = cat(3, ly_S{{:}});
"""
    eng.eval(code, nargout=0)
    xs = [list(r) for r in eng.workspace["ly_xs"]]
    xs = [[xs[i][j] for i in range(m.n)] for j in range(len(m.calls))]
    Ph = eng.workspace["ly_Phall"]
    Phis = [[[Ph[i][k][j] for k in range(m.n)] for i in range(m.n)] for j in range(len(m.calls))]
    Sh = eng.workspace["ly_Sall"]
    Ss = [[[Sh[i][k][j] for k in range(m.n)] for i in range(m.n)] for j in range(len(m.calls))]
    xh = [list(r) for r in eng.workspace["ly_xhs"]]
    xhs = [[xh[i][j] for i in range(m.n)] for j in range(len(m.calls))]
    e = eng.workspace["ly_e"]
    eig = [complex(v[0]) for v in e]
    return Orbit(m, [r[0] for r in eng.workspace["ly_x"]], xs, Phis, float(eng.workspace["ly_res"]), eig,
                 Ss, xhs)


def to_reduced(m: Reduced, x_reach: list[float]) -> list[float]:
    return [x_reach[m.net.col(n)] for n in m.names]


# ---------------------------------------------------------------- the LMI (YALMIP + SDPT3)
SDP_PATHS = ("YALMIP", "sdpt3", "sedumi")      # under ~/tools (or HA_EXTRACT_SDP)


def _sdp_path(eng) -> None:
    import os
    from pathlib import Path
    root = Path(os.environ.get("HA_EXTRACT_SDP", Path.home() / "tools"))
    for d in SDP_PATHS:
        if (root / d).is_dir():
            eng.addpath(eng.genpath(str(root / d)), nargout=0)


@dataclass
class LMIResult:
    info: str
    ok: bool
    alpha: float
    Q: list                                  # E = {d: d' Q^-1 d <= 1} at phase 0 (unscaled)
    scale: list[float]
    check_ratio: list[list[float]]           # per phase: sqrt(r Q r') / margin (<= 1 required)
    motor_ratio: list[list[float]]
    decay: float                             # largest eigenvalue of Q^-1 Phi Q Phi' (period)
    box: list[list[float]]                   # generators of the initial box (columns)
    checks: list[list[str]]
    box_margin: float = 0.0                  # <= 0: the box lies inside E


def box_generators(m: Reduced, radius: dict[str, float]) -> list[list[float]]:
    cols = []
    for x, r in radius.items():
        if r > 0:
            g = [0.0] * m.n
            g[m.names.index(f"plant.{x}")] = r
            cols.append(g)
    return cols


def _limits(orb: Orbit):
    """Site checks (gradient and value before each call) and motor rows along the orbit."""
    m = orb.model
    X = [_sym(n) for n in m.names]
    Ck, ck, texts = [], [], []
    for j in range(len(m.calls)):
        sub = dict(zip(X, orb.xhs[j]))
        rows, vals, tx = [], [], []
        for e, txt in m.checks[j]:
            v = float(e.xreplace(sub))
            if v >= 0:
                raise ValueError(f"phase {j}: {txt} does not hold on the orbit ({v})")
            rows.append([float(sp.diff(e, s).xreplace(sub)) for s in X])
            vals.append(v)
            tx.append(txt)
        Ck.append(rows); ck.append(vals); texts.append(tx)
    M = [[float(sp.diff(e, s)) for s in X] for e in m.motors]
    mval = [[float(e.xreplace(dict(zip(X, orb.xs[j])))) for j in range(len(m.calls))] for e in m.motors]
    return Ck, ck, texts, M, mval


def lmi(eng, orb: Orbit, radius: dict[str, float], lam: float, periods: int = 300,
        W: list[float] | None = None, ckx=None, mx=None, form: str = "Q") -> LMIResult:
    """Solve lyap_lmi.m for the orbit: the box (plant state +- radius, controller at the
    equilibrium) inside E; invariance with lambda (and the remainder box W, if given); site checks
    and motor ranges over every phase's image of E, margins reduced by ckx / mx."""
    import matlab
    from ha_extract.cora import mat
    m = orb.model
    L = len(m.calls)
    _sdp_path(eng)
    eng.addpath(str(__import__("ha_extract.plant", fromlist=["MATLAB_DIR"]).MATLAB_DIR), nargout=0)
    Ck, ck, texts, M, mval = _limits(orb)
    G = box_generators(m, radius)
    act = m.net.actuator
    w = eng.workspace
    w["ly_Ck"] = [mat(r, m.n) for r in Ck]
    w["ly_ck"] = [mat([[v] for v in c], 1) for c in ck]
    w["ly_M"], w["ly_mv"] = matlab.double(M), matlab.double(mval)
    w["ly_G"] = matlab.double([[g[i] for g in G] for i in range(m.n)])
    opt = {"lambda": float(lam), "periods": float(periods), "form": form}
    w["ly_opt"] = opt
    if W is not None:
        w["ly_W"] = matlab.double([[v] for v in W])
        w["ly_ckx"] = [mat([[v] for v in c], 1) for c in ckx]
        w["ly_mx"] = matlab.double(mx)
        eng.eval("ly_opt.W = ly_W; ly_opt.ckx = ly_ckx; ly_opt.mx = ly_mx;", nargout=0)
    eng.eval(f"ly_out = lyap_lmi(ly_Phall, ly_Sall, ly_G, ly_Ck, ly_ck, ly_M, ly_mv, {act['lo']!r}, "
             f"{act['hi']!r}, ly_opt);", nargout=0, stdout=__import__("io").StringIO())
    out = w["ly_out"]
    eng.eval("ly_cr = ly_out.check_ratio; ly_Q = ly_out.Q; ly_Psi = ly_out.Psi;", nargout=0)
    Q = [list(r) for r in w["ly_Q"]]
    cr = []
    for j in range(L):
        v = eng.eval(f"ly_cr{{{j + 1}}}", nargout=1)
        cr.append([] if not texts[j] else ([float(v)] if isinstance(v, float) else [float(r[0]) for r in v]))
    mr = [list(r) for r in out["motor_ratio"]]
    sc = out["scale"]
    r = LMIResult(out["info"], int(out["problem"]) == 0, lam, Q, [x[0] for x in sc], cr, mr,
                  float(out["decay"]), G, texts, float(out["box"]))
    r.inv = float(out["inv"]) if "inv" in out else None
    r.infeasible_limits = int(out["infeasible_limits"])
    return r


# ---------------------------------------------------------------- the nonlinear remainder
def _iv():
    import mpmath
    return mpmath.iv, [{"sin": mpmath.iv.sin, "cos": mpmath.iv.cos, "tan": mpmath.iv.tan,
                        "sec": lambda x: 1 / mpmath.iv.cos(x)}, "math"]


def _absmax(v) -> float:
    return max(abs(float(v.a)), abs(float(v.b))) if hasattr(v, "a") else abs(float(v))


class _Hess:
    """Interval bounds of second derivatives: for each expression, |d2 e / dxk dxl| over a box."""
    def __init__(self, exprs: dict, X: list):
        iv, mods = _iv()
        self.X = X
        self.entries = {}
        for key, e in exprs.items():
            fs = [s for s in X if s in e.free_symbols]
            ent = []
            for a_i, a in enumerate(fs):
                da = sp.diff(e, a)
                for b in fs[a_i:]:
                    h = sp.diff(da, b)
                    if h != 0:
                        args = sorted(h.free_symbols, key=str)
                        ent.append((X.index(a), X.index(b), args, sp.lambdify(args, h, mods)))
            if ent:
                self.entries[key] = ent

    def bound(self, key, lo: list[float], hi: list[float], rho: list[float]) -> float:
        """1/2 sum_kl max|H_kl| rho_k rho_l over the box [lo, hi]."""
        iv, _ = _iv()
        tot = 0.0
        for k, l, args, f in self.entries.get(key, ()):
            vals = [iv.mpf([lo[self.X.index(a)], hi[self.X.index(a)]]) for a in args]
            hm = _absmax(f(*vals))
            tot += hm * rho[k] * rho[l] * (1.0 if k == l else 2.0)
        return 0.5 * tot * (1 + 1e-9)


def _absmv(A, v):
    return [sum(abs(a) * x for a, x in zip(row, v)) for row in A]


def _expm_abs(A, T, terms: int = 30):
    """expm(T |A|) by its series (all terms nonnegative; the tail is added as a bound)."""
    n = len(A)
    B = [[abs(x) * T for x in r] for r in A]
    E = [[float(i == j) for j in range(n)] for i in range(n)]
    term = [r[:] for r in E]
    for k in range(1, terms):
        term = [[sum(term[i][q] * B[q][j] for q in range(n)) / k for j in range(n)] for i in range(n)]
        E = [[E[i][j] + term[i][j] for j in range(n)] for i in range(n)]
    return E


@dataclass
class Remainder:
    W: list[float]                          # accumulated over the period (state at phase 0)
    acc: list[list[float]]                  # accumulated before each phase
    ckx: list[list[float]]                  # extra per site check
    mx: list[list[float]]                   # extra per motor and phase


def remainder(eng, orb: Orbit, Q, Psi, acc0=None) -> Remainder:
    """Componentwise bound of the nonlinear remainder along one period for states in E (phase 0)
    plus acc0 (the remainder already accumulated, from the previous iteration):
      hold   e' = J e + q with |q_i| <= 1/2 sum_kl max|d2 f_i| |e_k||e_l| over the box the
             trajectories stay in; r = e - S e0 obeys r' = J r + q, so
             |r(T)| <= T expm(T|J|max) qmax and |e(t)| <= expm(T|J|max) rho + |r|
      call   x+ = C(x): |C(x) - C(x*) - Jc dx| <= 1/2 sum max|d2 C| rho_h rho_h
      after  acc_{j+1} = |Phi_j| acc_j + |Jc| r_hold + r_call
    Site checks and motors get the effect of acc and of their own second derivatives."""
    m = orb.model
    n, L, T = m.n, len(m.calls), m.net.T
    X = [_sym(x) for x in m.names]
    iv, mods = _iv()
    if not hasattr(m, "_hess"):
        fl = {k: e for k, e in m.flow.items()}
        cl = {(j, p): e for j, mp in enumerate(m.calls) for p, e in mp.items()}
        ch = {(j, r): e for j, cs in enumerate(m.checks) for r, (e, _) in enumerate(cs)}
        jf = {(k, i): sp.diff(e, X[i]) for k, e in fl.items() for i in range(n) if sp.diff(e, X[i]) != 0}
        m._hess = (_Hess(fl, X), _Hess(cl, X), _Hess(ch, X),
                   {key: (sorted(e.free_symbols, key=str), sp.lambdify(sorted(e.free_symbols, key=str), e, mods))
                    for key, e in jf.items()})
    Hf, Hc, Hk, Jf = m._hess
    Ck, ck, texts, M, mval = _limits(orb)
    acc = [list(acc0) if acc0 else [0.0] * n]
    ckx, mx = [], [[0.0] * L for _ in range(4)]
    for j in range(L):
        P = Psi[j]
        rho = [((sum(P[i][a] * sum(Q[a][b] * P[i][b] for b in range(n)) for a in range(n))) ** 0.5) + acc[j][i]
               for i in range(n)]
        x0, xh = orb.xs[j], orb.xhs[j]
        # the hold: deviations |e(t)| <= eb (assumed, then checked); the box the trajectories stay
        # in is the orbit's hull padded by eb (plus 10% of the orbit's own motion)
        eb = [2 * r for r in rho]
        for _ in range(40):
            pad = [eb[i] + 0.1 * abs(xh[i] - x0[i]) for i in range(n)]
            lo = [min(x0[i], xh[i]) - pad[i] for i in range(n)]
            hi = [max(x0[i], xh[i]) + pad[i] for i in range(n)]
            Jm = [[0.0] * n for _ in range(n)]
            for (k, i), (args, f) in Jf.items():
                vals = [iv.mpf([lo[X.index(a)], hi[X.index(a)]]) for a in args]
                Jm[m.names.index(k)][i] = _absmax(f(*vals))
            E = _expm_abs(Jm, T)
            q = [Hf.bound(k, lo, hi, eb) if k in m.flow else 0.0 for k in m.names]
            rh = [T * x for x in _absmv(E, q)]
            reach = [a + b for a, b in zip(_absmv(E, rho), rh)]
            if all(reach[i] <= eb[i] * (1 + 1e-12) for i in range(n)):
                break
            if getattr(m, "_debug", False) and _ < 6:
                w = sorted(range(n), key=lambda i: -(reach[i] / (eb[i] + 1e-300)))[:3]
                print("   hold", j, "pass", _, [(m.names[i], f"rho {rho[i]:.3g} eb {eb[i]:.3g} reach {reach[i]:.3g}") for i in w])
            eb = [max(e, 1.5 * r) for e, r in zip(eb, reach)]
        else:
            bad = [(m.names[i], rho[i], eb[i], reach[i]) for i in range(n) if reach[i] > eb[i] * (1 + 1e-12)]
            raise ValueError(f"phase {j}: no consistent bound of the hold's deviations "
                             f"(state, rho, assumed, computed): {bad[:6]}")
        # the call
        S = orb.Ss[j]
        rho_h = [a + b for a, b in zip(_absmv(S, rho), rh)]
        loh = [xh[i] - rho_h[i] for i in range(n)]
        hih = [xh[i] + rho_h[i] for i in range(n)]
        import matlab
        _, Jc = eng.feval(m._callf, matlab.double([[v] for v in xh]), float(j), nargout=2)
        Jc = [list(r) for r in Jc]
        rc = [Hc.bound((j, p), loh, hih, rho_h) if (j, p) in Hc.entries else 0.0 for p in m.names]
        w = [a + b for a, b in zip(_absmv(Jc, rh), rc)]
        # limits at this phase
        ex = []
        for r, row in enumerate(Ck[j]):
            lin = sum(abs(a) * (x + y) for a, x, y in zip(row, _absmv(S, acc[j]), rh))
            ex.append(lin + (Hk.bound((j, r), loh, hih, rho_h) if (j, r) in Hk.entries else 0.0))
        ckx.append(ex)
        for r in range(4):
            mx[r][j] = sum(abs(a) * x for a, x in zip(M[r], acc[j]))
        acc.append([a + b for a, b in zip(_absmv(orb.Phis[j], acc[j]), w)])
    return Remainder(acc[L], acc, ckx, mx)


@dataclass
class Certificate:
    ok: bool
    iterations: list[dict]
    lmi: LMIResult | None
    rem: Remainder | None
    reason: str


def certify(eng, orb: Orbit, radius: dict[str, float], lam: float, periods: int = 300,
            iters: int = 6, grow: float = 1.25, form: str = "Q") -> Certificate:
    """The linear LMI, then: remainder of its ellipsoid -> LMI with that remainder (inflated by
    `grow`) -> remainder of the new ellipsoid, until the remainder the LMI assumed covers the one
    its ellipsoid produces (then E is invariant for the nonlinear loop, contains the box, and every
    limit holds along every call)."""
    from ha_extract.closed_loop import M_DIR
    m = orb.model
    m._callf = matlab_functions(m, M_DIR)["call"]
    hist = []
    r = lmi(eng, orb, radius, lam, periods)
    if not r.ok:
        return Certificate(False, hist, r, None, f"linear LMI: {r.info}")
    Psi_mat = eng.workspace["ly_Psi"]
    n, L = m.n, len(m.calls)
    Psi = [[[Psi_mat[i][k][j] for k in range(n)] for i in range(n)] for j in range(L + 1)]
    used = None
    for it in range(iters):
        rem = remainder(eng, orb, r.Q, Psi)          # each period starts inside E
        hist.append({"it": it, "W_max_scaled": max(w / s for w, s in zip(rem.W, r.scale)),
                     "info": r.info, "decay": r.decay})
        if used is not None and all(a <= b * (1 + 1e-12) for a, b in zip(rem.W, used.W)) and \
                all(a <= b * (1 + 1e-12) for ca, cb in zip(rem.ckx, used.ckx) for a, b in zip(ca, cb)) and \
                all(a <= b * (1 + 1e-12) for ra, rb in zip(rem.mx, used.mx) for a, b in zip(ra, rb)):
            return Certificate(True, hist, r, rem, "the remainder the LMI assumed covers its ellipsoid's")
        used = Remainder([w * grow for w in rem.W], rem.acc, [[x * grow for x in c] for c in rem.ckx],
                         [[x * grow for x in row] for row in rem.mx])
        r = lmi(eng, orb, radius, lam, periods, used.W, used.ckx, used.mx, form)
        if not r.ok or r.infeasible_limits:
            return Certificate(False, hist, r, rem,
                               f"LMI with the remainder: {r.info}; limits with no margin left: {r.infeasible_limits}")
    return Certificate(False, hist, r, rem, "no fixed point within the iterations")
