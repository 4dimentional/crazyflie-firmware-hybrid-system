"""Extract a controller as a CORA hybrid automaton and run it with CORA's own semantics.

    ha = extract_controller("src/modules/src/controller/controller_pid.c", entry="controllerPid",
                            input_arg="setpoint")
    trace = simulate(ha, {}, inputs)          # one dict {C input path: value} per call
    c_reference(ha, {}, inputs)               # the same calls run by the compiled C code
    describe(ha) / to_dot(ha)                 # read back from the CORA object

The automaton is built from the analysis in one pass (discovery -> automaton -> per-call models
-> CORA objects, see cora.py). describe / to_dot read the CORA objects back, so what they show
is what CORA simulates.

Input timing. CORA's simulate takes a piecewise-constant input and restarts at every change of
it; a jump exactly at such a restart is lost (ode45 stops at the interval end without the event
and ignores it at the next start). So the input handed to CORA per call period is 2*u_k on the
first half and 0 on the second (the same integral u_k*T, so z = u_k*T at the call), and the
clock starts at T/4: call k runs at k*T - T/4, inside a zero-input half. The input-only nonlinear
terms w = n(u) of the models are channels of their own, evaluated here from the extracted
expressions for each call.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import sympy as sp

from ha_extract import cora, lti
from ha_extract.automaton import automaton_for
from ha_extract.cdg import function_definitions
from ha_extract.discover import Discovery
from ha_extract.parse import parse_file


@dataclass
class CoraHA:
    eng: object                            # MATLAB engine session
    var: str                               # workspace name of the hybridAutomaton
    net: cora.Net
    source: dict
    lti: lti.LTIResult = field(repr=False, default=None)
    fn: object = field(repr=False, default=None)              # the entry function's cursor

    @property
    def obj(self):
        """The CORA hybridAutomaton object."""
        return self.eng.workspace[self.var]

    @property
    def names(self) -> list[str]:
        return self.net.names

    @property
    def T(self) -> float:
        return self.net.T


@dataclass
class Trace:
    names: list[str]                       # CORA state order
    calls: list[dict]                      # per call: time, location, state after the call
    offset: float                          # call k runs at k*T - offset
    held_change: float                     # largest change of memory/outputs between calls
    log: str = ""


def _mode_values(fn, a, res) -> dict[str, dict[str, float]]:
    """Numbers of the mode values (enum constants) from the compiled code."""
    from ha_extract.harness import Harness
    from ha_extract.project import ProjectIndex
    names = sorted({v for vs in a.domain.values.values() for v in vs if v not in ("true", "false")})
    nums = {}
    if names:
        h = Harness(fn, [fn.location.file.name] + a.callee_files, ProjectIndex(fn.translation_unit))
        nums = h.constants(names)
    out = {}
    for f, p in zip(a.domain.fields, a.domain.c_paths()):
        out[p] = {v: nums[v] if v in nums else float(v == "true") for v in a.domain.values[f]}
    return out


def extract_controller(file: str, entry: str, input_arg: str | None = None, checks: int = 40,
                       plant=None) -> CoraHA:
    """Parse `file`, extract `entry` and build its CORA hybrid automaton. `input_arg`, if given,
    must be one of the input parameters the analysis derives from the code. With a plant
    (plant.Plant) the automaton is the closed loop: see simulate_closed_loop."""
    r = parse_file(file)
    fn = next((c for c in function_definitions(r.tu) if c.spelling == entry), None)
    if fn is None:
        raise ValueError(f"no definition of {entry} in {file}")
    d = Discovery(fn)
    derived = [d.params[i].spelling for i in d.inputs]
    if input_arg is not None and input_arg not in derived:
        raise ValueError(f"{input_arg} is not an input parameter of {entry} (derived: {derived})")
    a, _ = automaton_for(r.tu, fn)
    if a.domain.fields:                                   # locations of the reachable mode vectors
        from ha_extract.commander import search_for
        ms = search_for(fn, a.domain)
        ms.solve()
        a, _ = automaton_for(r.tu, fn, modes=ms.reachable())
    res = lti.build(r.tu, fn, trials=checks, a=a, check=checks > 0, phases=True)
    bad = [c for c in res.checks if not c.ok]
    if bad:
        raise lti.Unsupported(f"per-call models that disagree with the C code: {bad}")
    net = cora.network(res, _mode_values(fn, a, res), plant=plant)
    if plant is not None:
        from ha_extract.closed_loop import PlantSession
        PlantSession.open(cora.engine(), plant)           # the flow functions read its parameters
    var = cora.CoraBuilder(cora.engine()).build(net)
    return CoraHA(cora.engine(), var, net,
                  {"file": file, "entry": entry, "input_parameters": derived,
                   "locations": len(net.locs), "transitions": len(net.trans), "states": net.n},
                  res, fn)


def _inputs(net: cora.Net, input_sequence) -> list[list[float]]:
    rows = []
    for k, u in enumerate(input_sequence):
        if isinstance(u, dict):
            unknown = set(u) - set(net.inputs)
            if unknown:
                raise ValueError(f"call {k}: unknown inputs {sorted(unknown)}")
            rows.append([float(u.get(p, 0.0)) for p in net.inputs])
        else:
            u = [u] if isinstance(u, (int, float)) else list(u)
            if len(u) != len(net.inputs):
                raise ValueError(f"call {k}: expected {len(net.inputs)} inputs {net.inputs}")
            rows.append([float(x) for x in u])
    return rows


def _x0(net: cora.Net, initial_state) -> list[float]:
    x0 = list(net.x0)
    for p, v in (initial_state or {}).items():
        if p not in net.memory + net.outputs:
            raise ValueError(f"{p} is not memory or an output of the automaton")
        x0[net.col(p)] = float(v)
    return x0


_EXTRACT = r"""
{p}isH = {p}hm({p}l);
{p}idx = find({p}isH(2:end) & ~{p}isH(1:end-1)) + 1;
{p}Xa = {p}x(:, {p}idx); {p}ta = {p}t({p}idx); {p}la = {p}l({p}idx);
{p}seg = cumsum([1, diff({p}isH) ~= 0]);
{p}hc = 0;
for {p}s = unique({p}seg({p}isH == 1))
  {p}cols = find({p}seg == {p}s);
  {p}v = {p}x({p}rows, {p}cols);
  {p}hc = max({p}hc, max(max({p}v, [], 2) - min({p}v, [], 2)));
end
"""


def simulate(ha: CoraHA, initial_state, input_sequence) -> Trace:
    """Run CORA's simulate for len(input_sequence) calls of the step function.
    initial_state: memory / outputs by name (default: their values after Init). Each entry of
    input_sequence is one call's inputs: a dict by C input path (missing inputs are 0) or a list
    in ha.net.inputs order."""
    import matlab
    net, eng, p = ha.net, ha.eng, ha.var + "_"
    us = _inputs(net, input_sequence)
    N = len(us)
    syms = [sp.Symbol(u, real=True) for u in net.inputs]
    feats = [sp.lambdify(syms, e, "math", dummify=True) for e in net.features.values()]
    chan = [u + [float(f(*u)) for f in feats] for u in us]
    sig = [[v for ch in chan for v in (2.0 * ch[i], 0.0)] for i in range(len(net.channels))]
    eng.workspace[p + "x0"] = cora.col(_x0(net, initial_state))
    eng.workspace[p + "u"] = cora.mat(sig, 2 * N)
    eng.workspace[p + "hm"] = matlab.double([1.0 if kd == "hold" else 0.0 for _, kd in net.locs])
    eng.workspace[p + "rows"] = matlab.double([float(net.col(x) + 1) for x in net.memory + net.outputs])
    out, err = io.StringIO(), io.StringIO()
    eng.eval(f"{p}pr = struct('x0', {p}x0, 'startLoc', {net.start + 1}, 'finalLoc', 0, 'tStart', 0, "
             f"'tFinal', {N * net.T!r}, 'u', {p}u);", nargout=0, stdout=out, stderr=err)
    eng.eval(f"[{p}t, {p}x, {p}l] = simulate({ha.var}, {p}pr);", nargout=0, stdout=out, stderr=err)
    eng.eval(_EXTRACT.format(p=p), nargout=0, stdout=out, stderr=err)
    Xa = eng.workspace[p + "Xa"]
    ta = eng.workspace[p + "ta"]
    la = eng.workspace[p + "la"]
    ta = [ta] if isinstance(ta, float) else list(ta[0])
    la = [la] if isinstance(la, float) else list(la[0])
    cols = [list(r) for r in Xa] if ta else []
    calls = []
    for k in range(len(ta)):
        calls.append({"k": k + 1, "time": ta[k], "location": net.locs[int(la[k]) - 1][0],
                      "after": {nm: cols[i][k] for i, nm in enumerate(net.names)}})
    for v in ("t", "x", "l", "Xa", "ta", "la", "isH", "idx", "seg", "cols", "v", "s"):
        eng.eval(f"clear {p}{v}", nargout=0)
    return Trace(list(net.names), calls, net.T / 4, float(eng.workspace[p + "hc"]),
                 out.getvalue() + err.getvalue())


def c_reference(ha: CoraHA, initial_state, input_sequence) -> list[dict]:
    """The same calls run by the original C code (compiled on the host): <entry>Init(), the
    memory set as in simulate, then one call per entry of input_sequence with stabilizerStep
    1, 2, ... Returns the memory and outputs after each call."""
    from ha_extract.harness import Harness
    from ha_extract.project import ProjectIndex
    net, res = ha.net, ha.lti
    regs = net.memory + net.outputs
    x0 = _x0(net, initial_state)
    us = _inputs(net, input_sequence)
    h = Harness(ha.fn, [ha.fn.location.file.name] + res.automaton.callee_files,
                ProjectIndex(ha.fn.translation_unit))
    run = h.tracer(net.memory, net.inputs, regs)
    vals = run([x0[net.col(m)] for m in net.memory], [(k + 1, u) for k, u in enumerate(us)])
    return [dict(zip(regs, v)) for v in vals]


# ---------------------------------------------------------------- reading the CORA object back
_READ = r"""
{p}L = {h}.location; {p}TRS = zeros(0,2); {p}G = zeros(0,4); {p}E = zeros(0,4); {p}RV = zeros(0,4);
{p}RC = zeros(0,3); {p}GB = zeros(0,3); {p}EB = zeros(0,3); {p}k = 0;
{p}FA = {p}L(1).contDynamics.A; {p}FB = full({p}L(1).contDynamics.B); {p}Fc = full({p}L(1).contDynamics.c);
for {p}i = 1:numel({p}L)
  for {p}j = 1:numel({p}L({p}i).transition)
    {p}k = {p}k + 1; {p}tr = {p}L({p}i).transition({p}j);
    {p}TRS({p}k,:) = [{p}i, {p}tr.target];
    [{p}r,{p}c,{p}v] = find(sparse({p}tr.guard.A)); {p}G = [{p}G; repmat({p}k,numel({p}r),1), {p}r(:), {p}c(:), {p}v(:)];
    {p}b = {p}tr.guard.b; {p}GB = [{p}GB; repmat({p}k,numel({p}b),1), (1:numel({p}b))', {p}b(:)];
    [{p}r,{p}c,{p}v] = find(sparse({p}tr.guard.Ae)); {p}E = [{p}E; repmat({p}k,numel({p}r),1), {p}r(:), {p}c(:), {p}v(:)];
    {p}b = {p}tr.guard.be; {p}EB = [{p}EB; repmat({p}k,numel({p}b),1), (1:numel({p}b))', {p}b(:)];
    {p}D = sparse({p}tr.reset.A) - speye(size({p}tr.reset.A,1));
    {p}rows = find(any({p}D, 2));
    [{p}r,{p}c,{p}v] = find(sparse({p}tr.reset.A({p}rows,:)));
    {p}RV = [{p}RV; repmat({p}k,numel({p}r),1), {p}rows({p}r(:)), {p}c(:), {p}v(:)];
    {p}RV = [{p}RV; repmat({p}k,numel({p}rows),1), {p}rows(:), zeros(numel({p}rows),1), zeros(numel({p}rows),1)];
    [{p}r,~,{p}v] = find(sparse({p}tr.reset.c(:))); {p}RC = [{p}RC; repmat({p}k,numel({p}r),1), {p}r(:), {p}v(:)];
  end
end
{p}names = arrayfun(@(x) x.name, {p}L, 'UniformOutput', false);
{p}inv = arrayfun(@(x) [find(x.invariant.A), x.invariant.b], {p}L, 'UniformOutput', false);
"""


def describe(ha: CoraHA) -> dict:
    """The automaton as CORA holds it: flow, invariants, guards and resets (rows that differ
    from x+ = x), read back from the MATLAB objects; labels from the extraction."""
    eng, p = ha.eng, ha.var + "_d"
    eng.eval(_READ.format(p=p, h=ha.var), nargout=0)
    get = lambda v: [list(r) for r in eng.workspace[p + v]] if eng.eval(f"size({p}{v},1)") else []
    TRS, G, GB, E, EB, RV, RC = (get(v) for v in ("TRS", "G", "GB", "E", "EB", "RV", "RC"))
    names = list(eng.workspace[p + "names"])
    inv = [list(x[0]) if hasattr(x, "__len__") else [] for x in eng.workspace[p + "inv"]]
    FB = [list(r) for r in eng.workspace[p + "FB"]]
    Fc = [r[0] for r in eng.workspace[p + "Fc"]]
    eng.eval(f"clear {p}*", nargout=0)
    n = ha.net.n
    trs = [{"src": int(s) - 1, "dst": int(d) - 1, "label": ha.net.trans[k].label,
            "guard": {"A": {}, "b": {}, "Ae": {}, "be": {}}, "reset": {}, "offset": {}}
           for k, (s, d) in enumerate(TRS)]
    for k, r, c, v in G:
        trs[int(k) - 1]["guard"]["A"].setdefault(int(r) - 1, {})[int(c) - 1] = v
    for k, r, v in GB:
        trs[int(k) - 1]["guard"]["b"][int(r) - 1] = v
    for k, r, c, v in E:
        trs[int(k) - 1]["guard"]["Ae"].setdefault(int(r) - 1, {})[int(c) - 1] = v
    for k, r, v in EB:
        trs[int(k) - 1]["guard"]["be"][int(r) - 1] = v
    for k, r, c, v in RV:
        row = trs[int(k) - 1]["reset"].setdefault(int(r) - 1, {})
        if c:
            row[int(c) - 1] = v
    for k, r, v in RC:
        trs[int(k) - 1]["offset"][int(r) - 1] = v
    nm = ha.net.names
    flow = {nm[i]: (" + ".join(f"{ha.net.channels[j]}" for j, v in enumerate(FB[i]) if v) or "") +
                   (f"{Fc[i]:g}" if Fc[i] else "") or "0" for i in range(n)}
    locs = [{"name": names[i], "kind": ha.net.locs[i][1],
             "invariant": f"{nm[int(inv[i][0]) - 1]} <= {inv[i][1]:g}" if len(inv[i]) == 2 else ""}
            for i in range(len(names))]
    return {"source": ha.source, "state": nm, "inputs": ha.net.inputs,
            "features": {k: str(v) for k, v in ha.net.features.items()}, "T": ha.T,
            "delta": ha.net.delta, "phases": ha.net.phases, "flow": flow,
            "locations": locs, "transitions": [_text(t, nm) for t in trs]}


def _lin(row: dict, names, off: float = 0.0) -> str:
    terms = []
    for j, a in sorted(row.items()):
        coef = "" if abs(a - 1) < 1e-15 else "-" if abs(a + 1) < 1e-15 else f"{a:.6g}*"
        terms.append(f"{coef}{names[j]}")
    if off or not terms:
        terms.append(f"{off:.6g}")
    return " + ".join(terms).replace("+ -", "- ")


def _text(t: dict, names) -> dict:
    g = t["guard"]
    guard = [f"{_lin(g['A'][i], names)} <= {g['b'][i]:.6g}" for i in sorted(g["A"])] + \
            [f"{_lin(g['Ae'][i], names)} = {g['be'][i]:.6g}" for i in sorted(g["Ae"])]
    guard += [f"0 <= {g['b'][i]:.6g}" for i in sorted(g["b"]) if i not in g["A"]]
    reset = [f"{names[i]}+ = {_lin(row, names, t['offset'].get(i, 0.0))}" for i, row in sorted(t["reset"].items())]
    return {"src": t["src"], "dst": t["dst"], "label": t["label"], "guard": guard, "reset": reset}


def to_dot(ha: CoraHA, max_locations: int = 60) -> str:
    """Graphviz of the CORA automaton (from describe). Larger automata: the hold locations, and
    the micro steps of each call chain drawn as one node per chain."""
    d = describe(ha)
    esc = lambda s: s.replace('"', r'\"')
    group = (lambda name: name) if len(d["locations"]) <= max_locations else \
        (lambda name: name if not name.startswith("E:") else ":".join(name.split(":")[:3]))
    nodes = {}
    for L in d["locations"]:
        nodes.setdefault(group(L["name"]), L)
    lines = ["digraph HA {", "  rankdir=LR; node [shape=box, fontname=monospace]; "
             "edge [fontname=monospace, fontsize=9];"]
    ids = {g: f"n{i}" for i, g in enumerate(nodes)}
    for g, L in nodes.items():
        lines.append(f'  {ids[g]} [label="{esc(g)}\\l{esc(L["invariant"])}\\l"];')
    seen = set()
    for t in d["transitions"]:
        a, b = group(d["locations"][t["src"]]["name"]), group(d["locations"][t["dst"]]["name"])
        if a == b and len(d["locations"]) > max_locations:
            continue
        key = (a, b) if len(d["locations"]) > max_locations else (a, b, len(seen))
        if key in seen:
            continue
        seen.add(key)
        lab = [t["label"]] + (t["guard"] + t["reset"] if len(d["locations"]) <= max_locations else [])
        text = "\\l".join(esc(x) for x in lab) + "\\l"
        lines.append(f'  {ids[a]} -> {ids[b]} [label="{text}"];')
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------- closed loop
def mode_numbers(ha: CoraHA) -> dict[str, dict[str, float]]:
    """Mode field c-path -> {value name: the number the C code uses}."""
    return _mode_values(ha.fn, ha.lti.automaton, ha.lti)


def simulate_closed_loop(ha: CoraHA, session, x0_plant: list[float], setpoints: list[dict],
                         rel_tol: float | None = 1e-10, cast: bool = False, linear: bool = False) -> Trace:
    """CORA's simulate of the closed-loop automaton for len(setpoints) calls. setpoints[k] holds
    the exogenous inputs of call k+1 by C path (missing: 0). rel_tol: ode45 RelTol (AbsTol =
    rel_tol / 100; None: ode45's defaults, CORA's own setting). cast: apply control_t's int16 cast of roll/pitch/yaw before the mixer.
    Each call's entry: physical time of its sensor sample, the hold location after it, the plant
    state latched for it and the controller registers after it."""
    import matlab
    from ha_extract.closed_loop import tolerances
    net, eng, p = ha.net, ha.eng, ha.var + "_"
    if net.plant is None:
        raise ValueError("not a closed-loop automaton (extract_controller(..., plant=...))")
    session.set(rel_tol, cast, linear)
    N, P = len(setpoints), net.period
    x0 = list(net.x0)
    for x, v in zip(net.plant.states, x0_plant):
        x0[net.col(f"plant.{x}")] = float(v)
    U = [[float(sp_k.get(u, 0.0)) for sp_k in setpoints] for u in net.exo]
    eng.workspace[p + "x0"] = cora.col(x0)
    eng.workspace[p + "u"] = cora.mat(U, N)
    eng.workspace[p + "hm"] = matlab.double([1.0 if kd == "hold" else 0.0 for _, kd in net.locs])
    eng.workspace[p + "rows"] = matlab.double([float(net.col(x) + 1) for x in net.memory + net.outputs])
    out, err = io.StringIO(), io.StringIO()
    tol = "" if rel_tol is None else \
        ", 'RelTol', {!r}, 'AbsTol', {!r}".format(*tolerances(rel_tol))   # None: ode45's defaults
    eng.eval(f"{p}pr = struct('x0', {p}x0, 'startLoc', {net.start + 1}, 'finalLoc', 0, 'tStart', 0, "
             f"'tFinal', {N * P!r}, 'u', {p}u{tol});", nargout=0, stdout=out, stderr=err)
    eng.eval(f"[{p}t, {p}x, {p}l] = simulate({ha.var}, {p}pr);", nargout=0, stdout=out, stderr=err)
    eng.eval(_EXTRACT.format(p=p), nargout=0, stdout=out, stderr=err)
    Xa, ta, la = eng.workspace[p + "Xa"], eng.workspace[p + "ta"], eng.workspace[p + "la"]
    ta = [ta] if isinstance(ta, float) else list(ta[0])
    la = [la] if isinstance(la, float) else list(la[0])
    cols = [list(r) for r in Xa] if ta else []
    pc = [net.col(f"plant.{x}") for x in net.plant.states]
    regs = list(net.plant.registers) + [r for r in net.memory + net.outputs if r == "control->controlMode"]
    calls = []
    for k in range(len(ta)):
        calls.append({"k": k + 1, "t": net.T / 2 + k * net.T, "cora_time": ta[k],
                      "location": net.locs[int(la[k]) - 1][0],
                      "plant": [cols[i][k] for i in pc],
                      "regs": {r: cols[net.col(r)][k] for r in regs}})
    for v in ("t", "x", "l", "Xa", "ta", "la", "isH", "idx", "seg", "cols", "v", "s"):
        eng.eval(f"clear {p}{v}", nargout=0)
    log = "\n".join(l for l in (out.getvalue() + err.getvalue()).splitlines()   # the RelTol/AbsTol
                     if "Redundant params" not in l and "show full call stack" not in l)  # warning
    return Trace(list(net.names), calls, net.T / 2, float(eng.workspace[p + "hc"]), log)


def c_closed_loop(ha: CoraHA, session, x0_plant: list[float], setpoints: list[dict],
                  rel_tol: float | None = 1e-10, linear: bool = False) -> list[dict]:
    """The same loop with the original C controller (closed_loop.run_c): same plant, sensors,
    filters, actuator chain and sample/update times; memory starts at the automaton's x0."""
    from ha_extract.closed_loop import run_c
    from ha_extract.project import ProjectIndex
    net = ha.net
    files = [ha.fn.location.file.name] + ha.lti.automaton.callee_files
    return run_c(ha.fn, files, ProjectIndex(ha.fn.translation_unit), net.memory,
                 [net.x0[net.col(m)] for m in net.memory], net.inputs, session, x0_plant, setpoints,
                 net.T, rel_tol, linear)
