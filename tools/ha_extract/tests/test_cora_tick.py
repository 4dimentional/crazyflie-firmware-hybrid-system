"""First fitness case for the CORA export: a value written in a tick and branched on in the same
tick (tests/data/mini_fw/tick.c).

    if (RATE_DO_EXECUTE(TICK_RATE, step)) {
      v = in->a - 2*acc;                       block 1: write
      if (v > 1) acc = 0; else acc += 0.5*v;   block 2: branch on the value just written
    }
    out->y = acc;                              every call

The automaton is built by the extractor (api.extract_controller): one jump sequence per call of
tickCtrl, the tick on every second call. It is run by CORA's simulate; the reference is the C
function itself, called once per input. The MATLAB tests are skipped without MATLAB or CORA."""
import random
from pathlib import Path

import pytest

from ha_extract import cora, lti
from ha_extract.automaton import automaton_for
from ha_extract.cdg import function_definitions
from ha_extract.parse import parse_file

TICK = str(Path(__file__).parent / "data" / "mini_fw" / "tick.c")
N = 200


def test_network_from_the_tick_model():
    """No MATLAB: the network alone. Phase 0 (even step) runs the tick, phase 1 only
    out->y = acc. The tick's branch is one site step with two sides; its guard is over the value
    at the start of the call (v substituted), the input read as z/T."""
    r = parse_file(TICK)
    fn = next(c for c in function_definitions(r.tu) if c.spelling == "tickCtrl")
    res = lti.build(r.tu, fn, check=False, workers=1, phases=True)
    net = cora.network(res, {})
    assert net.names == ["acc", "out->y", "s[0]", "phase", "z[in->a]", "c", "mu"]
    assert net.phases == ["TICK_RATE", "none"] and net.T == pytest.approx(0.001)
    c = net.col
    sides = {t.label: t for t in net.trans if t.label.startswith("if[")}
    t, f = sides["if[(v@L17 > 1)]=true"], sides["if[(v@L17 > 1)]=false"]
    assert t.A == [{c("acc"): 2.0, c("z[in->a]"): -1000.0}] and t.b == [-1.0]   # in->a - 2 acc >= 1
    assert f.A == [{c("acc"): -2.0, c("z[in->a]"): 1000.0}] and f.b == [1.0]    # in->a - 2 acc <= 1
    assert t.R[c("s[0]")] == {} and f.R[c("s[0]")] == {c("z[in->a]"): 500.0}   # 0 | 0.5 in->a
    upd = {tr.label: tr for tr in net.trans if tr.label.startswith("update")}
    assert upd["update q0 TICK_RATE"].R[c("acc")] == {c("s[0]"): 1.0}
    none = upd["update q0 none"].R
    assert none[c("out->y")] == {c("acc"): 1.0} and none.get(c("acc"), {c("acc"): 1.0}) == {c("acc"): 1.0}


@pytest.fixture(scope="module")
def run():
    pytest.importorskip("matlab.engine")
    if not (cora.CORA_ROOT / "hybridDynamics").is_dir():
        pytest.skip(f"CORA not at {cora.CORA_ROOT}")
    from ha_extract import api
    ha = api.extract_controller(TICK, entry="tickCtrl", input_arg="in")
    rng = random.Random(7)
    ins = [{"in->a": 3.0 * rng.random() - 1.0} for _ in range(N)]        # both sides occur
    x0 = {"acc": 0.3}
    return api, ha, ins, api.simulate(ha, x0, ins), api.c_reference(ha, x0, ins)


def test_cora_holds_the_extracted_objects(run):
    api, ha, *_ = run
    d = api.describe(ha)
    assert d["flow"]["z[in->a]"] == "in->a" and d["flow"]["acc"] == "0" and d["flow"]["c"] == "1"
    labels = {t["label"] for t in d["transitions"]}
    assert {"if[(v@L17 > 1)]=true", "if[(v@L17 > 1)]=false", "update q0 TICK_RATE"} <= labels
    assert "in" in d["source"]["input_parameters"] and "out" not in d["source"]["input_parameters"]


def test_input_arg_must_be_an_input_parameter(run):
    api, *_ = run
    with pytest.raises(ValueError, match="not an input parameter"):
        api.extract_controller(TICK, entry="tickCtrl", input_arg="out")


def test_check1_values_are_held_between_calls(run):
    *_, tr, _ = run
    assert tr.held_change == 0.0


def test_check2_one_call_per_input(run):
    _, _, ins, tr, _ = run
    assert len(tr.calls) == len(ins)
    assert all(c["location"] == "H:q0" and c["after"]["c"] < 0.25 * 0.001 for c in tr.calls)


def test_check3_branch_on_the_written_value_matches_c(run):
    _, _, ins, tr, ref = run
    sides = set()
    acc = 0.3
    for k, (got, want) in enumerate(zip(tr.calls, ref)):
        for n in ("acc", "out->y"):
            assert got["after"][n] == pytest.approx(want[n], rel=1e-6, abs=1e-6), (k, n)
        if (k + 1) % 2 == 0:                                                # a tick
            sides.add(ins[k]["in->a"] - 2 * acc > 1)
        acc = want["acc"]
    assert sides == {True, False}


def test_check4_call_timing(run):
    """Call k runs at k*T - T/4 (inside the zero-input half of its period); the state after it
    is reached a few micro steps later, before the next period's input starts."""
    _, ha, _, tr, _ = run
    T = ha.T
    for k, c in enumerate(tr.calls, 1):
        assert k * T - T / 4 < c["time"] < k * T


def test_channels_read_only_known_inputs():
    """Every C input an input-only nonlinear channel reads is itself an input of the network."""
    from ha_extract.commander import search_for
    r = parse_file("src/modules/src/controller/controller_pid.c")
    fn = next(c for c in function_definitions(r.tu) if c.spelling == "controllerPid")
    a, _ = automaton_for(r.tu, fn)
    ms = search_for(fn, a.domain)
    ms.solve()
    a, _ = automaton_for(r.tu, fn, modes=ms.reachable())
    res = lti.build(r.tu, fn, check=False, a=a, phases=True)
    mv = {p: {v: float(i) for i, v in enumerate(vals)} for p, vals in zip(a.domain.c_paths(), a.domain.values.values())}
    net = cora.network(res, mv)
    assert net.features
    assert {str(s) for e in net.features.values() for s in e.free_symbols} <= set(net.inputs)
    assert all(len(t.Ae) == 1 for t in net.trans)            # CORA events: one equality (the clock)
