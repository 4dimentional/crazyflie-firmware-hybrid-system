"""controllerPid as a CORA hybrid automaton, run by CORA's simulate and compared with the
compiled C code call by call: one fixed mode vector, then switches between reachable mode
vectors (mode-change reset, quaternion mode, body-frame velocity). Skipped without MATLAB/CORA;
marked slow (the network has ~2300 locations, built in ~1.5 min)."""
import random

import pytest

from ha_extract import cora

PID = "src/modules/src/controller/controller_pid.c"
QUANTIZED = ("control->roll", "control->pitch", "control->yaw")     # (int16_t) casts: |err| < 1
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def pid():
    pytest.importorskip("matlab.engine")
    if not (cora.CORA_ROOT / "hybridDynamics").is_dir():
        pytest.skip(f"CORA not at {cora.CORA_ROOT}")
    from ha_extract import api
    ha = api.extract_controller(PID, entry="controllerPid", input_arg="setpoint")
    a = ha.lti.automaton
    vecs = sorted({v for q in a.product for v in q.vectors})
    num = {p: dict(zip(vals, range(len(vals)))) for p, vals in zip(a.domain.c_paths(), a.domain.values.values())}
    rng = random.Random(3)

    def inputs(vec):
        u = {}
        for p in ha.net.inputs:
            if "thrust" in p:
                u[p] = rng.uniform(20000, 50000)
            elif "Quaternion.w" in p:
                u[p] = 1.0
            elif "Quaternion" in p:
                u[p] = rng.uniform(-0.1, 0.1)
            elif "attitude" in p or "gyro" in p:
                u[p] = rng.uniform(-10, 10)
            else:
                u[p] = rng.uniform(-1, 1)
        for p, x in zip(a.domain.c_paths(), vec):           # the mode fields
            u[p] = float(num[p][x]) if x not in ("false", "true") else float(x == "true")
        return u
    return api, ha, vecs, inputs


def compare(api, ha, ins):
    tr = api.simulate(ha, {}, ins)
    ref = api.c_reference(ha, {}, ins)
    assert len(tr.calls) == len(ins) and tr.held_change == 0.0
    for c, r in zip(tr.calls, ref):
        for n, v in r.items():
            if n in QUANTIZED:
                assert abs(c["after"][n] - v) < 1.0, (c["k"], n)
            else:
                assert c["after"][n] == pytest.approx(v, rel=1e-5, abs=1e-5), (c["k"], n)
    return tr


def test_fixed_mode_matches_c(pid):
    api, ha, vecs, inputs = pid
    hold = ("modeAbs", "modeAbs", "modeAbs", "modeDisable", "modeDisable", "modeAbs", "modeDisable", "false")
    assert hold in vecs
    tr = compare(api, ha, [inputs(hold) for _ in range(30)])
    assert len({c["location"] for c in tr.calls}) >= 2        # thrust 0 until the position tick


def test_mode_switches_match_c(pid):
    api, ha, vecs, inputs = pid
    rng = random.Random(11)
    seq = [rng.choice(vecs) for _ in range(8)]
    tr = compare(api, ha, [inputs(seq[k // 8]) for k in range(64)])
    assert len({c["location"] for c in tr.calls}) >= 6
