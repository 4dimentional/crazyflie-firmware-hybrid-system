"""controllerPid in closed loop with the plant (plant.target_plant), as the extracted CORA
automaton and as the original C code, from the same initial state with the same setpoints.
Skipped without MATLAB/CORA; slow (the closed-loop network is built in ~2 min)."""
import random

import pytest

from ha_extract import closed_loop as cl, cora, plant as pl

PID = "src/modules/src/controller/controller_pid.c"
pytestmark = pytest.mark.slow
N = 400


@pytest.fixture(scope="module")
def loop():
    pytest.importorskip("matlab.engine")
    if not (cora.CORA_ROOT / "hybridDynamics").is_dir():
        pytest.skip(f"CORA not at {cora.CORA_ROOT}")
    from ha_extract import api
    p = pl.target_plant()
    ha = api.extract_controller(PID, entry="controllerPid", input_arg="setpoint", plant=p)
    ses = cl.PlantSession.open(ha.eng, p)
    mv = api.mode_numbers(ha)
    hold = {path: mv[path][x] for path, x in zip(
        ha.lti.automaton.domain.c_paths(),
        ("modeAbs", "modeAbs", "modeAbs", "modeDisable", "modeDisable", "modeAbs", "modeDisable", "false"))}
    seq = cl.schedule([(0.0, {**hold, "setpoint->position.z": 0.5}),
                       (0.05, {"setpoint->position.x": 0.2, "setpoint->attitude.yaw": 15.0})], N, ha.T)
    x0 = p.hover((0.0, 0.0, 0.5))
    runs = {"HA": api.simulate_closed_loop(ha, ses, x0, seq),
            "HA+cast": api.simulate_closed_loop(ha, ses, x0, seq, cast=True)}
    runs["C"] = api.c_closed_loop(ha, ses, x0, seq)
    return api, ha, p, ses, runs


def largest(p, A, B):
    pos = max(max(abs(a["plant"][i] - b["plant"][i]) for i in range(3)) for a, b in zip(A, B))
    regs = {r: max(abs(a["regs"][r] - b["regs"][r]) for a, b in zip(A, B)) for r in p.registers}
    return pos, regs


def test_network_closes_the_loop(loop):
    _, ha, p, *_ = loop
    net = ha.net
    assert [n for n, k in net.locs if k == "sample"] == [f"S:{t}" for t in dict.fromkeys(net.phases)]
    assert not set(net.exo) & set(p.sensors)                       # the plant provides those
    assert all(f"plant.{x}" in net.names for x in p.states)
    assert all(len(t.Ae) == 1 for t in net.trans)
    assert net.period == pytest.approx(net.T + net.D)


def test_actuator_port_matches_the_firmware(loop):
    """cf_legacy_actuator.m against the compiled firmware chain on random commands: the mixer
    exactly; after battery compensation at most 1 PWM count off (cbrtf's last bit)."""
    _, ha, p, *_ = loop
    rng = random.Random(1)
    rows = [(rng.uniform(-2000, 80000), rng.randint(-32767, 32767), rng.randint(-32767, 32767),
             rng.randint(-32767, 32767), rng.choice([4.2, 3.6])) for _ in range(300)]
    ref = pl.actuator_reference(p.build, rows)
    off = 0
    for row, r in zip(rows, ref):
        k = {**p.actuator_constants(), "vbat": row[4]}
        _, pwm, un, _ = ha.eng.cf_legacy_actuator(*map(float, row[:4]), k, True, nargout=4)
        assert [x[0] for x in un] == r["uncapped"]
        d = max(abs(x[0] - w) for x, w in zip(pwm, r["pwm"]))
        assert d <= 1
        off += d > 0
    assert off <= 3


def test_values_are_held_and_calls_are_one_per_period(loop):
    *_, runs = loop
    for name in ("HA", "HA+cast"):
        tr = runs[name]
        assert len(tr.calls) == N and tr.held_change == 0.0
        assert [c["t"] for c in tr.calls] == pytest.approx([c["t"] for c in runs["C"]])


def test_with_the_int16_cast_the_loop_follows_c(loop):
    """With control_t's int16 cast applied before the mixer, what remains between HA and C is
    float32 (C) against double (CORA) arithmetic in the controller."""
    _, _, p, _, runs = loop
    pos, regs = largest(p, runs["HA+cast"].calls, runs["C"])
    assert pos < 1e-6
    assert regs["control->thrust"] < 0.05


def test_without_the_cast_the_outputs_differ_by_less_than_one(loop):
    _, _, p, _, runs = loop
    pos, regs = largest(p, runs["HA"].calls, runs["C"])
    assert all(regs[r] < 1.0 + 1e-6 for r in ("control->roll", "control->pitch", "control->yaw"))
    assert pos < 1e-3
