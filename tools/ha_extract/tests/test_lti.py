"""Step 5: per-location linear models of the PID controller, checked against the compiled C."""
import shutil

import pytest
import sympy as sp

from ha_extract import lti
from ha_extract.automaton import automaton_for
from ha_extract.cexpr import parse
from ha_extract.cdg import function_definitions
from ha_extract.parse import parse_file

PID = "src/modules/src/controller/controller_pid.c"
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc for the C harness")


@pytest.fixture(scope="module")
def pid():
    r = parse_file(PID)
    fn = next(c for c in function_definitions(r.tu) if c.spelling == "controllerPid")
    a, _ = automaton_for(r.tu, fn)
    z = a.components[1]                                   # z: Disable / Abs / Velocity
    z_abs = next(loc for loc in z.locations if loc.inv == "z=Abs")
    # the flat location that differs from the base only in the z automaton's location
    base_parts = {c.id: tuple(x for x in next(q for q in a.product if q.id == a.base).signature
                              if x[0] in c.ids) for c in a.components}
    q_zabs = next(q for q in a.product if q.flow is not None
                  and tuple(x for x in q.signature if x[0] in z.ids) == z_abs.part
                  and all(tuple(x for x in q.signature if x[0] in c.ids) == base_parts[c.id]
                          for c in a.components if c is not z))
    res = lti.build(r.tu, fn, trials=30, locations=[a.base, q_zabs.id], a=a)
    return res, q_zabs.id


def linear_side(lin, e):
    """e with every saturation on its linear side (branch sites on their 'false' side)."""
    for x in reversed(lin.sites):
        e = e.xreplace({x.sym: x.arg if x.kind in ("sat", "wrap") else x.b})
    for x in reversed(lin.sites):
        e = e.xreplace({x.sym: x.arg if x.kind in ("sat", "wrap") else x.b})
    return e


def coeffs(lin, row):
    e = linear_side(lin, lin.exprs[row])
    return {str(s): float(e.diff(s)) for s in e.free_symbols}


def site_of(lin, row):
    (sym,) = lin.exprs[row].free_symbols
    return next(x for x in lin.sites if x.sym == sym)


def test_parser_round_trip():
    assert parse("ite(tick(ATTITUDE_RATE), x@pid:L108, x)")[0] == "call"
    assert parse("(float)(1.0f / ATTITUDE_RATE)") == ("cast", "float", ("bin", "/", ("num", 1.0),
                                                                          ("ref", None, "ATTITUDE_RATE")))
    assert parse("r_error@L164.z") == ("ref", "r_error@L164", ".z")


def test_tick_maps_follow_rate_do_execute(pid):
    res, _ = pid
    assert [(t.name, t.step) for t in res.maps] == [("ATTITUDE_RATE", 2),
                                                     ("ATTITUDE_RATE+POSITION_RATE", 10)]
    hy = lti.hybrid_spec(res)                             # one clock per rate
    assert hy["clocks"] == {"tau_ATTITUDE_RATE": 1 / 500, "tau_POSITION_RATE": 1 / 100}
    assert [j["guard"] for j in hy["jumps"]] == [
        "tau_ATTITUDE_RATE = 0.002 && tau_POSITION_RATE < 0.01",
        "tau_ATTITUDE_RATE = 0.002 && tau_POSITION_RATE = 0.01"]


def test_roll_rate_pid_matches_its_gains(pid):
    res, _ = pid
    a = res.automaton
    base = res.lins[a.base][0]                            # attitude tick, roll in velocity mode
    kp, ki, kd, dt = (res.values[f"pidRollRate.{k}"] for k in ("kp", "ki", "kd", "dt"))
    c = coeffs(base, "pidRollRate.integ")
    assert c["pidRollRate.integ"] == 1.0
    assert c["sensors->gyro.x"] == pytest.approx(-dt) and c["setpoint->attitudeRate.roll"] == pytest.approx(dt)
    assert coeffs(base, "pidRollRate.prevMeasured") == {"sensors->gyro.x": 1.0}
    out = coeffs(base, "control->roll")                   # kp·e + kd·(prev - gyro)/dt + ki·integ'
    assert out["pidRollRate.integ"] == pytest.approx(ki)
    assert out["pidRollRate.prevMeasured"] == pytest.approx(kd / dt, rel=1e-6)
    assert out["sensors->gyro.x"] == pytest.approx(-(kp + kd / dt + ki * dt), rel=1e-6)
    assert base.quantized["control->roll"] == 1.0          # int16 output
    integ = site_of(base, "pidRollRate.integ")             # integrator clamp: a saturation automaton
    lim = res.values["pidRollRate.iLimit"]
    assert integ.kind == "sat" and (float(integ.lo), float(integ.hi)) == (-lim, lim)
    assert [n for n, _, _ in integ.sides()] == ["low", "linear", "high"]
    out_site = site_of(base, "control->roll")              # int16 output saturation
    assert out_site.quant and float(out_site.hi) == res.values["INT16_MAX"]


def test_models_match_compiled_c_including_saturated_sides(pid):
    res, _ = pid
    assert res.checks and all(c.status == "match" for c in res.checks), \
        [(c.location, c.tick, c.status, c.passed, c.in_region) for c in res.checks]
    assert all(not lin.rejected for lins in res.lins.values() for lin in lins)
    assert all(c.saturated > 0 and c.sites_hit > 0 for c in res.checks)    # saturations exercised


def test_z_abs_switches_in_the_position_pid(pid):
    res, q_zabs = pid
    a = res.automaton
    base = {l.tick: l for l in res.lins[a.base]}
    zabs = {l.tick: l for l in res.lins[q_zabs]}
    both = "ATTITUDE_RATE+POSITION_RATE"
    changed = lti._changed_rows(base[both], zabs[both])
    assert {"this.pidZ.pid.integ", "actuatorThrust"} <= set(changed)
    assert "this.pidZ.pid.integ" in base[both].unchanged     # z==Disable: position PID held
    c = coeffs(zabs[both], "this.pidZ.pid.integ")
    dt = res.values["this.pidZ.pid.dt"]
    assert c["setpoint->position.z"] == pytest.approx(dt) and c["state->position.z"] == pytest.approx(-dt)
    # on attitude-only ticks the position loop does not run
    assert "this.pidZ.pid.integ" in zabs["ATTITUDE_RATE"].unchanged


def test_attach_adds_sampled_data_dynamics(pid):
    res, q_zabs = pid
    lti.attach(res)
    a = res.automaton
    assert a.continuous["flow"].startswith("x' = 0") and len(a.continuous["jumps"]) == 2
    assert "tau_POSITION_RATE' = 1" in a.continuous["flow"]
    z_abs = next(loc for loc in a.components[1].locations if loc.inv == "z=Abs")
    assert z_abs.dynamics["model"] == q_zabs and "this.pidZ.pid.integ" in z_abs.dynamics["changed_rows"]
    names = {s["name"] for s in a.saturations}
    assert "sat[pidRollRate.integ@pid:L108]" in names and "sat[this.pidZ.pid.integ@pid:L108]" in names
    assert "s := sat" in a.continuous["jumps"][0]["reset"]


def test_park_matrices_carry_the_pid_gains(pid):
    """A, B, C, D of Park et al. (all saturations on their linear side) for the roll-rate PID."""
    res, _ = pid
    lin = res.lins[res.automaton.base][0]                 # attitude tick
    pk = lin.park()
    kp, ki, kd, dt = (res.values[f"pidRollRate.{k}"] for k in ("kp", "ki", "kd", "dt"))
    x, u, y = lin.states.index, lin.inputs.index, lin.outputs.index
    i = x("pidRollRate.integ")
    assert float(pk["A"][i][i]) == 1.0
    assert float(pk["B"][i][u("sensors->gyro.x")]) == pytest.approx(-dt)
    r = y("control->roll")
    assert float(pk["C"][r][i]) == pytest.approx(ki)
    assert float(pk["C"][r][x("pidRollRate.prevMeasured")]) == pytest.approx(kd / dt, rel=1e-6)
    assert float(pk["D"][r][u("sensors->gyro.x")]) == pytest.approx(-(kp + kd / dt + ki * dt), rel=1e-6)
    assert "[control->roll, pidRollRate.integ] = 500" in lti.matrices_report(res)


@pytest.fixture(scope="module")
def pid_reach():
    """The automaton over the reachable mode vectors (every flat location has its own flow)."""
    from ha_extract.commander import search_for
    r = parse_file(PID)
    fn = next(c for c in function_definitions(r.tu) if c.spelling == "controllerPid")
    a0, _ = automaton_for(r.tu, fn)
    ms = search_for(fn, a0.domain)
    ms.solve()
    a, _ = automaton_for(r.tu, fn, modes=ms.reachable())
    prod = a.to_dict()["product"]
    quat = next(q["id"] for q in prod if "quat=Abs" in q["invariant"]["mode"]     # yaw from the
                and "yaw=Disable" in q["invariant"]["mode"]                         # quaternion, while
                and all(g.startswith("!") for g in q["invariant"]["guard"]))        # flying (thrust != 0)
    stop = next(q["id"] for q in prod if "z=Velocity" in q["invariant"]["mode"]
                and any("thrust == 0" in g and not g.startswith("!") for g in q["invariant"]["guard"]))
    res = lti.build(r.tu, fn, trials=30, locations=[quat, stop], a=a)
    return res, quat, stop


def test_reinitialised_constants_are_frozen(pid_reach):
    """In a thrust == 0 location the step re-initialises the PIDs (filterReset writes
    enableDFilter and the filter coefficients) with the values Init gave them: they are
    constants of the automaton, so the filter branch is decided and no row is rejected."""
    res, _, stop = pid_reach
    pos = next(l for l in res.lins[stop] if "POSITION_RATE" in l.tick)
    assert not pos.rejected
    assert "this.pidVZ.pid.enableDFilter" in pos.frozen
    assert not any("dFilter.b0" in s or "enableDFilter" in s for s in pos.states)


def test_thrust_zero_cannot_happen_when_the_position_pid_runs(pid_reach):
    """thrust = constrain(max(raw, thrustMin), 0, UINT16_MAX) >= thrustMin > 0 in the position
    tick: the region thrust == 0 is proved empty (exact LP over the sides of its sites)."""
    res, _, stop = pid_reach
    (chk,) = [c for c in res.checks if c.location == stop and "POSITION_RATE" in c.tick]
    assert chk.status == "empty region" and chk.ok
    att = next(l for l in res.lins[stop] if "POSITION_RATE" not in l.tick)
    assert not lti.region_empty(att)                       # attitude-only tick: thrust 0 is possible


def test_struct_returning_function_is_executed(pid_reach):
    """quat2rpy(mkquat(...)) returns a struct: executed, rpy.z is an expression of the
    quaternion inputs (fsqr expanded from its definition), and the model matches the C code."""
    res, quat, _ = pid_reach
    for lin in res.lins[quat]:
        assert not lin.rejected
        assert {"setpoint->attitudeQuaternion.w", "setpoint->attitudeQuaternion.z"} <= set(lin.inputs)
        assert not any("fsqr" in str(e) for e in lin.exprs.values())
    assert all(c.status == "match" for c in res.checks if c.location == quat)
