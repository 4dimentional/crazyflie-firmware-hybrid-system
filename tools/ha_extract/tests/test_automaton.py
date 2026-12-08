"""Step 4: hybrid automaton (network of automata) from the instance tree."""
import pytest

from ha_extract.automaton import build_automaton
from ha_extract.pattern import match_function
from ha_extract.patterns_controller import CONTROLLER_PATTERNS

MELLINGER = "src/modules/src/controller/controller_mellinger.c"
PID = "src/modules/src/controller/controller_pid.c"


def automaton(fn, split="reset"):
    roots = match_function(fn.g, fn.macros, CONTROLLER_PATTERNS)
    return build_automaton(fn.g, roots, fn.macros, split)


def comp(a, i):
    return a.components[i]


def eqs(loc):
    return {d.name: d.expr for d in loc.defs}


# A small controller with the same shape as the real ones, self-contained.
TOY = """\
typedef enum { modeDisable = 0, modeAbs, modeVelocity } stab_mode_t;
typedef struct { stab_mode_t x; stab_mode_t z; } setpoint_mode_t;
typedef struct { float thrust; setpoint_mode_t mode; } setpoint_t;
static float out, integ, cmd;
void reset(void);
void ctrl(const setpoint_t *sp, float e) {
  if (sp->mode.z == modeAbs) {
    integ += e;
    cmd = integ;
  } else if (sp->mode.z == modeVelocity) {
    cmd = e;
  } else {
    cmd = sp->thrust;
  }
  if (cmd > 1.0f)
    cmd = 1.0f;
  if (cmd > 0) {
    out = cmd;
  } else {
    out = 0;
    reset();
  }
}
"""


def test_toy_network(snippet):
    a = automaton(snippet(TOY, "ctrl"))
    assert a.domain.fields == ["x", "z"] and a.domain.size == 9
    assert (a.state, a.inputs, a.outputs) == (["integ"], ["e", "sp->thrust"], ["cmd", "integ", "out"])
    assert [(c.id, c.kind, len(c.locations)) for c in a.components] == [("A1", "mode", 3), ("A2", "guard", 2)]
    assert len(a.product) == 6

    z_abs, z_vel, z_dis = comp(a, 0).locations
    assert (z_abs.name, z_abs.inv) == ("z==Abs", "z=Abs")
    assert eqs(z_abs)["integ@L8"] == "integ + e"            # the integrator runs only in z==Abs
    assert eqs(z_vel)["integ@L7φ"] == "integ"               # held elsewhere
    assert z_dis.inv == "z=Disable" and eqs(z_dis)["cmd@L13"] == "sp->thrust"
    assert len(comp(a, 0).edges) == 6 and all(e["trigger"] == "mode" for e in comp(a, 0).edges)

    flying, idle = comp(a, 1).locations
    assert flying.inv == "cmd > 0" and idle.inv == "!(cmd > 0)"
    assert idle.resets == ["reset()"] and eqs(idle)["out@L20"] == "0"
    to_idle = next(e for e in comp(a, 1).edges if e["to"] == idle.id)
    assert to_idle["reset"] == [] and to_idle["guard"] == "!(cmd > 0)"
    assert to_idle["effects_in_destination_flow"] == ["reset()"]

    shared = {d.name: d.expr for d in a.shared_defs}
    assert shared["cmd@L15?"] == "ite(cmd@L7φ > 1.0f, cmd@L16, cmd@L7φ)"   # the clamp is not a location
    assert a.shared_updates == {"cmd": "cmd@L15?", "integ": "integ@L7φ", "out": "out@L17φ"}


def test_toy_split_policies(snippet):
    f = snippet(TOY, "ctrl")
    assert [len(c.locations) for c in automaton(f, "none").components] == [3]
    assert [len(c.locations) for c in automaton(f, "all").components] == [3, 2, 2]   # the clamp too


def test_mellinger_network(firmware):
    a = automaton(firmware(MELLINGER, "controllerMellinger"))
    assert [(c.decisions, len(c.locations)) for c in a.components] == [
        (["L152"], 4), (["L181"], 4), (["L306"], 2)]
    assert len(a.product) == 32
    assert a.state == sorted(f"self->{f}" for f in (
        "i_error_x", "i_error_y", "i_error_z", "i_error_m_x", "i_error_m_y", "i_error_m_z",
        "prev_omega_roll", "prev_omega_pitch", "prev_setpoint_omega_roll", "prev_setpoint_omega_pitch"))
    assert "self->kp_xy" in a.params and "self->kp_xy" not in a.state

    position, manual, fallback_z, fallback = comp(a, 1).locations
    assert position.inv == "x=Abs && y=Abs && z=Abs" and position.vectors == 9
    assert eqs(position)["thrust@L181φ"] == "thrust@L190"
    assert eqs(manual)["thrust@L220"] == "setpoint->thrust"
    assert fallback_z.name == "else ▸ z==Disable" and fallback.name == "else ▸ else"

    flying, idle = comp(a, 2).locations
    assert flying.updates["self->i_error_x"] == "self->i_error_x@L174"
    assert idle.updates["self->i_error_x"] == "self->i_error_x@L95"           # inlined reset body
    assert eqs(idle)["self->i_error_x@L95"] == "0"
    assert idle.resets == ["controllerMellingerReset(self)"]
    assert [e["reset"] for e in comp(a, 2).edges] == [[], []]
    assert [e["effects_in_destination_flow"] for e in comp(a, 2).edges] == [["controllerMellingerReset(self)"], []]

    shared = {d.name: d.expr for d in a.shared_defs}
    assert shared["err_d_roll@L273?"].startswith("ite(self->prev_omega_roll == self->prev_omega_roll")
    assert all(d.rates == ("ATTITUDE_RATE",) for d in a.shared_defs if d.line > 135)
    assert a.event_resets == []


def test_pid_network(firmware):
    a = automaton(firmware(PID, "controllerPid"))
    pos = "position_controller_pid:"
    assert [(c.decisions, len(c.locations)) for c in a.components] == [
        (["L87"], 4), (["L121", f"{pos}L229"], 3), (["L124", f"{pos}L219", f"{pos}L224"], 13),
        (["L134"], 2), (["L137"], 2), (["L163"], 2)]
    assert a.domain.fields[-1] == "velocity_body" and a.domain.size == 3 ** 7 * 2
    assert len(a.event_resets) == 1
    event = a.event_resets[0]
    assert event["line"] == 81 and event["event"] == "mode_change"
    assert event["guard"] == "setpointModeChanged ( setpoint )"
    assert event["calls"] == ["controllerPidReinitialize"]
    assert event["fields"] == [f"setpoint->mode.{name}" for name in ("x", "y", "z", "roll", "pitch", "yaw", "quat")]
    assert event["phase"] == "before_location_flow" and event["frequency"] == "once_per_call"
    mode_edges = [e for c in a.components[:5] for e in c.edges]
    assert mode_edges and all(e["reset"] == [] for e in mode_edges)
    assert all(e["effects_in_destination_flow"] == [] for e in mode_edges)

    # state found inside the called functions (other files)
    for x in ("this.pidZ.pid.integ", "this.pidVX.pid.integ", "pidRollRate.integ", "pidRoll.prevMeasured",
              "this.pidX.pid.dFilter.delay_element_1", "actuatorThrust", "attitudeDesired.yaw"):
        assert x in a.state, x
    assert "pidRoll.outP" in a.held and "pidRoll.outP" not in a.state      # logged, never read back
    assert "pidRoll.kp" in a.params

    z_dis, z_abs, z_vel = a.components[1].locations
    assert (z_abs.inv, z_dis.inv, z_vel.inv) == ("z=Abs", "z=Disable", "z=Velocity")
    integ = {d.name: d.expr for d in z_abs.defs}["this.pidZ.pid.integ@pid:L108"]
    assert integ == "this.pidZ.pid.integ + (this.pidZ.pid.error@pid:L62 * this.pidZ.pid.dt)"
    assert z_dis.updates["this.pidZ.pid.integ"] == "this.pidZ.pid.integ"          # held: PID not run
    idle = a.components[5].locations[0]
    assert idle.inv == "control -> thrust == 0"
    assert idle.updates["this.pidZ.pid.integ"] == "this.pidZ.pid.integ@pid:L155"  # pidReset
    assert "this.pidZ.pid.integ" in idle.overrides
    assert {d.name: d.expr for d in idle.defs}["this.pidZ.pid.integ@pid:L155"] == "0"

    yaw_vel = a.components[0].locations[0]
    assert {d.name: d.expr for d in yaw_vel.defs}["attitudeDesired.yaw@L91?"].startswith("ite(yawMaxDelta@L90 != 0.0f")
    shared = {d.name: d.expr for d in a.shared_defs}
    assert shared["actuatorThrust@L115?"].startswith("ite(tick(POSITION_RATE), actuatorThrust@position_controller_pid:L")
    assert not [n for n in a.notes if "differs" in n or "depends" in n]
