"""Reachable setpoint modes (IFDS over the CFGs), and the automaton restricted to them."""
import pytest

from ha_extract import commander as cm
from ha_extract.automaton import automaton_for
from ha_extract.cdg import function_definitions
from ha_extract.parse import parse_file

PID = "src/modules/src/controller/controller_pid.c"
D, A, V = "modeDisable", "modeAbs", "modeVelocity"


@pytest.fixture(scope="module")
def pid_modes():
    r = parse_file(PID)
    fn = next(c for c in function_definitions(r.tu) if c.spelling == "controllerPid")
    a, _ = automaton_for(r.tu, fn, fields="pattern")       # the earlier, name-based field list
    ms = cm.ModeSearch(fn, a.domain.fields, a.domain.values, a.domain.paths, a.domain.member)
    ms.solve()
    return r, fn, a, ms, ms.reachable()


def vec(a, **kw):
    """Mode vector with the given fields; others Disable / false."""
    return tuple(kw.get(f, a.domain.values[f][0]) for f in a.domain.fields)


def from_(modes, v, name):
    return any(name in o for o in modes[v])


def test_everything_is_derived_from_the_code(pid_modes):
    _, fn, a, ms, modes = pid_modes
    assert a.domain.fields == ["x", "y", "z", "roll", "pitch", "yaw", "quat", "velocity_body"]
    assert ms.tracked == "struct setpoint_s" and ms.typedef == "setpoint_t"      # from controllerPid
    files = {f.rsplit("/", 1)[-1] for f in ms.prog.files}
    assert {"stabilizer.c", "commander.c", "crtp_commander_generic.c", "supervisor.c"} <= files
    # entry points: tasks and callbacks found because nothing analysed calls them
    entries = {r.spelling for r in ms.entry_points}
    assert {"stabilizerTask", "commanderCrtpCB", "extRxTask"} <= entries
    assert "velocityDecoder" not in entries                   # reached through packetDecoders[]


def test_function_pointers_resolved_by_type(pid_modes):
    _, _, _, ms, _ = pid_modes
    calls = [c for d in ms.prog.defs.values() for c in d.walk_preorder()
             if c.kind.name == "CALL_EXPR" and "packetDecoders" in " ".join(t.spelling for t in c.get_tokens())]
    targets = {t.spelling for c in calls for t in ms.prog.targets(c)}
    assert {"velocityDecoder", "hoverDecoder", "fullStateDecoder", "stopDecoder"} <= targets
    dispatch = [c for d in ms.prog.defs.values() if d.spelling == "controller"
                for c in d.walk_preorder() if c.kind.name == "CALL_EXPR"]
    assert "controllerPid" in {t.spelling for c in dispatch for t in ms.prog.targets(c)}


def test_each_packet_type_gives_its_mode_vector(pid_modes):
    _, _, a, _, modes = pid_modes
    hl = vec(a, x=A, y=A, z=A, yaw=A)                     # high-level commander / position packet
    assert from_(modes, hl, "crtpCommanderHighLevelGetSetpoint")
    assert from_(modes, vec(a, x=V, y=V, z=V, yaw=V), "velocityDecoder")
    assert from_(modes, vec(a, z=A, roll=A, pitch=A, yaw=V), "zDistanceDecoder")
    assert from_(modes, vec(a, x=V, y=V, z=A, yaw=V, velocity_body="true"), "hoverDecoder")
    assert from_(modes, vec(a, x=A, y=A, z=A, quat=A), "fullStateDecoder")
    assert vec(a) in modes                                 # null setpoint: everything disabled


def test_ternary_is_correlated(pid_modes):
    _, _, a, _, modes = pid_modes
    cppm = {v for v, o in modes.items()
            if any("cppmEmuDecoder" in x and "crtpCommanderRpytDecodeSetpoint" not in x for x in o)}
    # isSelfLevelEnabled ? modeAbs : modeVelocity for both roll and pitch
    assert all(v[3] == v[4] for v in cppm) and {v[3] for v in cppm} == {A, V}


def test_supervisor_level_out_override(pid_modes):
    _, _, a, _, modes = pid_modes
    lvl = [v for v, o in modes.items() if any(any("WarningLevelOut" in e for e in x) for x in o)]
    assert lvl and all(v[0] == D and v[1] == D and v[3] == A and v[4] == A and v[5] == V for v in lvl)


def test_no_intermediate_init_state(pid_modes):
    _, _, a, _, modes = pid_modes
    # extRxInit writes roll, pitch, yaw one after the other before its task starts
    assert vec(a, roll=A) not in modes


def test_unreachable_combinations_are_gone(pid_modes):
    _, _, a, _, modes = pid_modes
    assert len(modes) < 3 ** 7 * 2 // 10
    # x and y are always set together by every producer
    assert not [v for v in modes if (v[0] == A) != (v[1] == A)]


def test_automaton_restricted_to_reachable_modes(pid_modes):
    r, fn, a0, _, modes = pid_modes
    a, _ = automaton_for(r.tu, fn, modes=modes)
    assert a.reachable and a.base
    assert all(v in modes for q in a.product for v in q.vectors)
    assert len(a.product) < len(a0.product) * 100 and all(q.flow is not None for q in a.product)
    assert all(q.origins for q in a.product)


def test_discovered_fields_reach_the_same_tuples(pid_modes):
    """The fields discovered from the branches (discover.py) give the same reachable tuples as
    the pattern-based list (formerly computed by every export run for 5_fields.txt)."""
    r, fn, a, _, modes = pid_modes
    found, _ = automaton_for(r.tu, fn)                     # discovered, nothing named
    assert found.domain.fields == a.domain.fields
    ms = cm.search_for(fn, found.domain)
    ms.solve()
    assert set(ms.reachable()) == set(modes) and len(modes) == 89
