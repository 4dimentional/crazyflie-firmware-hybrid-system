"""Mode fields discovered from the controller's branches (backward slice on the CFGs).

The only input is the controller function: which parameters are inputs, and which of their
fields decide branches, is derived from the code. No field or parameter is named."""
from pathlib import Path

import pytest

from ha_extract import commander as cm
from ha_extract.automaton import automaton_for
from ha_extract.cdg import FunctionGraphs, function_definitions
from ha_extract.discover import Discovery
from ha_extract.parse import parse_file

MINI = str(Path(__file__).parent / "data" / "mini_fw" / "ctrl.c")
PID = "src/modules/src/controller/controller_pid.c"


def fn_named(tu, name):
    return next(c for c in function_definitions(tu) if c.spelling == name)


@pytest.fixture(scope="module")
def mini():
    return parse_file(MINI).tu


def test_input_parameters_are_derived(mini):
    assert Discovery(fn_named(mini, "ctrl")).inputs == [0, 1, 2]       # sp, other (const), e (value)
    d = Discovery(fn_named(mini, "ctrl3"))
    assert d.inputs == [0]                                               # o is written through
    assert all(c.name == "sp" for c in d.candidates())                  # o's own fields: never modes


def test_values_are_followed_through_memory(mini):
    """o->m = sp->mode.b (output parameter) and lastC = sp->mode.c (a static read in the next
    step) bring those input fields into the branches on o->m and lastC; o->y = 1.0f brings none."""
    d = Discovery(fn_named(mini, "ctrl3"))
    w = {c.c_path: c.witnesses for c in d.candidates()}
    assert set(w) == {"sp->mode.b", "sp->mode.c"}
    assert any("o.m := sp -> mode . b" in x for x in w["sp->mode.b"])
    assert any("lastC := sp -> mode . c" in x for x in w["sp->mode.c"])
    a, _ = automaton_for(mini, fn_named(mini, "ctrl3"))
    arms = {x["id"]: [y["text"] for y in x["arms"]] for x in a.to_dict()["decisions"]}
    assert arms["L104"] == ["b==Abs", "else"]               # one definition reaches: an exact guard
    assert "L100" not in arms                               # previous step's value: not a mode guard


def test_local_bool_is_traced_back_to_the_input_field(mini):
    d = Discovery(fn_named(mini, "ctrl"))
    cands = d.candidates()
    assert [c.c_path for c in cands] == ["sp->mode.a", "sp->body", "other->mode.b"]
    a = cands[0]
    assert any("usePosition :=" in w for w in a.witnesses)          # if (usePosition) <- sp->mode.a == mAbs
    assert any("bytes [0,4) read by memcmp()" in w for w in a.witnesses)


def test_fields_are_keyed_by_parameter_and_declaration(mini):
    """other->mode.b and sp->mode.b are the same declarations under different input parameters:
    two keys. Internal state with the same field names (shadow.mode.c, shadow.body) and a bool of
    an internal object (gainA.enable) are never candidates."""
    d = Discovery(fn_named(mini, "ctrl"))
    keys = {c.c_path: c.key for c in d.candidates()}
    assert keys["other->mode.b"][0] == 1 and keys["sp->mode.a"][0] == 0
    assert {"shadow.mode.c", "shadow.body", "gainA.enable"} <= d.others()["state"]
    assert "sp->level" in d.others()["input (not finite)"]


def test_byte_compare_reads_only_the_bytes_it_is_given(mini):
    d = Discovery(fn_named(mini, "ctrl"))                   # memcmp(&sp->mode, &prev2, 4): field a only
    assert "sp->mode.b" not in [c.c_path for c in d.candidates()]
    d2 = Discovery(fn_named(mini, "ctrl2"))                 # sizeof(prev): all three
    assert [c.c_path for c in d2.candidates()] == ["sp->mode.a", "sp->mode.b", "sp->mode.c"]


def test_mode_change_needs_a_whole_struct_compare_with_its_previous_copy(mini):
    for name, expect in (("ctrl2", None), ("ctrl", "compares 4 of 12 bytes")):
        fn = fn_named(mini, name)
        d = Discovery(fn)
        slots = {c.key: i for i, c in enumerate(d.candidates())}
        g = FunctionGraphs(fn)
        conds = [n.cond for n in g.cfg.nodes if n.kind == "if" and "Changed" in
                 " ".join(t.spelling for t in n.cond.get_tokens())]
        assert [d.mode_change(c, slots) for c in conds] == [expect]


def test_guards_use_the_resolved_conditions(mini):
    a, _ = automaton_for(mini, fn_named(mini, "ctrl"))
    arms = {d["id"]: [x["text"] for x in d["arms"]] for d in a.to_dict()["decisions"]}
    assert arms["L46"] == ["a==Abs", "else"]                # if (usePosition)
    assert arms["L60"] == ["body", "else"]
    assert arms["L51"] == ["b==Vel", "else"]                # other->mode.b
    assert a.domain.c_paths() == ["sp->mode.a", "sp->body", "other->mode.b"]


def test_tuples_from_the_discovered_fields(mini):
    """Fields from two input parameters: one search per parameter, joint vectors = product."""
    fn = fn_named(mini, "ctrl")
    a, _ = automaton_for(mini, fn)
    ms = cm.search_for(fn, a.domain, files=[MINI])
    assert isinstance(ms, cm.MultiSearch)
    ms.solve()
    assert set(ms.reachable()) == {("mAbs", "true", "mVel")}


@pytest.fixture(scope="module")
def pid():
    r = parse_file(PID)
    fn = fn_named(r.tu, "controllerPid")
    by_name, _ = automaton_for(r.tu, fn, fields="pattern")
    found, _ = automaton_for(r.tu, fn)
    return fn, by_name, found


def test_controller_pid_fields_match_the_pattern_list(pid):
    _, by_name, found = pid
    d = found.domain.disc
    assert [d.params[i].spelling for i in d.inputs] == ["setpoint", "sensors", "state", "stabilizerStep"]
    assert found.domain.paths == by_name.domain.paths
    assert found.domain.fields == by_name.domain.fields == \
        ["x", "y", "z", "roll", "pitch", "yaw", "quat", "velocity_body"]
    quat = next(c for c in d.candidates() if c.leaf.access == "mode.quat")
    assert any("memcmp" in w for w in quat.witnesses) and any("L106" in w for w in quat.witnesses)
    vb = next(c for c in d.candidates() if c.leaf.access == "velocity_body")
    assert all("position_controller_pid.c" in w for w in vb.witnesses)
    assert any(s.endswith("enableDFilter") for s in d.others()["state"])     # PID objects: never modes


def test_controller_pid_automaton_is_unchanged(pid):
    _, by_name, found = pid
    a, b = by_name.to_dict(), found.to_dict()
    assert {k for k in a if a[k] != b.get(k)} == {"domain", "event_resets"}
    assert b["event_resets"][0]["event"] == "mode_change"
    # discovery adds the fields the mode-change compare reads (memcmp of the mode struct)
    assert [{k: v for k, v in e.items() if k != "fields"} for e in b["event_resets"]] == a["event_resets"]
    assert b["event_resets"][0]["fields"] == [f"setpoint->mode.{f}" for f in
                                              ("x", "y", "z", "roll", "pitch", "yaw", "quat")]
