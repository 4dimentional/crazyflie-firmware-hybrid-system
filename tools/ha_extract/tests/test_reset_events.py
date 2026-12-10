"""The component export and CORA consume one shared mode-reset specification."""

import json

import pytest

from ha_extract.automaton import automaton_dot, automaton_for, domain_from_discovery, report
from ha_extract.cdg import function_definitions
from ha_extract.discover import Discovery
from ha_extract.parse import parse_file


@pytest.fixture(scope="module")
def pid():
    parsed = parse_file("src/modules/src/controller/controller_pid.c")
    assert parsed.ok, parsed.errors
    function = next(f for f in function_definitions(parsed.tu) if f.spelling == "controllerPid")
    domain = domain_from_discovery(Discovery(function))
    base = {
        "x": "modeDisable", "y": "modeDisable", "z": "modeAbs",
        "roll": "modeAbs", "pitch": "modeAbs", "yaw": "modeVelocity",
        "quat": "modeDisable", "velocity_body": "false",
    }
    samples = [base, dict(base, velocity_body="true"), dict(base, z="modeVelocity"),
               dict(base, z="modeDisable"), dict(base, quat="modeAbs")]
    allowed = {}
    for sample in samples:
        vector = tuple(sample[name] for name in domain.fields)
        allowed[vector] = [("test", "reset scope")]
    automaton, _ = automaton_for(parsed.tu, function, modes=allowed)
    return automaton


def test_json_keeps_watched_fields_and_the_actual_reset_body(pid):
    exported = json.loads(json.dumps(pid.to_dict()))
    event = exported["event_resets"][0]
    assert exported["reset_semantics_version"] == 2
    assert event["fields"] == [f"setpoint->mode.{name}" for name in ("x", "y", "z", "roll", "pitch", "yaw", "quat")]
    assert event["condition"] == "any_compared_field_changed"
    assert event["snapshot_update"] == "every_call_after_comparison_before_reset"
    assert all(register["initial"] == 0 for register in event["previous"])
    definitions = {definition["name"]: definition["expr"] for definition in event["effect"]["equations"]}
    for integral in ("this.pidZ.pid.integ", "this.pidVZ.pid.integ"):
        final_expression = event["effect"]["updates"][integral]
        assert definitions.get(final_expression, final_expression) == "0"


def test_mode_resets_are_shared_instead_of_attached_to_component_edges(pid):
    assert len(pid.event_resets) == 1
    assert pid.event_resets[0]["frequency"] == "once_per_call"
    body_component = next(component for component in pid.components if "velocity_body" in component.fields)
    assert "x" in body_component.fields and "y" in body_component.fields
    assert body_component.edges
    for component in pid.components:
        for edge in component.edges:
            assert edge["reset"] == []


def test_zero_thrust_reset_is_still_in_the_destination_flow(pid):
    idle = next(location for component in pid.components for location in component.locations
                if location.inv == "control -> thrust == 0")
    assert idle.resets == ["controllerPidReinitialize(state)"]
    assert idle.to_dict()["reset_execution"] == "in_location_flow"
    incoming = [edge for component in pid.components for edge in component.edges if edge["to"] == idle.id]
    assert incoming
    assert all(edge["effects_in_destination_flow"] == idle.resets for edge in incoming)


def test_text_and_dot_show_the_shared_event_and_preserve_the_flag_branch(pid):
    text = report(pid)
    dot = automaton_dot(pid)
    assert "shared reset event event_0" in text
    assert "checked even when all component locations stay unchanged" in text
    assert "destination flow includes: controllerPidReinitialize(state)" in text
    assert "setpointModeChanged fires on any change of v" not in text
    assert "velocity_body" in dot
    check_node = next(line for line in dot.splitlines() if "event_check_0 [shape=" in line)
    assert "velocity_body" not in check_node
    assert "setpoint->mode.x" in check_node and "setpoint->mode.z" in check_node
    assert 'event_check_0 -> shared [label="compared fields unchanged"]' in dot
    assert "reset in location flow: controllerPidReinitialize(state)" in dot
