"""The plant of the closed loop (ha_extract/plant.py) without MATLAB: the resolved firmware build,
the actuator pieces read from it, the frame conventions and the findeoms.m port."""
import math
import shutil

import pytest
import sympy as sp

from ha_extract import plant as pl

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None or shutil.which("make") is None,
                                reason="needs gcc and make")


@pytest.fixture(scope="module")
def p():
    return pl.target_plant()


def rhs_at(p, x, u):
    sub = dict(zip(sp.symbols(pl.STATES, real=True), x)) | dict(zip(sp.symbols(pl.INPUTS, real=True), u))
    return [float(e.xreplace(sub)) for e in p.rhs]


def test_the_build_is_resolved_and_recorded(p):
    rec = p.build.record()
    assert rec["defconfig"] == "cf2_defconfig" and len(rec["firmware_commit"]) >= 40
    assert p.build.option("CONFIG_ENABLE_THRUST_BAT_COMPENSATED") == "y"
    assert p.build.option("CONFIG_CRAZYFLIE_21_PLUS") == "y"
    assert p.constants["THRUST_MAX"] == pytest.approx(0.12) and p.params["m"] == pytest.approx(0.029)


def test_allocation_is_the_firmware_force_torque_split(p):
    """Measured from powerDistributionForceTorque: every motor carries a quarter of the thrust;
    torques split with equal magnitudes and the signs of an X quadrotor."""
    M = p.allocation
    assert all(r[0] == pytest.approx(0.25, rel=1e-6) for r in M)
    for j in (1, 2, 3):
        col = [r[j] for r in M]
        assert sum(col) == pytest.approx(0.0, abs=1e-6)
        assert len({round(abs(c), 4) for c in col}) == 1
    W = sp.Matrix(p.wrench_matrix()) * sp.Matrix(M)
    assert all(abs(float(W[i, j]) - (1.0 if i == j else 0.0)) < 1e-9 for i in range(4) for j in range(4))


def test_findeoms_hovers_with_weight_compensating_thrust(p):
    x = p.hover((0.1, -0.2, 0.5), yaw_deg=30.0)
    d = rhs_at(p, x, [0, 0, 0, p.params["m"] * p.params["g"]])
    assert max(abs(v) for v in d) < 1e-12


def ddt(p, path, x, u):
    """Time derivative of a sensor reading along the plant's flow."""
    xs = sp.symbols(pl.STATES, real=True)
    d = rhs_at(p, x, u)
    sub = dict(zip(xs, x))
    return sum(float(sp.diff(p.sensors[path], s_).xreplace(sub)) * v for s_, v in zip(xs, d))


def test_sensor_map_follows_the_firmware_frame(p):
    """z up, yaw as set, and the legacy pitch sign: a firmware torque about +y makes the gyro's
    y rate grow; a positive y rate (nose going down) makes state->attitude.pitch (legacy) fall."""
    x = p.hover((0.1, -0.2, 0.5), yaw_deg=30.0)
    s = p.sensor_values(x)
    assert (s["state->position.x"], s["state->position.y"], s["state->position.z"]) == pytest.approx((0.1, -0.2, 0.5))
    assert s["state->attitude.yaw"] == pytest.approx(30.0)
    hover = p.params["m"] * p.params["g"]
    assert ddt(p, "sensors->gyro.y", x, pl.rigid_body_inputs([hover, 0.0, 1e-4, 0.0])) > 0
    assert ddt(p, "sensors->gyro.x", x, pl.rigid_body_inputs([hover, 1e-4, 0.0, 0.0])) > 0
    assert ddt(p, "sensors->gyro.z", x, pl.rigid_body_inputs([hover, 0.0, 0.0, 1e-4])) > 0
    xr = list(x)
    xr[pl.STATES.index("w2")] = -0.01                   # gyro.y = -w2 > 0
    assert p.sensor_values(xr)["sensors->gyro.y"] > 0
    assert ddt(p, "state->attitude.pitch", xr, pl.rigid_body_inputs([hover, 0, 0, 0])) < 0
    assert ddt(p, "state->position.z", p.hover(), pl.rigid_body_inputs([2 * hover, 0, 0, 0])) == 0
    xv = list(p.hover())
    xv[pl.STATES.index("v3")] = -1.0                    # z-down velocity -1: climbing
    assert p.sensor_values(xv)["state->velocity.z"] == 1.0


def test_gyro_filter_is_the_firmware_lpf2p(p):
    """Coefficients from the compiled lpf2pInit; the double-precision Lpf2p follows the C filter
    (float) to float rounding on a step and a sine."""
    c = p.filters["sensors->gyro.x"]
    assert c["rate"] == 1000.0 and c["cutoff"] == 80.0
    assert c["b0"] + c["b1"] + c["b2"] == pytest.approx(1 + c["a1"] + c["a2"], rel=1e-6)   # unit DC gain
    src = pl.REPO_ROOT / "src/utils/src/filter.c"
    prog = (f'#include "{src}"\n#include <stdio.h>\n#include <math.h>\nint main(void) {{\n'
            "  lpf2pData d; lpf2pInit(&d, 1000, 80);\n"
            '  for (int k = 0; k < 200; k++) { float x = (k < 20 ? 0.0f : 50.0f) + 30.0f * sinf(0.3f * k);\n'
            '    printf("%.9g\\n", (double)lpf2pApply(&d, x)); }\n  return 0;\n}\n')
    import subprocess
    exe = pl._compile(p.build, prog, "lpftest", ["-Wl,--unresolved-symbols=ignore-all"])
    ref = [float(v) for v in subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split()]
    f = pl.Lpf2p(c)
    got = [f.apply((0.0 if k < 20 else 50.0) + 30.0 * math.sin(0.3 * k)) for k in range(200)]
    assert max(abs(a - b) for a, b in zip(got, ref)) < 1e-4


def test_parameter_table_names_its_sources(p):
    rows = {r["name"]: r for r in pl.parameter_table(p)}
    assert rows["m"]["findeoms.m"] == 0.0286 and "CF_MASS" in rows["m"]["source"]
    assert rows["Jxx"]["used"] == pytest.approx(16.571710e-6, rel=1e-6)          # controller_lee.c
    assert rows["Jxx"]["ratio"] < 0.6                       # findeoms' component model: ~1.8x larger
    assert "td" in rows["motor lag td"]["source"]
