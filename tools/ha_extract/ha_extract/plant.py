"""The plant for closed-loop runs: a Crazyflie 2.1 rigid body driven by the firmware's own
actuator chain, as data for the CORA export (cora.network(..., plant=...)) and for the C
reference loop.

Where each part comes from:
  firmware build   `make KBUILD_OUTPUT=<dir> <defconfig>` resolves the Kconfig defaults; the
                   resolved .config, its autoconf.h and the firmware commit are recorded
                   (FirmwareBuild). Platform constants (CF_MASS, ARM_LENGTH, THRUST_MAX, ...)
                   are read by compiling against that autoconf.h, not copied from headers.
  actuator         controller outputs -> powerDistribution (legacy mixer) -> battery
                   compensation (motorsCompensateBatteryVoltage) -> powerDistributionCap ->
                   PWM: the firmware functions compiled on the host (actuator_reference) and a
                   MATLAB port (matlab/cf_legacy_actuator.m) checked against them. PWM -> motor
                   force: the measured thrust curve of the platform header (VMOTOR2THRUST0..3,
                   Bitcraze thrust stand) at a constant battery voltage: a static actuator
                   approximation (no motor lag).
  force/torque     the inverse of the firmware's force-torque allocation
                   (powerDistributionForceTorque), measured by calling it.
  rigid body       findeoms.m of TigerHou2/ae483_crazyflie_sim (commit e2b22c0): 12 states
                   o, (yaw, pitch, roll) ZYX, v, w in a z-down room frame, inputs body torques
                   and total thrust. Ported to sympy unchanged; its parameters are replaced by
                   the target's (mass from the build, inertia from controller_lee.c, which is
                   Foerster 2015's identification) - parameter_table() lists both.
  sensors          an ideal estimator in the firmware's conventions (kalman_core.c: z-up
                   frame, attitude in degrees with the legacy pitch sign, gyro in deg/s).
"""
from __future__ import annotations

import hashlib
import math
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import sympy as sp

from ha_extract.parse import REPO_ROOT, TOOL_ROOT, compile_args

CONFIG_DIR = TOOL_ROOT / "out" / "_fwconfig"
MATLAB_DIR = Path(__file__).resolve().parent / "matlab"
AE483 = {"repo": "https://github.com/TigerHou2/ae483_crazyflie_sim", "file": "findeoms.m",
         "commit": "e2b22c0f7f875b9653e6230e8a70d0bbb7013091"}


# ---------------------------------------------------------------- the firmware build
@dataclass
class FirmwareBuild:
    defconfig: str
    kbuild: Path                          # KBUILD_OUTPUT with .config and include/generated
    commit: str                           # firmware commit (+ "-dirty" with local changes)
    config_sha1: str

    @property
    def config(self) -> Path:
        return self.kbuild / ".config"

    @property
    def generated(self) -> Path:
        return self.kbuild / "include" / "generated"

    def option(self, name: str) -> str | None:
        for line in self.config.read_text().splitlines():
            if line.startswith(name + "="):
                return line.split("=", 1)[1]
        return None

    def record(self) -> dict:
        return {"defconfig": self.defconfig, "firmware_commit": self.commit,
                "config": str(self.config), "config_sha1": self.config_sha1}


def resolve_config(defconfig: str = "cf2_defconfig") -> FirmwareBuild:
    out = CONFIG_DIR / defconfig
    out.mkdir(parents=True, exist_ok=True)
    for target in (defconfig, "silentoldconfig"):
        r = subprocess.run(["make", f"KBUILD_OUTPUT={out}", target], cwd=REPO_ROOT,
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"make {target} failed:\n{r.stderr[-2000:]}")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                            text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "src"],
                           cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    b = FirmwareBuild(defconfig, out, commit + ("-dirty" if dirty else ""), "")
    b.config_sha1 = hashlib.sha1(b.config.read_bytes()).hexdigest()
    return b


def build_args(b: FirmwareBuild) -> list[str]:
    """The tool's compile flags with the resolved autoconf.h instead of the parsing stub."""
    out = []
    for a in compile_args():
        if a.startswith("-I") and (Path(a[2:]) / "autoconf.h").exists():
            a = f"-I{b.generated}"
        out.append(a)
    return out


def _function_text(path: Path, name: str, args: list[str]) -> str:
    """Source text of one function definition (libclang extent)."""
    import clang.cindex as ci
    tu = ci.Index.create().parse(str(path), args=args)
    for c in tu.cursor.get_children():
        if c.kind == ci.CursorKind.FUNCTION_DECL and c.spelling == name and c.is_definition():
            data = path.read_bytes()
            return data[c.extent.start.offset:c.extent.end.offset].decode()
    raise LookupError(f"no definition of {name} in {path}")


def _compile(b: FirmwareBuild, source: str, tag: str, ldflags: list[str] = ()) -> Path:
    d = TOOL_ROOT / "out" / "_plant"
    d.mkdir(parents=True, exist_ok=True)
    flags = [a for a in build_args(b) if a.startswith(("-I", "-D", "-std"))]
    key = hashlib.sha1((source + " ".join(flags + list(ldflags))).encode()).hexdigest()[:12]
    exe = d / f"{tag}_{key}"
    if not exe.exists():
        c = d / f"{tag}_{key}.c"
        c.write_text(source)
        r = subprocess.run(["gcc", *flags, "-O0", "-w", str(c), "-o", str(exe), "-lm", *ldflags],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{r.stderr[-3000:]}")
    return exe


PLATFORM = ("CF_MASS", "ARM_LENGTH", "THRUST_MAX", "THRUST_MIN", "THRUST2TORQUE",
            "VMOTOR2THRUST0", "VMOTOR2THRUST1", "VMOTOR2THRUST2", "VMOTOR2THRUST3", "UINT16_MAX")


def firmware_constants(b: FirmwareBuild) -> dict[str, float]:
    """Platform constants as the resolved build sees them."""
    body = "".join(f'  printf("%.17g\\n", (double)({n}));\n' for n in PLATFORM)
    src = ('#include <stdio.h>\n#include <stdint.h>\n#include "autoconf.h"\n'
           '#include "platform_defaults.h"\nint main(void) {\n' + body + "  return 0;\n}\n")
    out = subprocess.run([str(_compile(b, src, "const"))], capture_output=True, text=True,
                         check=True).stdout.split()
    return dict(zip(PLATFORM, map(float, out)))


def _actuator_program(b: FirmwareBuild) -> Path:
    """Firmware actuator chain on the host: reads lines `mode thrust roll pitch yaw vbat`
    (mode 0: legacy control_t; mode 1: force-torque thrustSi torqueX torqueY torqueZ) and prints
    the uncapped per-motor commands, the compensated commands and the PWM after the cap."""
    pd = REPO_ROOT / "src/modules/src/power_distribution_quadrotor.c"
    comp = _function_text(REPO_ROOT / "src/drivers/src/motors.c", "motorsCompensateBatteryVoltage",
                          build_args(b))
    nbr = re.search(r"^#define\s+NBR_OF_MOTORS\s+(\S+)",            # motors.h needs STM32 types:
                    (REPO_ROOT / "src/drivers/interface/motors.h").read_text(), re.M)  # its macro only
    src = (f'#include "{pd}"\n#include <stdio.h>\n#include <stdlib.h>\n#include "cfassert.h"\n#include "eprintf.h"\n'
           f"#define NBR_OF_MOTORS {nbr.group(1)}\n"
           # link stubs for functions the chain never calls (powerDistributionInit's message,
           # a failed ASSERT): they abort instead of returning a made-up value
           "int consolePutchar(int ch) { abort(); }\n"
           "int eprintf(putc_t putcf, const char *fmt, ...) { abort(); }\n"
           "void assertFail(char *exp, char *file, int line) { abort(); }\n"
           f"{comp}\n"
           "int main(void) {\n"
           "  int mode; double t, r, p, y, v;\n"
           '  while (scanf("%d %lf %lf %lf %lf %lf", &mode, &t, &r, &p, &y, &v) == 6) {\n'
           "    control_t c = {0}; motors_thrust_uncapped_t un, comp; motors_thrust_pwm_t pwm;\n"
           "    if (mode == 0) { c.controlMode = controlModeLegacy; c.thrust = (float)t;\n"
           "      c.roll = (int16_t)r; c.pitch = (int16_t)p; c.yaw = (int16_t)y; }\n"
           "    else { c.controlMode = controlModeForceTorque; c.thrustSi = (float)t;\n"
           "      c.torqueX = (float)r; c.torqueY = (float)p; c.torqueZ = (float)y; }\n"
           "    powerDistribution(&c, &un);\n"
           "    for (int i = 0; i < 4; i++)\n"
           "      comp.list[i] = motorsCompensateBatteryVoltage(i, un.list[i], (float)v);\n"
           "    powerDistributionCap(&comp, &pwm);\n"
           '    for (int i = 0; i < 4; i++) printf("%d %d %d\\n", (int)un.list[i], (int)comp.list[i], (int)pwm.list[i]);\n'
           "  }\n  return 0;\n}\n")
    return _compile(b, src, "actuator")


def actuator_reference(b: FirmwareBuild, rows, mode: int = 0) -> list[dict]:
    """Run the compiled firmware chain on rows (thrust, roll, pitch, yaw, vbat)."""
    exe = _actuator_program(b)
    text = "\n".join(" ".join([str(mode), *(repr(float(x)) for x in r)]) for r in rows) + "\n"
    out = subprocess.run([str(exe)], input=text, capture_output=True, text=True, check=True).stdout
    vals = [list(map(int, l.split())) for l in out.strip().splitlines()]
    res = []
    for k in range(len(rows)):
        m = vals[4 * k:4 * k + 4]
        res.append({"uncapped": [x[0] for x in m], "compensated": [x[1] for x in m],
                    "pwm": [x[2] for x in m]})
    return res


def allocation(b: FirmwareBuild) -> list[list[float]]:
    """Per-motor force [N] = M @ (thrustSi, torqueX, torqueY, torqueZ), measured by calling the
    firmware's powerDistributionForceTorque (its uncapped output is force / THRUST_MAX * 65535):
    central differences around 10 N per motor, inputs small enough that no force is clipped at 0.
    The integer output limits the accuracy to about 1e-6 relative."""
    K = firmware_constants(b)
    base = (40.0, 0.0, 0.0, 0.0, 4.2)
    steps = (10.0, 1.0, 1.0, 0.1)
    rows = []
    for j, h in enumerate(steps):
        for sgn in (1, -1):
            r = list(base)
            r[j] += sgn * h
            rows.append(tuple(r))
    out = [r["uncapped"] for r in actuator_reference(b, rows, mode=1)]
    if any(x <= 0 for o in out for x in o):
        raise RuntimeError("allocation probe clipped a motor force")
    scale = K["THRUST_MAX"] / K["UINT16_MAX"]
    return [[(out[2 * j][i] - out[2 * j + 1][i]) * scale / (2 * steps[j]) for j in range(4)]
            for i in range(4)]


def inertia(b: FirmwareBuild) -> dict[str, float]:
    """The diagonal inertia the firmware itself uses (controller_lee.c g_self.J: Foerster 2015's
    identification of the Crazyflie 2.0), read by compiling that file. Only the static
    initializer is printed and no function of the file runs, so its callees stay unresolved."""
    path = REPO_ROOT / "src/modules/src/controller/controller_lee.c"
    src = (f'#include "{path}"\n#include <stdio.h>\nint main(void) {{\n'
           + "".join(f'  printf("%.17g\\n", (double)g_self.J.{a});\n' for a in "xyz")
           + "  return 0;\n}\n")
    exe = _compile(b, src, "inertia", ["-Wl,--unresolved-symbols=ignore-all"])
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split()
    return dict(zip(("Jxx", "Jyy", "Jzz"), map(float, out)))


def gravity(b: FirmwareBuild) -> float:
    src = ('#include <stdio.h>\n#include "physicalConstants.h"\n'
           'int main(void) { printf("%.17g\\n", (double)GRAVITY_MAGNITUDE); return 0; }\n')
    return float(subprocess.run([str(_compile(b, src, "g"))], capture_output=True, text=True,
                                check=True).stdout)


# ---------------------------------------------------------------- the rigid body (findeoms.m)
STATES = ["o1", "o2", "o3", "hy", "hp", "hr", "v1", "v2", "v3", "w1", "w2", "w3"]
INPUTS = ["u1", "u2", "u3", "u4"]                  # body torques (z-down body frame), thrust


def findeoms_parameters() -> dict[str, float]:
    """The parameter values written in findeoms.m (mass, gravity, inertia from its component
    model: battery, 4 motors, flow deck, board)."""
    m, g = 0.0286, 9.81
    def box(mass, x, y, z):
        return [mass * (y * y + z * z) / 12, mass * (x * x + z * z) / 12, mass * (x * x + y * y) / 12]
    batt = box(0.0071, 0.03, 0.02, 0.007)
    mm, xm, ym = 0.0027, 0.092 / 2, 0.092 / 2
    motor = [4 * mm * ym * ym, 4 * mm * xm * xm, 4 * mm * (xm * xm + ym * ym)]
    flow = box(0.0016, 0.021, 0.028, 0.004)
    board = box(m - 0.0071 - 4 * mm - 0.0016, 0.092, 0.092, 0.003)
    J = [batt[i] + motor[i] + flow[i] + board[i] for i in range(3)]
    return {"m": m, "g": g, "Jxx": J[0], "Jyy": J[1], "Jzz": J[2]}


def _Rx(h):
    return sp.Matrix([[1, 0, 0], [0, sp.cos(h), -sp.sin(h)], [0, sp.sin(h), sp.cos(h)]])


def _Ry(h):
    return sp.Matrix([[sp.cos(h), 0, sp.sin(h)], [0, 1, 0], [-sp.sin(h), 0, sp.cos(h)]])


def _Rz(h):
    return sp.Matrix([[sp.cos(h), -sp.sin(h), 0], [sp.sin(h), sp.cos(h), 0], [0, 0, 1]])


def findeoms(params: dict[str, float]) -> list[sp.Expr]:
    """h(x, u) of findeoms.m, term by term: xdot = [v; N_ZYX(hy,hp,hr) w; f/m; J^-1 (tau - w x J w)],
    f = [0; 0; m g] + R_ZYX [0; 0; -u4]."""
    x = sp.symbols(STATES, real=True)
    u = sp.symbols(INPUTS, real=True)
    o1, o2, o3, hy, hp, hr, v1, v2, v3, w1, w2, w3 = x
    v, w = sp.Matrix([v1, v2, v3]), sp.Matrix([w1, w2, w3])
    m, g = sp.Float(params["m"]), sp.Float(params["g"])
    J = sp.diag(params["Jxx"], params["Jyy"], params["Jzz"])
    R = _Rz(hy) * _Ry(hp) * _Rx(hr)
    e1, e2, e3 = sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, 0]), sp.Matrix([0, 0, 1])
    N = sp.Matrix.hstack((_Ry(hp) * _Rx(hr)).T * e3, _Rx(hr).T * e2, e1).inv()
    f = sp.Matrix([0, 0, m * g]) + R * sp.Matrix([0, 0, -u[3]])
    tau = sp.Matrix(u[:3])
    wedge = sp.Matrix([[0, -w3, w2], [w3, 0, -w1], [-w2, w1, 0]])
    h = sp.Matrix.vstack(v, N * w, f / m, J.inv() * (tau - wedge * J * w))
    return [sp.simplify(e) for e in h]


# ---------------------------------------------------------------- frames and sensors
# findeoms.m: room frame and body frame z down. The firmware (kalman_core.c): z up, body x
# forward, y left. Both frames differ by P = diag(1, -1, -1) (a half turn about x), so
#   position, velocity, body rates, torques:  a_fw = P a_findeoms
#   R_fw = P R P, and P Rz(a) P = Rz(-a), P Ry(a) P = Ry(-a), P Rx(a) P = Rx(a):
#   roll_fw = hr, pitch_fw = -hp, yaw_fw = -hy.
# The firmware's state_t (kalman_core.c kalmanCoreExternalizeState) stores attitude in degrees
# with the legacy pitch sign (attitude.pitch = -pitch), sensors->gyro is the body rate in deg/s.
P = (1, -1, -1)


def sensor_map() -> dict[str, sp.Expr]:
    """C input path -> its value from the plant states (an ideal estimator)."""
    x = dict(zip(STATES, sp.symbols(STATES, real=True)))
    deg = sp.Float(180 / math.pi)                         # rad -> deg as a number (affine rows)
    out = {}
    for i, a in enumerate("xyz"):
        out[f"state->position.{a}"] = P[i] * x[f"o{i + 1}"]
        out[f"state->velocity.{a}"] = P[i] * x[f"v{i + 1}"]
        out[f"sensors->gyro.{a}"] = P[i] * x[f"w{i + 1}"] * deg
    roll, pitch, yaw = x["hr"], -x["hp"], -x["hy"]
    out["state->attitude.roll"] = roll * deg
    out["state->attitude.pitch"] = -pitch * deg              # legacy sign
    out["state->attitude.yaw"] = yaw * deg
    return out


def rigid_body_inputs(wrench) -> list:
    """findeoms inputs (u1, u2, u3 body torques z-down, u4 thrust) from the firmware wrench
    (thrust, torqueX, torqueY, torqueZ)."""
    F, tx, ty, tz = wrench
    return [P[0] * tx, P[1] * ty, P[2] * tz, F]


# the control_t fields the legacy mixer reads, in cf_legacy_actuator's argument order
REGISTERS = ("control->thrust", "control->roll", "control->pitch", "control->yaw")


@dataclass
class Plant:
    build: FirmwareBuild
    constants: dict[str, float]
    params: dict[str, float]               # rigid-body parameters used
    sources: dict[str, str]
    allocation: list[list[float]]          # forces = M @ (thrust, tx, ty, tz)
    rhs: list[sp.Expr]                     # findeoms over STATES, INPUTS
    sensors: dict[str, sp.Expr]
    vbat: float
    filters: dict[str, dict] = field(default_factory=dict)   # C input path -> lpf2p coefficients
    registers: tuple = REGISTERS
    states: list[str] = field(default_factory=lambda: list(STATES))

    def actuator_constants(self) -> dict[str, float]:
        K = self.constants
        return {"V0": K["VMOTOR2THRUST0"], "V1": K["VMOTOR2THRUST1"], "V2": K["VMOTOR2THRUST2"],
                "V3": K["VMOTOR2THRUST3"], "THRUST_MAX": K["THRUST_MAX"],
                "THRUST_MIN": K["THRUST_MIN"], "vbat": self.vbat}

    def wrench_matrix(self) -> list[list[float]]:
        """(thrust, tx, ty, tz) = W @ forces, the inverse of the firmware allocation."""
        W = sp.Matrix(self.allocation).inv()
        return [[float(W[i, j]) for j in range(4)] for i in range(4)]

    def sensor_values(self, xp: list[float]) -> dict[str, float]:
        sub = dict(zip(sp.symbols(STATES, real=True), xp))
        return {p: float(e.xreplace(sub)) for p, e in self.sensors.items()}

    def hover(self, position=(0.0, 0.0, 0.5), yaw_deg: float = 0.0) -> list[float]:
        """Plant state at rest at a firmware-frame position (z up) and yaw."""
        import math
        o = [P[i] * position[i] for i in range(3)]
        return o + [-math.radians(yaw_deg), 0.0, 0.0] + [0.0] * 6


def target_plant(defconfig: str = "cf2_defconfig", vbat: float = 4.2) -> Plant:
    """The nominal target: findeoms.m's equations with the parameters of the resolved firmware
    build (mass CF_MASS, inertia of controller_lee.c, gravity GRAVITY_MAGNITUDE). vbat is held
    constant; 4.2 V is the initial value of the stabilizer's battery-voltage filter, so the
    filter stays constant too."""
    b = resolve_config(defconfig)
    K = firmware_constants(b)
    J = inertia(b)
    params = {"m": K["CF_MASS"], "g": gravity(b), **J}
    sources = {"m": f"CF_MASS ({defconfig}, platform_defaults_cf2.h)",
               "g": "GRAVITY_MAGNITUDE (physicalConstants.h)",
               "Jxx": "controller_lee.c g_self.J (Foerster 2015)", "Jyy": "same", "Jzz": "same"}
    gf = gyro_filter(b)
    filters = {f"sensors->gyro.{a}": gf for a in "xyz"}
    return Plant(b, K, params, sources, allocation(b), findeoms(params), sensor_map(), vbat, filters)


def parameter_table(p: Plant) -> list[dict]:
    """findeoms.m's values next to the ones used (and where those come from)."""
    fe = findeoms_parameters()
    rows = [{"name": k, "findeoms.m": fe[k], "used": p.params[k], "source": p.sources[k],
             "ratio": p.params[k] / fe[k]} for k in ("m", "g", "Jxx", "Jyy", "Jzz")]
    K = p.constants
    for k in ("ARM_LENGTH", "THRUST_MAX", "THRUST_MIN", "THRUST2TORQUE",
              "VMOTOR2THRUST0", "VMOTOR2THRUST1", "VMOTOR2THRUST2", "VMOTOR2THRUST3"):
        rows.append({"name": k, "findeoms.m": None, "used": K[k], "ratio": None,
                     "source": f"platform_defaults_cf2.h via {p.build.defconfig} "
                               f"(CRAZYFLIE_21_PLUS={p.build.option('CONFIG_CRAZYFLIE_21_PLUS')})"})
    rows.append({"name": "vbat", "findeoms.m": None, "used": p.vbat, "ratio": None,
                 "source": "constant (stabilizer.c battery filter starts at 4.2 V)"})
    rows.append({"name": "motor lag td", "findeoms.m": 0.18, "used": 0.0, "ratio": None,
                 "source": "findeoms.m defines td but its h(x,u) does not use it; static actuator"})
    return rows


# ---------------------------------------------------------------- MATLAB code
def _mcode(e: sp.Expr, names: dict[sp.Symbol, str]) -> str:
    from sympy.printing.octave import octave_code
    tmp = {s: sp.Symbol(f"QQ{i}QQ") for i, s in enumerate(names)}
    txt = octave_code(sp.sympify(e).xreplace(tmp))
    for s, t in tmp.items():
        txt = txt.replace(str(t), names[s])
    return txt


def matlab_rhs(p: Plant, name: str) -> str:
    """MATLAB function `name(xp, u)`: findeoms' h for the 12 plant states and its 4 inputs."""
    xs = sp.symbols(STATES, real=True)
    us = sp.symbols(INPUTS, real=True)
    names = {**{s: f"xp({i + 1})" for i, s in enumerate(xs)}, **{s: f"u({i + 1})" for i, s in enumerate(us)}}
    body = ";\n  ".join(_mcode(e, names) for e in p.rhs)
    return (f"function dxp = {name}(xp, u)\n% findeoms.m (TigerHou2/ae483_crazyflie_sim {AE483['commit'][:7]}) "
            f"with the target's parameters; generated by ha_extract.plant\ndxp = [\n  {body}];\nend\n")


def matlab_wrench_to_inputs(p: Plant) -> str:
    """MATLAB expression of the findeoms input vector from w = W*f (thrust, tx, ty, tz)."""
    w = sp.symbols("w1:5", real=True)
    names = {s: f"w({i + 1})" for i, s in enumerate(w)}
    return "[" + "; ".join(_mcode(e, names) for e in rigid_body_inputs(w)) + "]"


# ---------------------------------------------------------------- sensor processing
def gyro_filter(b: FirmwareBuild) -> dict:
    """The gyro low-pass of the platform's IMU driver (sensors_bmi088_bmp3xx.c: lpf2pInit(&gyroLpf[i],
    <rate>, GYRO_LPF_CUTOFF_FREQ), lpf2pApply on every sample): its sample rate and cutoff are read
    from the driver, the coefficients from the firmware's lpf2pInit (filter.c) compiled."""
    drv = (REPO_ROOT / "src/hal/src/sensors_bmi088_bmp3xx.c").read_text()
    call = re.search(r"lpf2pInit\(&gyroLpf\[i\],\s*([^,]+),\s*([^)]+)\)", drv)
    rate, cutoff = call.group(1).strip(), call.group(2).strip()
    m = re.search(rf"^#define\s+{re.escape(cutoff)}\s+(\S+)", drv, re.M)
    if m:
        cutoff = m.group(1)
    flt = REPO_ROOT / "src/utils/src/filter.c"
    src = (f'#include "{flt}"\n#include <stdio.h>\nint main(void) {{\n  lpf2pData d;\n'
           f"  lpf2pInit(&d, {rate}, {cutoff});\n"
           '  printf("%.17g %.17g %.17g %.17g %.17g\\n", (double)d.b0, (double)d.b1, (double)d.b2, '
           "(double)d.a1, (double)d.a2);\n  return 0;\n}\n")
    exe = _compile(b, src, "lpf", ["-Wl,--unresolved-symbols=ignore-all"])
    vals = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split()
    return {"rate": float(rate), "cutoff": float(cutoff), **dict(zip(("b0", "b1", "b2", "a1", "a2"), map(float, vals)))}


class Lpf2p:
    """lpf2pApply in double: d0 = x - a1 d1 - a2 d2, y = b0 d0 + b1 d1 + b2 d2, then d2 = d1, d1 = d0
    (the isfinite guard of the C code never triggers for finite inputs)."""
    def __init__(self, c: dict):
        self.c, self.d1, self.d2 = c, 0.0, 0.0

    def apply(self, x: float) -> float:
        c = self.c
        d0 = x - self.d1 * c["a1"] - self.d2 * c["a2"]
        y = d0 * c["b0"] + self.d1 * c["b1"] + self.d2 * c["b2"]
        self.d2, self.d1 = self.d1, d0
        return y


# ---------------------------------------------------------------- linear actuator (for reach)
def legacy_mixer(b: FirmwareBuild) -> list[list[float]]:
    """Per-motor command (before compensation) = M @ (thrust, roll, pitch, yaw), measured by
    calling the firmware's powerDistributionLegacy. Even roll/pitch inputs keep its
    `int16_t r = roll / 2.0f` exact, so the coefficients are exact."""
    base = (30000.0, 0.0, 0.0, 0.0, 4.2)
    rows = [base] + [tuple(base[j] + (1000.0 if j == i else 0.0) for j in range(4)) + (4.2,)
                     for i in range(4)]
    out = [r["uncapped"] for r in actuator_reference(b, rows)]
    return [[(out[j + 1][i] - out[0][i]) / 1000.0 for j in range(4)] for i in range(4)]


def linear_actuator(p: Plant) -> dict:
    """The actuator chain as one linear map for reachability: findeoms inputs u = G @ (thrust,
    roll, pitch, yaw). Battery compensation inverts the measured thrust curve, so a motor's force
    is command / 65535 * THRUST_MAX exactly while the command c of every motor satisfies
    lo <= c <= hi: lo = THRUST_MIN / THRUST_MAX * 65535 (below it compensation gives 0) and
    hi = curve(vbat) / THRUST_MAX * 65535 (above it the compensated PWM is capped). The integer
    truncations of the chain (int16 halving, int32 and uint16 stores) are left out: a static
    approximation within one PWM count."""
    K = p.constants
    Mx = sp.Matrix(legacy_mixer(p.build))
    scale = K["THRUST_MAX"] / K["UINT16_MAX"]
    W = sp.Matrix(p.wrench_matrix())
    wrench = W * (scale * Mx)                              # (thrust, tx, ty, tz) per register
    w = sp.symbols("w1:5", real=True)
    to_u = sp.Matrix([[sp.diff(ui, w[k]) for k in range(4)] for ui in rigid_body_inputs(w)])
    G = (to_u * wrench).tolist()
    big = max(abs(float(x)) for r in G for x in r)
    G = [[float(x) if abs(float(x)) > 1e-12 * big else 0.0 for x in r] for r in G]   # inverse's rounding
    v = p.vbat
    curve = sum(K[f"VMOTOR2THRUST{i}"] * v ** i for i in range(4))
    return {"G": G, "mixer": [[float(x) for x in r] for r in Mx.tolist()],
            "lo": K["THRUST_MIN"] / K["THRUST_MAX"] * K["UINT16_MAX"],
            "hi": curve / K["THRUST_MAX"] * K["UINT16_MAX"]}
