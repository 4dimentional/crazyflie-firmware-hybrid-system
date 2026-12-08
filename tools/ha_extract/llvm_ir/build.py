"""Explicit host source-slice build; no controller equations or reset heuristics."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parent
FW = ROOT.parents[2]
GENERATED = ROOT / "generated"
SOURCES = [
    "src/modules/src/controller/controller_pid.c",
    "src/modules/src/controller/position_controller_pid.c",
    "src/modules/src/controller/attitude_pid_controller.c",
    "src/utils/src/pid.c", "src/utils/src/filter.c", "src/utils/src/num.c",
]
INCLUDES = ["src/utils/interface", "src/modules/interface",
            "src/modules/interface/controller", "src/hal/interface",
            "src/platform/interface", "src/drivers/interface", "src/config",
            "src/utils/interface/lighthouse"]

# Only the test boundary uses firmware field names. The extractor does not.
FIELDS = []
for obj, members in {
    "state": ["position.x", "position.y", "position.z", "velocity.x", "velocity.y", "velocity.z",
              "attitude.roll", "attitude.pitch", "attitude.yaw"],
    "sensors": ["gyro.x", "gyro.y", "gyro.z", "acc.z"],
    "setpoint": ["position.x", "position.y", "position.z", "velocity.x", "velocity.y", "velocity.z",
                 "attitude.roll", "attitude.pitch", "attitude.yaw", "attitudeRate.roll",
                 "attitudeRate.pitch", "attitudeRate.yaw", "thrust", "attitudeQuaternion.x",
                 "attitudeQuaternion.y", "attitudeQuaternion.z", "attitudeQuaternion.w",
                 "velocity_body", "mode.x", "mode.y", "mode.z", "mode.roll", "mode.pitch",
                 "mode.yaw", "mode.quat"],
}.items():
    FIELDS.extend((obj, member) for member in members)

def run(command, **kwargs):
    p = subprocess.run(list(map(str, command)), capture_output=True, text=True, **kwargs)
    if p.returncode:
        raise RuntimeError(f"Command failed: {command}\n{p.stderr}")
    return p.stdout

def build_source(directory=GENERATED, defines=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    options = {"CONFIG_PLATFORM_CF2": 1, "CONFIG_CONTROLLER_PID": 1,
               "CONFIG_CONTROLLER_PID_FILTER_ALL": 0,
               "CONFIG_CONTROLLER_PID_IMPROVED_BARO_Z_HOLD": 0}
    options.update(defines or {})
    (directory / "autoconf.h").write_text("#pragma once\n" + "".join(
        f"#define {k} {v}\n" for k, v in options.items()))
    wrapper = "\n".join(f'#include "{FW / s}"' for s in SOURCES)
    wrapper += '''
#include <stddef.h>
static control_t ref_control;
static setpoint_t ref_setpoint;
static sensorData_t ref_sensors;
static state_t ref_state;
void ref_init(void) { controllerPidInit(); }
void ref_tick(unsigned int tick) {
  controllerPid(&ref_control, &ref_setpoint, &ref_sensors, &ref_state, tick);
}
void *ref_buffer(int i) {
  switch (i) {
    case 0: return &ref_control;
    case 1: return &ref_setpoint;
    case 2: return &ref_sensors;
    case 3: return &ref_state;
    default: return NULL;
  }
}
size_t ref_size(int i) {
  switch (i) {
    case 0: return sizeof(ref_control);
    case 1: return sizeof(ref_setpoint);
    case 2: return sizeof(ref_sensors);
    case 3: return sizeof(ref_state);
    default: return 0;
  }
}
void ref_set(int i, double value) {
  switch (i) {
'''
    wrapper += "".join(f"    case {i}: ref_{obj}.{member} = value; break;\n"
                       for i, (obj, member) in enumerate(FIELDS))
    wrapper += "  }\n}\n"
    source = directory / "source.c"
    source.write_text(wrapper)
    flags = ["-std=gnu11", "-O0", "-fPIC", "-fno-fast-math", "-ffp-contract=off",
             "-fno-strict-aliasing", "-fno-discard-value-names", "-DUNIT_TEST_MODE",
             "-Wno-address-of-packed-member", "-I" + str(directory), "-I" + str(FW),
             *("-I" + str(FW / s) for s in INCLUDES)]
    command = ["clang", *flags, "-S", "-emit-llvm", "-MMD", "-MF", directory / "source.d",
               source, "-o", directory / "source.ll"]
    run(command)
    dependencies = (directory / "source.d").read_text().replace("\\\n", " ").split(":", 1)[1].split()
    manifest = {
        "compiler": run(["clang", "--version"]).splitlines()[0],
        "command": list(map(str, command)), "defines": options,
        "firmware_commit": run(["git", "-C", FW, "rev-parse", "HEAD"]).strip(),
        "sha256": {str(Path(p).resolve()): hashlib.sha256(Path(p).read_bytes()).hexdigest()
                   for p in sorted(set(dependencies))},
        "scope": "Host CF2/PID source slice; not full RTOS/ARM firmware or physical plant",
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return directory / "source.ll"

if __name__ == "__main__":
    print(build_source())
