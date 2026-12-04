# ha_extract — hybrid automata from Crazyflie controller code

`ha_extract` reads a controller's C source (for example `controllerPid`), derives a hybrid automaton
from it, and builds that automaton as CORA objects in MATLAB, where CORA's own `simulate` runs it.
Every step is checked against the original C code, compiled on the host:

- one call of the controller, open loop;
- many calls with mode switches;
- a closed loop around a Crazyflie 2.1 plant.

```python
from ha_extract import api

ha = api.extract_controller("src/modules/src/controller/controller_pid.c",
                            entry="controllerPid", input_arg="setpoint")
trace = api.simulate(ha, initial_state={}, input_sequence=inputs)   # one {C input path: value} per call
ref   = api.c_reference(ha, {}, inputs)                             # the same calls run by the compiled C
api.describe(ha); api.to_dot(ha)                                    # read back from the CORA object
```

The guiding rule: **everything is derived from the code or the build**. The tool is never told
which parameter is the setpoint, which fields are modes, which branches matter, what the gains are,
or how often each part runs. The few things that are still chosen by hand are listed in
[What is still chosen by hand](#what-is-still-chosen-by-hand).

---

## Pipeline at a glance

```mermaid
flowchart TD
    SRC["Firmware C source<br/>controller_pid.c + callees"]:::in

    subgraph S1["1–3 · Front end"]
        P["parse.py<br/>libclang, host flags,<br/>autoconf.h (stub or build)"]
        CDG["cdg.py<br/>CFG + control dependence graph"]
        PI["project.py<br/>find callee definitions<br/>in other files"]
    end

    subgraph S2["4 · Modes and locations"]
        D["discover.py<br/>input parameters, mode fields<br/>(backward slice of every branch)"]
        PAT["pattern.py + patterns_controller.py<br/>pattern instance tree<br/>(mode branches, rate blocks, resets)"]
        CM["commander.py<br/>reachable mode vectors<br/>(IFDS over the commander code)"]
        A["automaton.py<br/>locations, decisions, guards,<br/>event resets, timing"]
    end

    subgraph S3["5–6 · Dynamics"]
        F["flow.py<br/>symbolic execution per location<br/>(SSA, inlining across files)"]
        L["lti.py<br/>x⁺ = A x + B u + n(u) per location<br/>and rate phase; sites, regions"]
        H["harness.py<br/>compile the C on the host:<br/>constants, one-step and multi-step runs"]
    end

    subgraph S4["7 · CORA"]
        C["cora.py<br/>Net: states, locations, micro-step<br/>transitions → MATLAB objects"]
        API["api.py<br/>extract_controller · simulate ·<br/>c_reference · describe · to_dot"]
    end

    subgraph S5["8 · Closed loop (optional)"]
        PL["plant.py<br/>findeoms.m rigid body + firmware<br/>actuator chain + gyro filter"]
        CL["closed_loop.py<br/>PlantSession, C reference loop"]
        EXP["experiments/<br/>closed_loop_pid.py · plot_closed_loop.py"]
    end

    SRC --> P --> CDG
    CDG --> D --> PAT --> A
    PI -.-> D & F & H
    D --> CM --> A
    A --> F --> L
    H -- "gains, macros,<br/>Init values" --> L
    H -- "random-state checks" --> L
    L --> C --> API
    PL --> C
    PL --> CL
    API --> CL --> EXP
    H --> CL

    EXP_X["export.py — DOT/SVG/JSON of every stage<br/>(1_ast … 6_lti)"]:::side
    A -.-> EXP_X
    L -.-> EXP_X

    classDef in fill:#0b1f4b,color:#fff,stroke:#0b1f4b
    classDef side fill:#f6f7f9,stroke:#9aa1b0,color:#333
```

The numbers match the files `export.py` writes (`1_ast.svg` … `6_lti.json`). Stage 7 is the CORA
automaton and stage 8 is the optional closed loop.

---

## Stage by stage

| # | Module | Input | Output | How it decides (all from the code) |
|---|--------|-------|--------|------------------------------------|
| 1 | `parse.py` | a `.c` file | libclang translation unit | Host-target flags; the firmware's include paths; `build/include/generated/autoconf.h` if a build exists, else a small stub. |
| 2–3 | `cdg.py` | one function | CFG and CDG | One node per statement or predicate; control dependence from post-dominators (Ferrante–Ottenstein–Warren). |
| 4a | `discover.py` | the controller function | input parameters; **mode fields** with witnesses | A parameter is an input unless something writes through it. Every branch condition, in the controller and in every callee, is resolved backwards: through locals, memory, calls and `memcmp` byte ranges. Mode fields are the finite-domain leaves (enum, bool) under input parameters, e.g. `setpoint->mode.x … quat`, `velocity_body`. |
| 4b | `pattern.py`, `patterns_controller.py` | CDG + discovered conditions | pattern instance tree | Templates such as mode branch, rate block (`RATE_DO_EXECUTE`), reset on event, NaN check and continuous guard, matched over the CDG with metavariables. |
| 4c | `commander.py` | the mode fields | the mode vectors that can reach the controller | IFDS tabulation over every file that uses `setpoint_t`, with function pointers resolved by type. It narrows {Disable, Abs, Velocity}⁷ × bool to the vectors the commander code can actually produce. |
| 4d | `automaton.py` | instance tree + reachable vectors | locations, decisions, X/U/Y/P, event resets, timing | One location per consistent choice of branch arms, as a network of small automata plus the flat product. The mode-change reset comes from `if (setpointModeChanged) controllerPidReinitialize()`, and the fields it compares come from discovery's proof about the `memcmp`. |
| 5 | `flow.py` | a location | update equations in SSA form | Symbolic execution of one call with that location's arms taken. Callees that have effects are inlined across files (`project.py`); pure ones stay as symbols. Rate blocks become `ite(tick(R), new, held)`. |
| 6 | `lti.py` + `harness.py` | SSA equations | for each location and rate phase, an affine map `x⁺ = A x + B u + c + n(u)`, plus *sites* and a *region* | Constants come from the compiled firmware after `controllerPidInit()`. Saturations, wraps and data branches become **sites**: small ordered choices whose guards make up the region. Terms nonlinear only in the inputs, such as `v·cos(yaw)`, are kept as `n(u)`. Rows that stay nonlinear in the state are rejected (Park et al., TACAS'17). Each map is **checked against the compiled C** from random states inside its region. Regions are tested for emptiness with an exact rational LP. |
| 7 | `cora.py` + `api.py` | `LTIResult` | a CORA `hybridAutomaton` in MATLAB | One chain of micro-steps per call (below). It is built in one MATLAB batch from sparse tables. |
| 8 | `plant.py`, `closed_loop.py` | the automaton + a plant | a closed-loop CORA automaton, and a C loop around the same plant | See [Closed loop](#closed-loop). |

`export.py` writes every intermediate result as DOT, SVG and JSON to
`out/<file>/<function>/index.html`, so each stage can be inspected.

---

## One controller call inside CORA

CORA's `simulate` evaluates resets on the state only. So every C input is carried in the state
through an integrator `z' = u`, and is read back as `z / scale` when the call happens. A call is a
chain of short micro-steps, one per site. This avoids enumerating 3^K combinations of site sides.

```mermaid
flowchart LR
    H1(["H_q<br/>hold location q<br/>controller memory constant"])
    S["S<br/>sample<br/>(closed loop only)"]
    MC["MC<br/>mode changed?<br/>compare with prev registers"]
    R["R<br/>controllerPid-<br/>Reinitialize reset"]
    DM["DM<br/>dispatch on the<br/>mode vector"]
    E0["E_0 … E_K<br/>one site per step<br/>s_k := clamp / branch value"]
    H2(["H_q'"])

    H1 -- "c = T, phase n = j" --> S
    S -- "μ = δ<br/>latch sensors, advance gyro filter" --> MC
    MC -- "changed" --> R --> DM
    MC -- "unchanged" --> DM
    DM -- "vector v" --> E0
    E0 -- "region of q', update x := A x + B u + …,<br/>outputs, z := 0, s := 0" --> H2
```

- **Hold locations `H_q`**: the controller's memory has zero flow, and the call clock runs `c' = 1`.
  A call happens at `c = T = 1/RATE_MAIN_LOOP`.
- **Phase counter `n`**: the call number mod L (the lcm of the rate periods) chooses which rates
  fire: none, attitude, or attitude + position. It comes from `RATE_DO_EXECUTE` in the code.
- **Guards** are linear in the state. CORA's event function allows one equality per guard (the
  clock), so any other equality is written as two inequalities.
- **Open loop**: the input of call k is `2u_k` on the first half of the period and `0` on the
  second. The call runs at `kT − T/4`, in the zero half, because CORA loses a jump that falls exactly
  at a change of the input signal.
- **Closed loop**: the plant flows only in the hold locations, and hold lasts exactly T.
  - The chain runs in logical time with the plant frozen, so each call gives the plant exactly
    1 ms of physical time.
  - The chain has a fixed length D (`c = D`), so the CORA period is `T + D`.

Size for `controllerPid`:

| | locations | transitions | states | build time |
|---|---|---|---|---|
| open loop | 2318 | 7822 | 185 | ≈ 1.5 min |
| closed loop | 2321 | 7825 | 203 | ≈ 1.7 min |

Each call takes roughly 0.04–0.08 s in `simulate`.

---

## Closed loop

```mermaid
flowchart LR
    subgraph HA["CORA hybridAutomaton (one per arm)"]
        direction LR
        hold["hold locations<br/>plant: findeoms h(x, u)<br/>u = W · actuator(outputs)"]
        chain["S → MC → R → DM → E_0…E_K<br/>controller in logical time,<br/>plant frozen"]
        hold -- "c = T" --> chain -- "c = D, update outputs" --> hold
    end
    SP["setpoint sequence<br/>(CORA input channels)"] --> chain

    subgraph CREF["C reference loop (closed_loop.run_c)"]
        direction LR
        ode["ode45 over 1 ms<br/>same h, same actuator"]
        cpp["compiled controllerPid<br/>(harness.live, one call per line)"]
        ode -- "sensors + lpf2p" --> cpp -- "control_t" --> ode
    end
    SP --> cpp
```

**The plant, `plant.target_plant()`, with where each part comes from:**

| Part | Source |
|------|--------|
| Rigid body | `findeoms.m` from [TigerHou2/ae483_crazyflie_sim](https://github.com/TigerHou2/ae483_crazyflie_sim) (commit `e2b22c0`): 12 states, ZYX Euler angles, z-down frame. Ported term by term to sympy. |
| Parameters | From the resolved firmware build, not from findeoms: `CF_MASS`, `GRAVITY_MAGNITUDE`, inertia `g_self.J` of `controller_lee.c` (Förster 2015). `parameter_table()` lists both sets. findeoms' component model gives an inertia about 1.8× too large. |
| Build config | `make KBUILD_OUTPUT=out/_fwconfig/cf2_defconfig cf2_defconfig` → Crazyflie 2.1, 2.1+ propellers, battery compensation on. The `.config` SHA-1 and the firmware commit are recorded in every result. |
| Actuator | `powerDistributionLegacy` → `motorsCompensateBatteryVoltage` → `powerDistributionCap` → PWM, then the measured thrust curve `VMOTOR2THRUST0..3` at a constant 4.2 V. Static: no motor lag. The firmware functions run compiled on the host (`actuator_reference`); the MATLAB port `matlab/cf_legacy_actuator.m` matches them exactly at the mixer and to within ±1 PWM count after compensation (`cbrtf` rounding). |
| Force/torque | The inverse of the firmware's own `powerDistributionForceTorque` allocation, measured by calling it. |
| Sensors | An ideal estimator in the firmware's conventions (`kalman_core.c`): z up, attitude in degrees with the legacy pitch sign, gyro in deg/s. |
| Gyro filter | The BMI088 driver's `lpf2pApply` at 80 Hz. Coefficients come from the compiled `lpf2pInit`. In CORA it is linear resets of two delay registers per axis. Without it, the PID's 500 Hz rate loop oscillates on this plant. |

**Experiment** (`experiments/closed_loop_pid.py`): one scenario run several ways —
- C;
- the automaton;
- the automaton with control_t's `int16` cast applied before the mixer;
- C and the automaton again at RelTol 1e-6 and at ode45's defaults.

The scenario is hover, x/y/z steps, a yaw step, body-frame velocity mode, and back to position hold.
Results from the 3 s run:

| comparison | largest position gap |
|---|---|
| automaton vs C | 1.1 µm |
| automaton + cast vs C | 1.4 µm |
| default vs 1e-10 solver tolerance | 8e-14 m |

Location switch times are identical across all automaton runs. The gap first appears at the y/z step at
1.0 s (with the cast: at the yaw step, 1.6 s). Roll and pitch casts are absorbed exactly by the
mixer's own `int16_t r = control->roll / 2.0f`, but yaw is not. What remains after the cast is C's
float32 against CORA's double.

```bash
cd tools/ha_extract
PYTHONPATH=. .venv/bin/python experiments/closed_loop_pid.py out/closed_loop/result.json 3.0   # ~15 min
python3 experiments/plot_closed_loop.py out/closed_loop/result.json                          # 4 PNGs
```

---

## Setup

```bash
cd tools/ha_extract
python3 -m venv .venv && .venv/bin/pip install -e '.[test]'      # libclang, networkx, sympy, pytest
```

**Needed only for the CORA stages (7–8):**
- **MATLAB.** The shared install is R2024b, with the Symbolic Math and Optimization toolboxes.
- **The MATLAB Engine for Python** in the venv (`matlabengine` for R2024b).
- **CORA** v2026.1.0 at `~/tools/CORA`, or wherever `HA_EXTRACT_CORA` points.
- **Two local patches to CORA**, kept in `cora_patches/ha_extract.patch` together with the CORA
  commit they apply to:
  1. `hybridAutomaton/derivatives.m` loops over `locIdx` only. Upstream loops over every location
     on every jump: 306 ms → 5 ms per jump at about 2300 locations.
  2. `location/simulate.m` passes optional `params.RelTol` / `params.AbsTol` to `ode45`. The
     default behaviour is unchanged; CORA prints a harmless "Redundant params" warning.

  ```bash
  git -C ~/tools/CORA apply "$PWD/cora_patches/ha_extract.patch"
  ```

The closed-loop stage also needs `gcc` and `make` to resolve the firmware config. The plots need
matplotlib (any Python; the plot script does not import the tool).

**Commands for each stage:**

```bash
.venv/bin/python -m ha_extract.export   src/modules/src/controller/controller_pid.c -f controllerPid --lti   # every stage as SVG/JSON
.venv/bin/python -m ha_extract.discover src/modules/src/controller/controller_pid.c -f controllerPid         # mode fields + witnesses
.venv/bin/python -m ha_extract.commander                                                                    # reachable mode vectors
.venv/bin/python -m ha_extract.lti      src/modules/src/controller/controller_pid.c -f controllerPid         # per-location models, checked
```

---

## Tests

```bash
.venv/bin/python -m pytest -q -m "not slow"     # 60 tests, ~4 min (MATLAB tests skip without MATLAB/CORA)
.venv/bin/python -m pytest -q -m slow           # minutes each
```

| File | What it checks |
|------|----------------|
| `test_parse`, `test_cdg`, `test_match` | Front end: CFG/CDG shape, pattern matching. |
| `test_discover` | Inputs and mode fields derived on a mini firmware (`tests/data/mini_fw`) and on `controllerPid`. |
| `test_automaton`, `test_commander` | Locations, guards and resets; reachable mode vectors. |
| `test_lti` | Per-location maps equal the compiled C. Also: constants that are re-initialized are frozen; impossible regions are proved empty; functions that return structs are executed. |
| `test_cora_tick` | First fitness case, `tick.c`: a value written and branched on in the same call, simulated by CORA against the C function. |
| `test_plant` | Resolved build; allocation; frame and sign conventions; `lpf2p` against the C filter; parameter sources. |
| `test_names` *(slow)* | Rename invariance: renaming every identifier in a copy of the firmware gives the same automaton. |
| `test_cora_pid` *(slow)* | `controllerPid` in CORA against C for 30 calls in one mode and 64 calls switching between 8 mode vectors. |
| `test_cora_closed_loop` *(slow)* | Closed loop against C for 400 calls. *Not yet run; its thresholds still need to be set from the experiment.* |

---

## Files

```
ha_extract/
  parse.py  project.py  ast_util.py  cexpr.py     front end, cross-file lookup, expression parser
  cdg.py                                          CFG / CDG
  discover.py                                     inputs and mode fields (backward slice)
  pattern.py  patterns_controller.py  ...         pattern language and controller patterns
  commander.py                                    reachable mode vectors (IFDS)
  automaton.py                                    locations, decisions, network of automata
  flow.py                                         SSA symbolic execution per location
  lti.py                                          affine maps, sites, regions, checks
  harness.py                                      host-compiled C: constants, step, trace, live loop
  cora.py                                         CORA network and MATLAB builder
  api.py                                          extract_controller / simulate / closed loop
  plant.py  closed_loop.py  matlab/*.m            plant, actuator port, C reference loop
  export.py  match.py  dump_ast.py                inspection tools
experiments/   closed_loop_pid.py, plot_closed_loop.py
cora_patches/  local CORA patches + base commit
tests/         unit and slow tests, tests/data/mini_fw
out/           generated (export output; _harness, _plant, _fwconfig and closed_loop are git-ignored)
```

---

## What is still chosen by hand

These are the places where a name, table or modelling choice is written into the tool rather than
derived. They are listed so they can be checked or replaced.

- **Library effects (`commander.LIBRARY`):** the memory effects of `memset`, `memcpy` and the
  FreeRTOS queue functions are entered by hand. Selecting them automatically is planned.
- **The `int16` casts** on `control->roll/pitch/yaw` are not part of the linear models. Their effect
  is below 1 count per call. The closed-loop experiment measures what it adds up to.
- **The plant interface (`plant.py`):**
  - the frame map `P = diag(1, −1, −1)` between findeoms and the firmware;
  - the list of `control_t` fields the mixer reads (`REGISTERS`);
  - the ideal-estimator `sensor_map` (its conventions are taken from `kalman_core.c`);
  - the constant battery voltage;
  - no motor lag.
- **Where some firmware constants are read:** the gyro filter's rate and cutoff are taken from the
  driver source with a regular expression, and `NBR_OF_MOTORS` from `motors.h` the same way (that
  header cannot be compiled on the host).
- **Time encoding in CORA:** the `T/4` offset (open loop), `T/2` start and `D = T/4` (closed loop),
  and the micro-step length δ are choices of the encoding, not of the controller.
- **One firmware configuration:** constants are read for one build (`cf2_defconfig`, or the parsing
  stub). Other platforms need their own run.
