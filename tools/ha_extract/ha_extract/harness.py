"""Build and run the original controller C code on the host.

The entry function's file and the files of the functions it calls are compiled as one
translation unit (`#include "x.c"` for each), so static variables such as `pidRollRate`
or `this.pidX` can be read and written by name. Two programs are generated:

  constants   calls <entry>Init() and prints the values of the given C expressions
              (gains, filter coefficients, macros such as ATTITUDE_UPDATE_DT);
  stepper     for each trial read from stdin: set the mode vector and inputs, run one
              warm-up call (so `setpointModeChanged` sees no change), overwrite the
              state variables, run one call with the given stabilizerStep, print the
              state and outputs.

Paths use the entry function's parameter names (setpoint->position.x); in the harness the
parameters are local structs (v_setpoint.position.x).
"""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import clang.cindex as ci

from ha_extract.parse import REPO_ROOT, TOOL_ROOT, compile_args

K = ci.CursorKind
BUILD_DIR = TOOL_ROOT / "out" / "_harness"
_UNDEF = re.compile(r"undefined reference to `(\w+)'")


class HarnessError(RuntimeError):
    pass


@dataclass
class Param:
    name: str
    pointer: bool
    type: str          # pointee type for pointers, else the type


class Harness:
    def __init__(self, fn: ci.Cursor, files: list[str], index=None):
        if shutil.which("gcc") is None:
            raise HarnessError("gcc not found")
        self.fn, self.index = fn, index
        self.files = list(dict.fromkeys(str(Path(f).resolve()) for f in files))
        self.params = []
        for p in fn.get_arguments():
            t = p.type.get_canonical()
            if t.kind == ci.TypeKind.POINTER:
                pointee = p.type.get_pointee().spelling.replace("const ", "").strip()
                self.params.append(Param(p.spelling, True, pointee))
            else:
                self.params.append(Param(p.spelling, False, p.type.spelling))
        init = f"{fn.spelling}Init"
        self.init = init if any(c.kind == K.FUNCTION_DECL and c.spelling == init
                                for c in fn.translation_unit.cursor.get_children()) else None

    # ---- C text helpers
    def c_lvalue(self, path: str) -> str:
        for p in self.params:
            if p.pointer and (path == p.name or path.startswith(p.name + "->")):
                return f"v_{p.name}" + ("." + path[len(p.name) + 2:] if path != p.name else "")
            if not p.pointer and path == p.name:
                return f"v_{p.name}"
        return path

    def _prelude(self) -> str:
        inc = "".join(f'#include "{f}"\n' for f in self.files)
        return inc + "#include <stdio.h>\n#include <stdlib.h>\n"

    def _flags(self) -> list[str]:
        return [a for a in compile_args() if a.startswith(("-I", "-D", "-std"))]

    def _build(self, source: str, tag: str) -> Path:
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        files = list(self.files)
        for _ in range(8):                                # add files until it links
            src = (self._prelude() if files == self.files else
                   "".join(f'#include "{f}"\n' for f in files) + "#include <stdio.h>\n#include <stdlib.h>\n")
            src += source
            key = hashlib.sha1(src.encode()).hexdigest()[:12]
            exe = BUILD_DIR / f"{tag}_{key}"
            if exe.exists():
                return exe
            c = BUILD_DIR / f"{tag}_{key}.c"
            c.write_text(src)
            r = subprocess.run(["gcc", *self._flags(), "-O0", "-w", str(c), "-o", str(exe), "-lm"],
                               capture_output=True, text=True)
            if r.returncode == 0:
                self.files = files
                return exe
            missing = set(_UNDEF.findall(r.stderr))
            added = False
            if missing and self.index is not None:
                names = self.index._scan()
                for m in missing:
                    for f in names.get(m, []):
                        f = str(f.resolve())
                        if f not in files:
                            files.append(f)
                            added = True
                            break
            if not added:
                raise HarnessError(f"gcc failed:\n{r.stderr[-2000:]}")
        raise HarnessError("could not link the harness")

    # ---- programs
    def constants(self, exprs: list[str]) -> dict[str, float]:
        """Values of C expressions after <entry>Init(). Expressions that do not compile
        as a number are left out."""
        exprs = list(dict.fromkeys(exprs))
        while True:
            body = "".join(f'  printf("%.17g\\n", (double)({self.c_lvalue(e)}));\n' for e in exprs)
            src = f"int main(void) {{\n  {self.init + '();' if self.init else ''}\n{body}  return 0;\n}}\n"
            try:
                exe = self._build(src, "const")
                break
            except HarnessError as err:
                bad = self._bad_lines(str(err), src)
                if not bad:
                    raise
                exprs = [e for i, e in enumerate(exprs) if i not in bad]
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split()
        return {e: float(v) for e, v in zip(exprs, out)}

    def _bad_lines(self, err: str, src: str) -> set[int]:
        """Indices of printf lines that gcc rejected."""
        lines = src.splitlines()
        first = next(i for i, l in enumerate(lines) if l.startswith("int main"))
        bad = set()
        for m in re.finditer(r"const_[0-9a-f]+\.c:(\d+):\d+: error", err):
            ln = int(m.group(1)) - 1 - len(self.files) - 2     # prelude lines precede
            k = ln - (first + 2)
            if k >= 0:
                bad.add(k)
        return bad

    def stepper(self, modes: list[str], states: list[str], inputs: list[str], outputs: list[str]):
        """Compile the step runner. Returns a function trials -> list of output vectors;
        a trial is (stabilizerStep, mode values, state values, input values)."""
        step_param = next((p for p in self.params if not p.pointer), None)
        decls = "".join(f"  static {p.type} v_{p.name};\n" for p in self.params if p.pointer)
        call = ", ".join(f"&v_{p.name}" if p.pointer else "step" for p in self.params)
        warm = ", ".join(f"&v_{p.name}" if p.pointer else "1" for p in self.params)
        rd = lambda lv, ty="double": f"    {{ double t; if (scanf(\"%lf\", &t) != 1) return 0; {lv} = ({ty})t; }}\n"
        body = (
            "int main(void) {\n" + decls +
            (f"  {self.init}();\n" if self.init else "") +
            "  long step;\n"
            "  while (scanf(\"%ld\", &step) == 1) {\n" +
            "".join(rd(self.c_lvalue(m), "int") for m in modes) +
            "".join(rd(self.c_lvalue(u)) for u in inputs) +
            f"    {self.fn.spelling}({warm});\n" +
            "".join(rd(self.c_lvalue(s)) for s in states) +
            f"    {self.fn.spelling}({call});\n" +
            "".join(f'    printf("%.17g\\n", (double)({self.c_lvalue(o)}));\n' for o in outputs) +
            "  }\n  return 0;\n}\n")
        if step_param is None:
            body = body.replace("step)", "0)")
        exe = self._build(body, "step")

        def run(trials) -> list[list[float]]:
            lines = []
            for step, mv, sv, uv in trials:
                lines.append(" ".join([str(step), *(repr(float(x)) for x in [*mv, *uv, *sv])]))
            r = subprocess.run([str(exe)], input="\n".join(lines) + "\n", capture_output=True,
                               text=True, check=True)
            vals = [float(x) for x in r.stdout.split()]
            n = len(outputs)
            return [vals[i * n:(i + 1) * n] for i in range(len(trials))]
        return run

    def tracer(self, states: list[str], inputs: list[str], outputs: list[str]):
        """Compile a multi-step runner: <entry>Init(), set the state variables, then call the
        entry function once per step with that step's inputs. Returns
        run(state values, [(stabilizerStep, input values), ...]) -> per step the values of
        `outputs` after the call."""
        decls = "".join(f"  static {p.type} v_{p.name};\n" for p in self.params if p.pointer)
        call = ", ".join(f"&v_{p.name}" if p.pointer else "step" for p in self.params)
        rd = lambda lv: f"  {{ double t; if (scanf(\"%lf\", &t) != 1) return 1; {lv} = t; }}\n"
        body = (
            "int main(void) {\n" + decls +
            (f"  {self.init}();\n" if self.init else "") +
            "".join(rd(self.c_lvalue(s)) for s in states) +
            "  long step;\n"
            "  while (scanf(\"%ld\", &step) == 1) {\n" +
            "".join("  " + rd(self.c_lvalue(u)) for u in inputs) +
            f"    {self.fn.spelling}({call});\n" +
            "".join(f'    printf("%.17g\\n", (double)({self.c_lvalue(o)}));\n' for o in outputs) +
            "  }\n  return 0;\n}\n")
        exe = self._build(body, "trace")

        def run(x0: list[float], steps) -> list[list[float]]:
            lines = [" ".join(repr(float(x)) for x in x0)]
            lines += [" ".join([str(int(s)), *(repr(float(x)) for x in uv)]) for s, uv in steps]
            r = subprocess.run([str(exe)], input="\n".join(lines) + "\n", capture_output=True,
                               text=True, check=True)
            vals = [float(x) for x in r.stdout.split()]
            n = len(outputs)
            return [vals[i * n:(i + 1) * n] for i in range(len(steps))]
        return run

    def live(self, states: list[str], inputs: list[str], outputs: list[str]) -> "LiveRunner":
        """The tracer's program run one call at a time, for closed loops: Init, the state
        variables set once, then each call(step, input values) runs the entry function once
        and returns the values of `outputs` after it."""
        decls = "".join(f"  static {p.type} v_{p.name};\n" for p in self.params if p.pointer)
        call = ", ".join(f"&v_{p.name}" if p.pointer else "step" for p in self.params)
        rd = lambda lv: f"  {{ double t; if (scanf(\"%lf\", &t) != 1) return 1; {lv} = t; }}\n"
        body = (
            "int main(void) {\n" + decls +
            (f"  {self.init}();\n" if self.init else "") +
            "".join(rd(self.c_lvalue(s)) for s in states) +
            "  long step;\n"
            "  while (scanf(\"%ld\", &step) == 1) {\n" +
            "".join("  " + rd(self.c_lvalue(u)) for u in inputs) +
            f"    {self.fn.spelling}({call});\n" +
            "".join(f'    printf("%.17g\\n", (double)({self.c_lvalue(o)}));\n' for o in outputs) +
            "    fflush(stdout);\n  }\n  return 0;\n}\n")
        return LiveRunner(self._build(body, "live"), len(outputs))


class LiveRunner:
    def __init__(self, exe: Path, n_out: int):
        self.exe, self.n_out, self.proc = exe, n_out, None

    def start(self, x0: list[float]) -> None:
        self.close()
        self.proc = subprocess.Popen([str(self.exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)
        self.proc.stdin.write(" ".join(repr(float(x)) for x in x0) + "\n")

    def call(self, step: int, values: list[float]) -> list[float]:
        self.proc.stdin.write(" ".join([str(int(step)), *(repr(float(x)) for x in values)]) + "\n")
        self.proc.stdin.flush()
        return [float(self.proc.stdout.readline()) for _ in range(self.n_out)]

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
            self.proc = None
