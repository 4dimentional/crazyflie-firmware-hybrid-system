"""Field names are not used to find or identify the mode fields.

The declarations of the discovered fields (every step of their paths) are renamed in a copy of
the sources, by declaration with libclang (tests/rename.py). The discovered fields, the HA guards
and components, the flat locations and the reachable tuples must be the same under that renaming.
Which declarations to rename comes from the first run; no field name is written here."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from rename import apply, expand_macros, field_edits          # noqa: E402

from ha_extract.parse import REPO_ROOT           # noqa: E402

DUMP = str(Path(__file__).parent / "pipeline_dump.py")
MINI = Path(__file__).parent / "data" / "mini_fw" / "ctrl.c"


def dump(file, function, files=None, root=None) -> dict:
    cmd = [sys.executable, DUMP, str(file), function] + (["--files", *map(str, files)] if files else []) \
        + (["--root", str(root)] if root is not None else [])
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def new_names(first: dict) -> dict[str, str]:
    """USR of every declaration on the discovered paths -> a fresh name."""
    usrs = list(dict.fromkeys(u for p in first["paths"] for u in p))
    return {u: f"rnf{i}q" for i, u in enumerate(usrs)}


def mapped_back(result: dict, names: dict[str, str]) -> dict:
    text = json.dumps(result)
    for usr, new in names.items():
        old = usr.rsplit("@", 1)[-1]                          # c:@S@setpoint_s@FI@mode -> mode
        text = re.sub(rf"\b{new}\b", old, text)
    return json.loads(text)


def check(first: dict, renamed: dict, names: dict) -> None:
    new_errors = set(renamed["errors"]) - set(first["errors"])
    assert not new_errors, sorted(new_errors)[:5]            # every reference was renamed
    assert any(new in json.dumps(renamed) for new in names.values())     # the new names are used
    assert mapped_back(renamed, names) == first


def test_mini_controller_is_name_invariant(tmp_path):
    first = dump(MINI, "ctrl", files=[MINI])
    assert first["access"]                                    # something was discovered
    names = new_names(first)
    shutil.copy(MINI, tmp_path / MINI.name)
    expand_macros([MINI], set(names), MINI.parent, tmp_path)
    skipped = apply(field_edits([tmp_path / MINI.name], names), [MINI.parent.resolve(), tmp_path.resolve()],
                    tmp_path)
    assert not skipped
    renamed = dump(tmp_path / MINI.name, "ctrl", files=[tmp_path / MINI.name])
    check(first, renamed, names)


@pytest.mark.slow
def test_crazyflie_pid_is_name_invariant(tmp_path):
    pid = "src/modules/src/controller/controller_pid.c"
    first = dump(REPO_ROOT / pid, "controllerPid")
    names = new_names(first)
    # files that can mention the declarations: the first step's names and the types of later steps
    words = set()
    for p in first["paths"]:
        words.add(p[0].rsplit("@", 1)[-1])
        words |= {re.split(r"@FI@", u)[0].rsplit("@", 1)[-1] for u in p[1:]}
    rx = re.compile(r"\b(" + "|".join(map(re.escape, sorted(words))) + r")\b")
    files = [f for f in sorted((REPO_ROOT / "src").rglob("*.c")) if rx.search(f.read_text(errors="replace"))]
    shutil.copytree(REPO_ROOT / "src", tmp_path / "src")
    expanded = expand_macros(files, set(names), REPO_ROOT, tmp_path)       # e.g. UNPACK(x) in a decoder
    copies = [tmp_path / f.relative_to(REPO_ROOT) for f in files]
    skipped = apply(field_edits(copies, names), [REPO_ROOT, tmp_path.resolve()], tmp_path)
    assert not skipped, skipped[:5]
    print(f"renamed {len(names)} declarations in {len(files)} files ({expanded} macro invocations expanded)")
    renamed = dump(tmp_path / pid, "controllerPid", root=tmp_path)
    check(first, renamed, names)
    assert len(first["tuples"]) == 89
