"""Find function definitions in other files of the firmware and tell which functions have effects.

The controller entry function calls into other translation units (position_controller_pid.c,
attitude_pid_controller.c, utils/pid.c, utils/filter.c, ...). A call's cursor only points at
the prototype in a header, so the definition is looked up by name in the source files of
SEARCH_DIRS; those files are parsed on demand with the same flags as the main file.
"""
from __future__ import annotations

import re
from pathlib import Path

import clang.cindex as ci

from ha_extract.ast_util import MacroIndex, arrow_access, binary_op, children, strip, unary_op
from ha_extract.parse import REPO_ROOT, parse_file

K = ci.CursorKind
SEARCH_DIRS = ("src/modules/src/controller", "src/utils/src")
_DEF_LINE = re.compile(r"^(?!\s|#|//|/\*|\*|typedef|return|if|else|for|while|switch)[\w \t\*]*?\b(\w+)\s*\(")
_CMP = ("==", "!=", "<=", ">=")


def is_global(decl: ci.Cursor) -> bool:
    """File-scope variable or a static local (persists across calls)."""
    return decl.kind == K.VAR_DECL and (decl.semantic_parent.kind == K.TRANSLATION_UNIT
                                       or decl.storage_class == ci.StorageClass.STATIC)


def _writes_nonlocal(lv: ci.Cursor) -> bool:
    """Does assigning to lvalue `lv` change memory that outlives the call?"""
    x, deref = strip(lv), False
    while True:
        if x.kind == K.MEMBER_REF_EXPR:
            kids = children(x)
            if not kids:
                return True
            deref |= arrow_access(kids[0])
            x = strip(kids[0])
        elif x.kind == K.ARRAY_SUBSCRIPT_EXPR:
            base = strip(children(x)[0])
            deref |= base.type.get_canonical().kind == ci.TypeKind.POINTER
            x = base
        elif unary_op(x) == "*":
            deref, x = True, strip(children(x)[0])
        elif x.kind == K.DECL_REF_EXPR and x.referenced is not None:
            ref = x.referenced
            return is_global(ref) or (ref.kind == K.PARM_DECL and deref)
        else:
            return True                                   # unknown lvalue: assume it escapes


class ProjectIndex:
    def __init__(self, tu: ci.TranslationUnit, search_dirs=SEARCH_DIRS):
        self.main = tu.spelling
        self.tus: dict[str, ci.TranslationUnit] = {self.main: tu}
        self.macro_index: dict[str, MacroIndex] = {}
        self.search_dirs = search_dirs
        self._names: dict[str, list[Path]] | None = None
        self._defs: dict[str, ci.Cursor | None] = {}
        self._effect: dict[str, bool] = {}

    # ---- locating definitions
    def _scan(self) -> dict[str, list[Path]]:
        if self._names is None:
            self._names = {}
            for d in self.search_dirs:
                for f in sorted((REPO_ROOT / d).glob("*.c")):
                    for line in f.read_text(errors="replace").splitlines():
                        m = _DEF_LINE.match(line)
                        if m and not line.rstrip().endswith(";"):
                            self._names.setdefault(m.group(1), []).append(f)
        return self._names

    def tu(self, path: str | Path) -> ci.TranslationUnit:
        key = str(Path(path).resolve())
        if key not in self.tus:
            self.tus[key] = parse_file(key).tu
        return self.tus[key]

    def macros(self, tu: ci.TranslationUnit) -> MacroIndex:
        if tu.spelling not in self.macro_index:
            self.macro_index[tu.spelling] = MacroIndex(tu)
        return self.macro_index[tu.spelling]

    def definition(self, call: ci.Cursor) -> ci.Cursor | None:
        """Definition of the function a CALL_EXPR calls, in this file or another one."""
        ref = call.referenced
        if ref is None or ref.kind != K.FUNCTION_DECL:
            return None
        d = ref.get_definition()
        if d is not None:
            return d
        name = ref.spelling
        if name not in self._defs:
            self._defs[name] = None
            for f in self._scan().get(name, []):
                for c in self.tu(f).cursor.get_children():
                    if (c.kind == K.FUNCTION_DECL and c.spelling == name and c.is_definition()
                            and c.storage_class != ci.StorageClass.STATIC):
                        self._defs[name] = c
                        break
                if self._defs[name] is not None:
                    break
        return self._defs[name]

    # ---- effects
    def effectful(self, defn: ci.Cursor, _stack: tuple = ()) -> bool:
        """Does the function write globals, statics or memory reached through its pointer
        parameters (directly or through callees)? Pure functions stay symbolic."""
        key = defn.get_usr() or defn.spelling
        if key in self._effect:
            return self._effect[key]
        if key in _stack:
            return False
        result = False
        for k in defn.walk_preorder():
            op = binary_op(k)
            if (op and op.endswith("=") and op not in _CMP) or unary_op(k) in ("++", "--"):
                if _writes_nonlocal(children(k)[0]):
                    result = True
                    break
            elif k.kind == K.CALL_EXPR:
                d = self.definition(k)
                if d is not None and self.effectful(d, _stack + (key,)):
                    result = True
                    break
        self._effect[key] = result
        return result
