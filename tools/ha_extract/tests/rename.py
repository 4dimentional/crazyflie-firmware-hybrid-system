"""Rename struct fields by declaration (libclang), for the name-invariance tests.

Every cursor that is a given FIELD_DECL or refers to one (member access, designated initializer)
is located with clang at its spelling location, and its identifier is replaced in a copy of the
sources. Text search is not used, so other members, variables or macros with the same spelling
stay untouched.

A reference written inside a macro body, or made of a macro argument that the body also uses for
other declarations (`#define UNPACK(x) sp->mode.x = ...; sp->position.x = ...`), has no token of
its own. Such macro invocations are first expanded in place in the copy (pass 1), then the
fields are renamed on the expanded copy (pass 2)."""
from __future__ import annotations

import ctypes
from collections import defaultdict
from pathlib import Path

import clang.cindex as ci

from ha_extract.parse import parse_file

K = ci.CursorKind

_spelling = ci.conf.lib.clang_getSpellingLocation
_spelling.argtypes = [ci.SourceLocation, ctypes.POINTER(ci.c_object_p), ctypes.POINTER(ctypes.c_uint),
                      ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
_spelling.restype = None


def spelling_location(loc: ci.SourceLocation) -> tuple[str | None, int]:
    """Where the token is written (inside a macro argument: in the argument, not at the macro)."""
    f, line, col, off = ci.c_object_p(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
    _spelling(loc, ctypes.byref(f), ctypes.byref(line), ctypes.byref(col), ctypes.byref(off))
    return (str(Path(ci.File(f).name).resolve()) if f else None), off.value


def _references(tu, usrs):
    for c in tu.cursor.walk_preorder():
        if c.kind == K.FIELD_DECL:
            usr = c.get_usr()
        elif c.kind in (K.MEMBER_REF_EXPR, K.MEMBER_REF) and c.referenced is not None:
            usr = c.referenced.get_usr()
        else:
            continue
        if usr in usrs:
            yield c, usr, (c.spelling if c.kind != K.MEMBER_REF else c.referenced.spelling)


def _rel(path: str, roots: list[Path]) -> Path | None:
    for r in roots:
        try:
            return Path(path).relative_to(r)
        except ValueError:
            pass
    return None


# ---------------------------------------------------------------- pass 1: expand macro invocations
def _split_args(toks: list[str]) -> list[list[str]]:
    args, cur, depth = [], [], 0
    for t in toks:
        if t in "([{":
            depth += 1
        elif t in ")]}":
            depth -= 1
        if t == "," and depth == 0:
            args.append(cur)
            cur = []
        else:
            cur.append(t)
    args.append(cur)
    return args


def _expand(defn: ci.Cursor, inst: ci.Cursor) -> str | None:
    """Text of a function-like macro invocation with its arguments substituted (# and ##)."""
    dt = list(defn.get_tokens())
    if len(dt) < 2 or dt[1].spelling != "(" or dt[1].extent.start.offset != dt[0].extent.end.offset:
        return None                                                   # object-like
    close = next(i for i, t in enumerate(dt) if t.spelling == ")")
    params = [t.spelling for t in dt[2:close] if t.spelling != ","]
    body = [t.spelling for t in dt[close + 1:]]
    it = [t.spelling for t in inst.get_tokens()]
    if len(it) < 3 or it[1] != "(":
        return None
    depth, end = 0, None
    for i, t in enumerate(it[1:], 1):
        depth += t == "("
        depth -= t == ")"
        if depth == 0:
            end = i
            break
    args = dict(zip(params, _split_args(it[2:end])))
    out: list[str] = []
    i = 0
    while i < len(body):
        t = body[i]
        if t == "#" and i + 1 < len(body) and body[i + 1] in args:
            out.append('"' + " ".join(args[body[i + 1]]) + '"')
            i += 2
            continue
        if t == "##" and out and i + 1 < len(body):
            nxt = body[i + 1]
            rhs = args.get(nxt, [nxt])
            out[-1] = out[-1] + (rhs[0] if rhs else "")
            out += rhs[1:]
            i += 2
            continue
        out += args.get(t, [t])
        i += 1
    return " ".join(out)


def expand_macros(files: list[Path], usrs: set[str], src_root: Path, dst_root: Path) -> int:
    """Pass 1: in the copy, expand every macro invocation that contains a reference to one of the
    declarations without a token of its own. Returns the number of invocations expanded."""
    n = 0
    for f in files:
        tu = parse_file(f).tu
        fpath = str(Path(f).resolve())
        data = Path(f).read_bytes()
        at: set[int] = set()
        for c, _, old in _references(tu, usrs):
            fname, off = spelling_location(c.location)
            if fname == fpath and data[off:off + len(old)] != old.encode():
                at.add(off)
        if not at:
            continue
        insts = [c for c in tu.cursor.get_children()
                 if c.kind == K.MACRO_INSTANTIATION and c.location.file is not None
                 and str(Path(c.location.file.name).resolve()) == fpath and c.extent.start.offset in at]
        edits = []
        for inst in insts:
            text = _expand(inst.referenced, inst) if inst.referenced is not None else None
            if text is None:
                continue
            toks = list(inst.get_tokens())
            depth, end = 0, None
            for t in toks[1:]:
                depth += t.spelling == "("
                depth -= t.spelling == ")"
                if depth == 0:
                    end = t.extent.end.offset
                    break
            edits.append((inst.extent.start.offset, end, text))
        for s, e, text in sorted(edits, reverse=True):
            data = data[:s] + text.encode() + data[e:]
            n += 1
        (dst_root / Path(f).resolve().relative_to(src_root)).write_bytes(data)
    return n


# ---------------------------------------------------------------- pass 2: rename by declaration
def field_edits(files: list[Path], new_names: dict[str, str]) -> dict[str, dict[int, tuple[str, str]]]:
    """file -> {byte offset: (old name, new name)} for every occurrence of the FIELD_DECLs whose
    USR is a key of `new_names`, found in the translation units of `files` (headers included)."""
    edits: dict[str, dict[int, tuple[str, str]]] = defaultdict(dict)
    for f in files:
        tu = parse_file(f).tu
        for c, usr, old in _references(tu, set(new_names)):
            fname, off = spelling_location(c.location)
            if fname is not None:
                edits[fname][off] = (old, new_names[usr])
    return edits


def apply(edits: dict[str, dict[int, tuple[str, str]]], roots: list[Path], dst_root: Path) -> list[str]:
    """Write the renamed files under dst_root (paths relative to whichever of `roots` holds them).
    Returns the occurrences whose bytes did not hold the old name."""
    by_rel: dict[Path, tuple[Path, dict]] = {}
    for path, at in edits.items():
        rel = _rel(path, roots)
        if rel is None:
            continue
        src = dst_root / rel if (dst_root / rel).exists() else Path(path)
        by_rel.setdefault(rel, (src, {}))[1].update(at)
    skipped = []
    for rel, (src, at) in by_rel.items():
        data = src.read_bytes()
        for off in sorted(at, reverse=True):
            old, new = at[off]
            if data[off:off + len(old)] != old.encode():
                skipped.append(f"{rel}@{off}: {data[off:off + len(old)]!r} != {old}")
                continue
            data = data[:off] + new.encode() + data[off + len(old):]
        (dst_root / rel).write_bytes(data)
    return skipped
