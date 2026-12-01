"""Parser for the C-like expressions produced by flow.py (SSA names, paths, calls, ite).

    parse("this.pidZ.pid.integ + (this.pidZ.pid.error@pid:L62 * this.pidZ.pid.dt)")

returns a small AST of tuples; lti.py evaluates it to sympy:

    ('num', float)
    ('ref', ssa_name | None, path)    ssa_name like 'x@pid:L108' (then path is the field
                                      suffix after it, e.g. '.z'); otherwise path is a
                                      variable path such as 'setpoint->position.x'
    ('call', name, [args])
    ('un', op, x)                     op in - + ! ~
    ('bin', op, a, b)
    ('cast', type, x)
    ('tern', c, a, b)
"""
from __future__ import annotations

import re

_TYPES = {"float", "double", "int", "unsigned", "signed", "long", "short", "char", "bool", "_Bool",
          "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t",
          "size_t", "const", "stab_mode_t"}

_TOKEN = re.compile(r"""
    (?P<num>   0[xX][0-9a-fA-F]+[uUlL]* | (?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fFuUlL]* )
  | (?P<ref>   [A-Za-z_][\w:]*(?:(?:->|\.)[A-Za-z_]\w*)*
               (?:@(?:\w+:)?L\d+[φ?]?(?:\#\d+)?(?:(?:->|\.)[A-Za-z_]\w*)*)?
               (?:→[A-Za-z_][\w.\->]*)? )
  | (?P<op>    <<|>>|<=|>=|==|!=|&&|\|\||[-+*/%<>!~&|^?:(),{}=\[\]] )
  | (?P<ws>    \s+ )
""", re.X)

_BIN = {"||": 4, "&&": 5, "|": 6, "^": 7, "&": 8, "==": 9, "!=": 9, "<": 10, ">": 10, "<=": 10,
        ">=": 10, "<<": 11, ">>": 11, "+": 12, "-": 12, "*": 13, "/": 13, "%": 13}


class ParseError(ValueError):
    pass


def tokenize(s: str) -> list[tuple[str, str]]:
    out, i = [], 0
    while i < len(s):
        m = _TOKEN.match(s, i)
        if not m:
            raise ParseError(f"cannot tokenize at {s[i:i + 20]!r}")
        i = m.end()
        kind = m.lastgroup
        if kind != "ws":
            out.append((kind, m.group()))
    return out


def _split_ref(text: str) -> tuple[str | None, str]:
    """'r_error@L164.z' -> ('r_error@L164', '.z'); 'state->a.b' -> (None, 'state->a.b')."""
    if "→" in text:
        raise ParseError(f"output of an opaque call: {text}")
    m = re.match(r"(.*@(?:\w+:)?L\d+[φ?]?(?:#\d+)?)(.*)$", text)
    if m:
        return m.group(1), m.group(2)
    return None, text


class _Parser:
    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self, k=0):
        return self.t[self.i + k] if self.i + k < len(self.t) else (None, None)

    def take(self, val=None):
        tok = self.peek()
        if tok[0] is None or (val is not None and tok[1] != val):
            raise ParseError(f"expected {val!r}, got {tok[1]!r}")
        self.i += 1
        return tok

    def expr(self, min_prec=0):
        left = self.unary()
        while True:
            kind, v = self.peek()
            if kind == "op" and v == "?" and min_prec <= 3:
                self.take("?")
                a = self.expr(0)
                self.take(":")
                b = self.expr(3)
                left = ("tern", left, a, b)
                continue
            if kind != "op" or v not in _BIN or _BIN[v] < min_prec:
                return left
            self.take()
            right = self.expr(_BIN[v] + 1)
            left = ("bin", v, left, right)

    def _is_cast(self):
        if self.peek()[1] != "(":
            return False
        j, seen = 1, False
        while True:
            kind, v = self.peek(j)
            if v == ")":
                return seen
            if kind != "ref" or v not in _TYPES and not (v.endswith("_t") and "@" not in v):
                if v != "*":
                    return False
            seen = True
            j += 1

    def unary(self):
        kind, v = self.peek()
        if kind == "op" and v in ("-", "+", "!", "~"):
            self.take()
            return ("un", v, self.unary())
        if kind == "op" and v in ("&", "*", "{"):
            raise ParseError(f"unsupported operator {v!r}")
        if self._is_cast():
            self.take("(")
            parts = []
            while self.peek()[1] != ")":
                parts.append(self.take()[1])
            self.take(")")
            return ("cast", " ".join(parts), self.unary())
        return self.postfix()

    def postfix(self):
        kind, v = self.peek()
        if kind == "num":
            self.take()
            return ("num", float(int(v.rstrip("uUlL"), 16)) if v.lower().startswith("0x")
                    else float(v.rstrip("fFuUlL")))
        if kind == "op" and v == "(":
            self.take()
            e = self.expr()
            self.take(")")
            if self.peek()[1] == "{":
                raise ParseError("functional struct update")
            return e
        if kind == "ref":
            self.take()
            if self.peek()[1] == "(":                     # call
                self.take("(")
                args = []
                if self.peek()[1] != ")":
                    args.append(self.expr())
                    while self.peek()[1] == ",":
                        self.take(",")
                        args.append(self.expr())
                self.take(")")
                return ("call", v, args)
            if self.peek()[1] == "{":
                raise ParseError("functional struct update")
            ssa, path = _split_ref(v)
            return ("ref", ssa, path)
        raise ParseError(f"unexpected token {v!r}")


def parse(s: str):
    p = _Parser(tokenize(s))
    e = p.expr()
    if p.peek()[0] is not None:
        raise ParseError(f"trailing tokens at {p.peek()[1]!r}")
    return e


def leaf_paths(node, out: set | None = None) -> set[str]:
    """Variable paths (non-SSA references) used in an AST."""
    out = set() if out is None else out
    if node[0] == "ref" and node[1] is None:
        out.add(node[2])
    for x in node[1:]:
        if isinstance(x, tuple):
            leaf_paths(x, out)
        elif isinstance(x, list):
            for y in x:
                leaf_paths(y, out)
    return out
