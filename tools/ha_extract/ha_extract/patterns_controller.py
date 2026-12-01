"""Patterns for mode-dependent computation in Crazyflie controllers.

Instead of the paper's "state variable + transition" templates, controllers
select a control law by the setpoint's mode fields:

  @main @level 0 @coverage partialtoplevel
  PController:   { ...statements, each possibly one of BODY... }

  PModeBranch:   if (PModePred) { BODY } else { PModeBranch | BODY }   (else-if chains)
  PModePred:     ⟦sp⟧->mode.⟦field⟧ ==/!= ⟦modeConst⟧                 sp global; field, modeConst local
               | ⟦sp⟧->⟦flag⟧                                        a bool field (velocity_body)
               | PModePred && PModePred | PModePred || PModePred | !PModePred
  PNanCheck:     if (⟦v⟧ == ⟦v⟧) { BODY } else { BODY }                NaN test: the same local metavariable
                                                                     on both sides forces equal operands
  PContGuard:    if (PContPred) { BODY } else { BODY }                 guard over continuous values
  PContPred:     ⟦lhs⟧ <op> ⟦rhs⟧  (both numeric, non-enum)  | && | ||
  PTiming:       if (RATE_DO_EXECUTE(⟦rate⟧, ⟦tick⟧)) { BODY }       sub-rate execution, also the
               | if (!RATE_DO_EXECUTE(...)) { ... } else { BODY }    early-return form (body under F)
  PReset:        if (⟦g⟧) { ... ⟦…Reset/Reinit…⟧(...) ... }           reset jump on an event
  PResetCall:    ⟦…Reset/Reinit…⟧(...);
  PLoop / POtherIf: anything else with a body, so nested patterns are still found.

BODY is the ordered alternative list below: each statement of a body is tried
against these in turn and the first that fits becomes a child instance.
"""
from __future__ import annotations

from ha_extract.ast_util import is_bool, is_numeric
from ha_extract.pattern import (
    Any_, BinOp, Call, Const, Expr, Field, If, Loop, Macro, Member, Only, Or, PatternDef,
    PatternSet, Ref, Region, Stmt, UnOp, Var,
)

RESET_RX = r".*(Reset|Reinit|reset|reinit).*"
CMP_OPS = ("<", ">", "<=", ">=", "==", "!=")

BODY = [
    Ref("PTiming"),
    Ref("PModeBranch"),
    Ref("PNanCheck"),
    Ref("PContGuard"),
    Ref("PReset"),
    Ref("PLoop"),
    Ref("POtherIf"),
    Ref("PResetCall"),
]


def body(name: str) -> Region:
    return Region(name, nested=BODY)


_rate = Macro(r"RATE_DO_EXECUTE(_HZ)?", args=("rate", "tick"))

_MODE_PRED_BY_NAME = PatternDef("PModePred", Or(
        BinOp(("==", "!="),
              Member(Member(Var("sp", "global"), "mode"), Field("field")),
              Const("modeConst"),
              commutative=True, op_var="op"),
        Member(Var("sp", "global"), Field("flag"), where=is_bool),     # sp->velocity_body
        BinOp("&&", Ref("PModePred"), Ref("PModePred"), op_var="op"),
        BinOp("||", Ref("PModePred"), Ref("PModePred"), op_var="op"),
        UnOp("!", Ref("PModePred")),
    ))


def controller_patterns(mode_condition=None) -> PatternSet:
    """The controller patterns. With `mode_condition` (a predicate on a condition cursor, from
    discover.Discovery) a branch is a mode branch when its resolved condition is a predicate over
    the discovered mode fields; nothing is selected by name. Without it, the original name-based
    PModePred (`sp->mode.field == c`, `sp->flag`) is used."""
    if mode_condition is not None:
        mode_pred = PatternDef("PModePred", Expr("cond", where=mode_condition))
    else:
        mode_pred = _MODE_PRED_BY_NAME
    return PatternSet(
        PatternDef("PController", Region("top", nested=BODY), main=True, level=0,
                   coverage="partialtoplevel"),

        PatternDef("PTiming", Or(
            If(_rate, then=body("then")),
            If(UnOp("!", _rate), else_=body("else")),
        )),

        PatternDef("PModeBranch", If(
            Ref("PModePred"),
            then=body("then"),
            else_=Or(Only(Ref("PModeBranch"), "elif"), body("else")),
        )),

        mode_pred,

        PatternDef("PNanCheck", If(
            BinOp(("==", "!="), Expr("v", where=is_numeric), Expr("v"), op_var="op"),
            then=body("then"), else_=body("else"),
        )),

        PatternDef("PContGuard", If(
            Ref("PContPred"),
            then=body("then"),
            else_=Or(Only(Ref("PContGuard"), "elif"), body("else")),
        )),

        PatternDef("PContPred", Or(
            BinOp(CMP_OPS, Expr("lhs", where=is_numeric), Expr("rhs", where=is_numeric), op_var="op"),
            BinOp("&&", Ref("PContPred"), Ref("PContPred"), op_var="op"),
            BinOp("||", Ref("PContPred"), Ref("PContPred"), op_var="op"),
        )),

        PatternDef("PReset", If(
            Expr("g"),
            then=Region("then", nested=BODY, require=[Ref("PResetCall")]),
        )),

        PatternDef("PResetCall", Stmt(Call(RESET_RX, callee_var="fn"))),

        PatternDef("PLoop", Loop(Expr("cond"), body("body"))),

        PatternDef("POtherIf", If(Expr("cond"), then=body("then"), else_=body("else"))),
    )


CONTROLLER_PATTERNS = controller_patterns()          # name-based (pattern unit tests, --fields pattern)
