import operator
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum


class ClassicalControlCheck(StrEnum):
    EQ = "EQ"
    NEQ = "NEQ"
    GT = "GT"
    LT = "LT"
    GTE = "GTE"
    LTE = "LTE"


_COMPARISONS: dict[ClassicalControlCheck, Callable[[int, int], bool]] = {
    ClassicalControlCheck.EQ: operator.eq,
    ClassicalControlCheck.NEQ: operator.ne,
    ClassicalControlCheck.LT: operator.lt,
    ClassicalControlCheck.LTE: operator.le,
    ClassicalControlCheck.GT: operator.gt,
    ClassicalControlCheck.GTE: operator.ge,
}

_OPPOSITE_CHECKS: dict[ClassicalControlCheck, ClassicalControlCheck] = {
    ClassicalControlCheck.EQ: ClassicalControlCheck.NEQ,
    ClassicalControlCheck.NEQ: ClassicalControlCheck.EQ,
    ClassicalControlCheck.LT: ClassicalControlCheck.GTE,
    ClassicalControlCheck.GTE: ClassicalControlCheck.LT,
    ClassicalControlCheck.GT: ClassicalControlCheck.LTE,
    ClassicalControlCheck.LTE: ClassicalControlCheck.GT,
}


@dataclass(frozen=True, slots=True)
class Condition:
    """
    A comparison between some classical bits and a number.

    The bits in creg are read as one integer, first bit most significant.
    For example Condition((0, 1), ClassicalControlCheck.EQ, 2) holds when
    bit 0 is 1 and bit 1 is 0.
    """

    creg: tuple[int, ...]
    check: ClassicalControlCheck
    value: int

    def holds(self, cbits: tuple[int, ...]) -> bool:
        """Whether the classical bits satisfy the condition right now."""
        reading = 0
        for bit in self.creg:
            reading = 2 * reading + cbits[bit]
        return _COMPARISONS[self.check](reading, self.value)

    def negated(self) -> "Condition":
        """Negate the condition"""
        return replace(self, check=_OPPOSITE_CHECKS[self.check])
