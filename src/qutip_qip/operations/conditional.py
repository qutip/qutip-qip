import operator
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from qutip_qip.operations.op import Op


class ClassicalControlCheck(StrEnum):
    EQ = "EQ"
    NEQ = "NEQ"
    GT = "GT"
    LT = "LT"
    GTE = "GTE"  # This can be subimplemented using GT - 1
    LTE = "LTE"


_COMPARISONS: dict[ClassicalControlCheck, Callable[[int, int], bool]] = {
    ClassicalControlCheck.EQ: operator.eq,
    ClassicalControlCheck.NEQ: operator.ne,
    ClassicalControlCheck.LT: operator.lt,
    ClassicalControlCheck.LTE: operator.le,
    ClassicalControlCheck.GT: operator.gt,
    ClassicalControlCheck.GTE: operator.ge,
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


class Label(Op):
    """A static marker in the instruction list."""

    num_qreg = 0
    uuid: str


class Conditional(Op):
    """Classical conditional control flow statements"""

    num_qreg = 0
    num_creg = 1
    label: Label


# TODO: Implement this in future using NOT + Cbnz
# So we won't require 3 classes, only one
class Cbz(Conditional):
    "Conditional branch on zero"


class Cbnz(Conditional):
    "Conditional branch on non-zero i.e. 1."
