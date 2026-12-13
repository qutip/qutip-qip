from collections.abc import Iterator

from qutip_qip.operations import (
    Bloq,
    Branch,
    ClassicalControlCheck,
    Condition,
    OpInstruction,
)

COMPARISON_SYMBOLS: dict[ClassicalControlCheck, str] = {
    ClassicalControlCheck.NEQ: "≠",
    ClassicalControlCheck.GT: ">",
    ClassicalControlCheck.LT: "<",
    ClassicalControlCheck.GTE: "≥",
    ClassicalControlCheck.LTE: "≤",
}


def instructions_with_classical_controls(
    bloq: Bloq, conditions: tuple[Condition, ...] = ()
) -> Iterator[tuple[OpInstruction, tuple[int, ...], tuple[int, ...], dict[int, str]]]:
    """
    Gives every op instruction of a Bloq in the order it was added, each
    with the marks that show the conditions it runs under.
    """
    for instruction in bloq.instructions:
        match instruction:
            case OpInstruction():
                yield instruction, *_classical_control_marks(conditions)

            case Branch(condition, then, else_):
                yield from instructions_with_classical_controls(
                    then, conditions + (condition,)
                )
                if else_ is not None:
                    yield from instructions_with_classical_controls(
                        else_, conditions + (condition.negated(),)
                    )


def _classical_control_marks(
    conditions: tuple[Condition, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], dict[int, str]]:
    """
    Gives the bits with a filled mark, the bits with an open mark, and the
    comparison symbols by the bit each is drawn under.

    The marks of a condition spell the number its bits are compared with,
    a filled mark for a 1 and an open mark for a 0. A comparison other than
    equality is also named, under the lowest bit of the condition.
    """
    filled, open_, comparisons = [], [], {}
    for condition in _merge_by_creg(conditions):
        bits, check, value = condition.creg, condition.check, condition.value

        # One bit that is not 1 has to be 0, which a mark alone can say.
        if check is ClassicalControlCheck.NEQ and len(bits) == 1:
            check, value = ClassicalControlCheck.EQ, 1 - value

        binary_digits = format(value, f"0{len(bits)}b")
        filled += [bit for bit, digit in zip(bits, binary_digits) if digit == "1"]
        open_ += [bit for bit, digit in zip(bits, binary_digits) if digit == "0"]
        if check in COMPARISON_SYMBOLS:
            comparisons[min(bits)] = COMPARISON_SYMBOLS[check]

    return tuple(filled), tuple(open_), comparisons


def _merge_by_creg(conditions: tuple[Condition, ...]) -> list[Condition]:
    """Merge the conditions that read the same classical bits."""
    groups: dict[tuple[int, ...], list[Condition]] = {}
    for condition in conditions:
        groups.setdefault(condition.creg, []).append(condition)
    return [_merge(group) for group in groups.values()]


def _merge(conditions: list[Condition]) -> Condition:
    """
    Merge nested conditions on the same classical bits into a single one.

    The innermost condition is returned when no single comparison is
    equivalent to all of them.
    """
    if len(conditions) == 1:
        return conditions[0]

    creg = conditions[0].creg
    maximum = 2 ** len(creg) - 1
    low, high, excluded = 0, maximum, set()
    for condition in conditions:
        value = condition.value
        match condition.check:
            case ClassicalControlCheck.EQ:
                low, high = max(low, value), min(high, value)
            case ClassicalControlCheck.GTE:
                low = max(low, value)
            case ClassicalControlCheck.GT:
                low = max(low, value + 1)
            case ClassicalControlCheck.LTE:
                high = min(high, value)
            case ClassicalControlCheck.LT:
                high = min(high, value - 1)
            case ClassicalControlCheck.NEQ:
                excluded.add(value)

    # An excluded value at either end only narrows the range.
    while low in excluded:
        low += 1
    while high in excluded:
        high -= 1
    excluded = {value for value in excluded if low < value < high}

    if low == high:
        return Condition(creg, ClassicalControlCheck.EQ, low)
    if (low, high) == (0, maximum) and len(excluded) == 1:
        return Condition(creg, ClassicalControlCheck.NEQ, excluded.pop())
    if low <= high and not excluded:
        if high == maximum:
            return Condition(creg, ClassicalControlCheck.GTE, low)
        if low == 0:
            return Condition(creg, ClassicalControlCheck.LTE, high)
    return conditions[-1]
