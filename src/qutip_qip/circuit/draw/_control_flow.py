from collections.abc import Iterator

from qutip_qip.operations import Bloq, Branch, OpInstruction


def instructions_with_classical_controls(
    bloq: Bloq,
    filled_controls: tuple[int, ...] = (),
    open_controls: tuple[int, ...] = (),
) -> Iterator[tuple[OpInstruction, tuple[int, ...], tuple[int, ...]]]:
    """
    Gives every op instruction of a Bloq in the order it was added, each
    with the classical bits that decide whether it runs.

    The bits come in two groups, by how their mark is drawn. A bit gets a
    filled mark when the instruction is in the if_test body of the branch
    that reads the bit, and an open mark when it is in the otherwise body.
    """
    for instruction in bloq.instructions:
        if isinstance(instruction, Branch):
            bits = instruction.condition.creg
            yield from instructions_with_classical_controls(
                instruction.then, filled_controls + bits, open_controls
            )
            if instruction.otherwise is not None:
                yield from instructions_with_classical_controls(
                    instruction.otherwise, filled_controls, open_controls + bits
                )
        else:
            yield instruction, filled_controls, open_controls
