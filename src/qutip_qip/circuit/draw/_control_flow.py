from collections.abc import Iterator

from qutip_qip.operations import Bloq, Branch, OpInstruction


def instructions_with_classical_controls(
    bloq: Bloq, outer_controls: tuple[int, ...] = ()
) -> Iterator[tuple[OpInstruction, tuple[int, ...]]]:
    """
    Gives every op instruction of a Bloq in the order it was added.
    """
    for instruction in bloq.instructions:
        if isinstance(instruction, Branch):
            controls = outer_controls + instruction.condition.creg
            for body in (instruction.then, instruction.otherwise):
                if body is not None:
                    yield from instructions_with_classical_controls(body, controls)
        else:
            yield instruction, outer_controls
