from itertools import pairwise

from qutip_qip.operations import Bloq, BloqBuilder, OpInstruction, remap_bloq
from qutip_qip.operations.gates import SWAP


def to_chain_structure(bloq: Bloq, setup: str = "linear") -> Bloq:
    """
    Resolve two-qubit gates on non-adjacent qubits into gates on adjacent
    qubits of a linear or circular spin chain, by adding swaps.

    Parameters
    ----------
    bloq : Bloq
        The Bloq to be resolved.
    setup : str
        The layout of the spin chain, either linear or circular.

    Returns
    -------
    Bloq
        The resolved Bloq, where every two-qubit gate acts on adjacent qubits.
    """
    builder = BloqBuilder(bloq.num_qreg, bloq.num_creg, bloq.qreg_dim)
    remap_bloq(
        bloq,
        builder,
        qreg_map=builder.qreg,
        creg_map=builder.creg,
        add_instruction=lambda instruction: _route(instruction, builder, setup),
        add_global_phase=builder.add_global_phase,
    )
    return builder.to_bloq()


def _route(instruction: OpInstruction, builder: BloqBuilder, setup: str) -> None:
    op, qreg = instruction.op, instruction.qreg
    if len(qreg) != 2:
        builder.add(op, qreg, instruction.creg, instruction.style)
        return

    path = _compute_swap_path(qreg[0], qreg[1], builder.num_qreg, setup)

    # Swap the two qubits towards each other until they are adjacent.
    # This is a meet in the middle swap.
    middle = len(path) // 2
    first_half, second_half = path[:middle], path[middle:]
    swaps = [*pairwise(first_half), *pairwise(reversed(second_half))]

    for swap in swaps:
        builder.add(SWAP, swap)

    builder.add(
        op, (first_half[-1], second_half[0]), instruction.creg, instruction.style
    )

    for swap in reversed(swaps):
        builder.add(SWAP, swap)


def _compute_swap_path(start: int, end: int, num_qreg: int, setup: str) -> list[int]:
    """Return the qubits from start to end qubits along the chain, both included."""
    step = 1
    if start > end:
        step = -1

    # Going around the ring the other way is shorter.
    if setup == "circular" and abs(end - start) > num_qreg // 2:
        step = -step

    path = [start]
    while path[-1] != end:
        path.append((path[-1] + step) % num_qreg)

    return path
