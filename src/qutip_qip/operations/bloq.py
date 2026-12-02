import math
from collections import defaultdict
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Self

from qutip_qip.operations.conditional import ClassicalControlCheck, Condition
from qutip_qip.operations.op import Op, OpInstruction
from qutip_qip.typing import Int
from qutip_qip.utils import check_limit

# What a Bloq holds: an op placed on wires, or a branch between two Bloqs.
type BloqInstruction = OpInstruction | Branch


@dataclass(frozen=True, slots=True)
class Bloq:
    qreg_dim: tuple[Int, ...] = ()
    aux_qreg_dim: tuple[Int, ...] = ()

    @property
    def num_qreg(self: Self) -> int:
        return len(self.qreg_dim)

    @property
    def num_aux_qreg(self: Self) -> int:
        return len(self.aux_qreg_dim)

    num_creg: Int = 0
    num_aux_creg: Int = 0
    global_phase: float = 0.0
    instructions: tuple[BloqInstruction, ...] = ()

    @property
    def is_unitary(self: Self) -> bool:
        """Whether every instruction applies a unitary op."""
        return all(
            isinstance(instruction, OpInstruction) and instruction.op.is_unitary
            for instruction in self.instructions
        )

    # Op and Bloq are kept separate and qreg_dim, qreg_count, creg_count etc. have been copied here.
    # The only linking between them happens via the BloqRepository.


@dataclass(frozen=True, slots=True)
class Branch:
    """
    Runs one Bloq when the condition holds, and if given another when it does not.
    """

    condition: Condition
    then: Bloq
    else_: Bloq | None = None


class BloqBuilder:
    __slots__ = (
        "_qreg_dim",
        "_aux_qreg_dim",
        "_num_creg",
        "_num_aux_creg",
        "_clean_aux_qreg",
        "_global_phase",
        "_op_instructions",
    )

    # Note: We don't require an ancilla like clean mechanism for aux_creg because
    # classical registers can be overwritten in measurement. So a creg is reusable
    # as soon as its bloq ends.

    def __init__(
        self: Self, num_qreg: int, num_creg: int = 0, qreg_dim: tuple[int, ...] = ()
    ) -> None:
        if num_qreg < 0:
            raise ValueError("num_qreg must be greater than or equal to 0.")

        if num_creg < 0:
            raise ValueError("num_creg must be greater than or equal to 0.")

        if len(qreg_dim) and len(qreg_dim) != num_qreg:
            raise ValueError(
                f"Length of qreg_dim={qreg_dim} must be equal to num_qreg={num_qreg}"
            )

        self._qreg_dim: tuple[int, ...] = qreg_dim
        if len(self._qreg_dim) == 0:
            self._qreg_dim = (2,) * num_qreg

        self._aux_qreg_dim: list[int] = []
        self._num_creg: int = num_creg
        self._num_aux_creg: int = 0
        self._clean_aux_qreg: defaultdict[int, list[int]] = defaultdict(list)
        self._global_phase: float = 0.0
        self._op_instructions: list[BloqInstruction] = []

    @property
    def qreg_dim(self: Self) -> tuple[int, ...]:
        return self._qreg_dim

    @property
    def num_qreg(self: Self) -> int:
        return len(self._qreg_dim)

    @property
    def num_aux_qreg(self: Self) -> int:
        return len(self._aux_qreg_dim)

    @property
    def num_creg(self: Self) -> int:
        return self._num_creg

    @property
    def num_aux_creg(self: Self) -> int:
        return self._num_aux_creg

    @property
    def instructions(self: Self) -> tuple[BloqInstruction, ...]:
        return tuple(self._op_instructions)

    @property
    def global_phase(self: Self) -> float:
        return self._global_phase

    def add_global_phase(self: Self, phase: float) -> None:
        self._global_phase += phase
        self._global_phase %= 2 * math.pi

    def add_aux_qreg(self: Self, count: Int = 1, dim: Int = 2) -> tuple[int, ...]:
        if not (isinstance(count, Int) and count > 0):
            raise TypeError(f"count must be of type int, got {count}")

        if not (isinstance(dim, Int) and dim > 0):
            raise TypeError(f"dim must be of type int, got {dim}")

        clean = self._clean_aux_qreg[dim]
        return tuple(
            clean.pop() if clean else self._new_aux_qreg(dim) for _ in range(count)
        )

    def _new_aux_qreg(self: Self, dim: Int) -> int:
        self._aux_qreg_dim.append(dim)
        return self.aux_qreg[-1]

    def release_aux_qreg(self: Self, qreg: tuple[Int, ...]) -> None:
        for q in qreg:
            self._clean_aux_qreg[self._aux_qreg_dim[q - self.num_qreg]].append(q)

    def add_aux_creg(self: Self, count: Int = 1) -> tuple[int, ...]:
        if not (isinstance(count, Int) and count > 0):
            raise TypeError(f"count must be of type int, got {count}")

        start = self.num_creg + self.num_aux_creg
        self._num_aux_creg += count
        return tuple(range(start, start + count))

    @property
    def qreg(self: Self) -> tuple[int, ...]:
        return tuple(range(self.num_qreg))

    @property
    def creg(self: Self) -> tuple[int, ...]:
        return tuple(range(self.num_creg))

    @property
    def aux_qreg(self: Self) -> tuple[int, ...]:
        return tuple(range(self.num_qreg, self.num_qreg + self.num_aux_qreg))

    @property
    def aux_creg(self: Self) -> tuple[int, ...]:
        return tuple(range(self.num_creg, self.num_creg + self.num_aux_creg))

    def add(
        self: Self,
        op: Op,
        qreg: tuple[Int, ...] = (),
        creg: tuple[Int, ...] = (),
        style: dict = None,
    ) -> None:
        # Type checking is handled internally within OpInstruction
        # We just check each element of qreg, creg are within the limit
        if isinstance(qreg, Int):
            qreg = [qreg]
        if isinstance(creg, Int):
            creg = [creg]

        check_limit("qreg", qreg, 0, self.num_qreg + self.num_aux_qreg - 1)
        check_limit("creg", creg, 0, self.num_creg + self.num_aux_creg - 1)

        self._op_instructions.append(
            OpInstruction(op=op, qreg=tuple(qreg), creg=tuple(creg), style=style)
        )

    @contextmanager
    def if_(
        self: Self,
        creg: Int | tuple[Int, ...],
        value: Int,
        check: ClassicalControlCheck = ClassicalControlCheck.EQ,
    ) -> Generator[None, None, None]:
        if isinstance(creg, Int):
            creg = [creg]

        check_limit("creg", creg, 0, self.num_creg + self.num_aux_creg - 1)
        check_limit("value", [value], 0, 2 ** len(creg) - 1)
        condition = Condition(tuple(creg), ClassicalControlCheck(check), value)

        with self._branched_instructions():
            yield
            branch_bloq = self.to_bloq()

        self._op_instructions.append(Branch(condition, branch_bloq))

    @contextmanager
    def else_(self: Self) -> Generator[None, None, None]:
        branch = self._op_instructions[-1] if self._op_instructions else None
        if not isinstance(branch, Branch) or branch.else_ is not None:
            raise ValueError("else_ must come directly after an if_ block.")

        with self._branched_instructions():
            yield
            branch_bloq = self.to_bloq()

        self._op_instructions[-1] = replace(branch, else_=branch_bloq)

    @contextmanager
    def _branched_instructions(self: Self) -> Generator[None, None, None]:
        # We maintain a copy of our existing instructions, bloq phase and later restore it.
        # This way we don't have to maintain a new copy of BloqBuilder and initialize the new copy.
        # Also not to mention handling auxiliary qreg, creg
        outer_instructions, outer_phase = self._op_instructions, self._global_phase
        self._op_instructions, self._global_phase = [], 0.0
        try:
            yield
        finally:
            self._op_instructions, self._global_phase = outer_instructions, outer_phase

    def to_bloq(self: Self) -> Bloq:
        return Bloq(
            qreg_dim=self._qreg_dim,
            aux_qreg_dim=tuple(self._aux_qreg_dim),
            num_creg=self.num_creg,
            num_aux_creg=self.num_aux_creg,
            global_phase=self.global_phase,
            instructions=tuple(self._op_instructions),
        )

    @classmethod
    def from_bloq(cls, bloq: Bloq) -> "BloqBuilder":
        """
        Opposite of to_bloq, it adds all the instructions in the Bloq to a BloqBuilder and returns it.
        """
        builder = cls(
            num_qreg=bloq.num_qreg, num_creg=bloq.num_creg, qreg_dim=bloq.qreg_dim
        )
        builder._aux_qreg_dim = list(bloq.aux_qreg_dim)
        builder._num_aux_creg = bloq.num_aux_creg
        builder._global_phase = bloq.global_phase
        builder._op_instructions = list(bloq.instructions)
        return builder
