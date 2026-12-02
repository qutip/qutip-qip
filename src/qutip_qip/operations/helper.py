from collections.abc import Callable
from dataclasses import replace
from typing import ClassVar, Self

from qutip import Qobj

from qutip_qip.operations.bloq_repository import register_op
from qutip_qip.operations.bloq import Bloq, BloqBuilder, Branch
from qutip_qip.operations.inverse import Inverse
from qutip_qip.operations.op import OpInstruction
from qutip_qip.operations.unitary import (
    Modifier,
    Unitary,
    UnitaryFamily,
    get_unitary_class,
)
from qutip_qip.typing import Int


def modify_bloq(
    bloq: Bloq,
    builder: BloqBuilder,
    qreg_map: tuple[int, ...],
    creg_map: tuple[int, ...],
    add_instruction: Callable[[OpInstruction], None],
    add_global_phase: Callable[[float], None],
) -> None:
    """
    Builds a Bloq again on a builder, keeping its branches.

    Example in decompose, so for a Bloq like this.
    H
    Branch(c0 == 1)
        TOFFOLI
        Branch(c1 == 1)
        X

    <whatever H becomes>
    Branch(c0 == 1)
        <whatever TOFFOLI becomes>
        Branch(c1 == 1)
            <whatever X becomes>

    add_instruction acts on the OpInstruction and add_global_phase on global_phase of Bloq.
    """

    add_global_phase(bloq.global_phase)
    func_args = (builder, qreg_map, creg_map, add_instruction, add_global_phase)

    for instruction in bloq.instructions:
        match instruction:
            case OpInstruction():
                qreg = tuple(qreg_map[qubit] for qubit in instruction.qreg)
                creg = tuple(creg_map[bit] for bit in instruction.creg)
                add_instruction(replace(instruction, qreg=qreg, creg=creg))

            case Branch(condition, then, otherwise):
                creg = tuple(creg_map[bit] for bit in condition.creg)
                with builder.if_test(creg, condition.value, condition.check):
                    modify_bloq(then, *func_args)

                if otherwise is not None:
                    with builder.otherwise():
                        modify_bloq(otherwise, *func_args)


class Power(Modifier):
    _settings = ("exponent",)
    exponent: ClassVar[int]

    @classmethod
    def _apply_modifier(cls, op: UnitaryFamily, exponent: int) -> Self | type[Self]:
        family = get_unitary_class(op)
        if isinstance(exponent, bool) or not isinstance(exponent, Int) or exponent < 0:
            raise ValueError(
                f"Power: exponent must be an integer >= 0, got {exponent!r}."
            )
        return cls._make_modifier(
            op, f"{family.__name__}^{exponent}", exponent=exponent
        )

    @property
    def name(self) -> str:
        return f"{self.target.name}^{self.exponent}"

    @property
    def latex_str(self) -> str:
        return rf"{{{self.target.latex_str}}}^{{{self.exponent}}}"

    def compute_qobj(self, dtype: str = "dense") -> Qobj:
        return self.target.get_qobj(dtype) ** self.exponent

    def inverse(self) -> Unitary:
        """
        The inverse of a power keeps the same exponent and inverts only the
        target. For example, the inverse of Power(T, 3) is Power(Tdag, 3).
        """
        return Power(Inverse(self.target), self.exponent)

    def __repr__(self) -> str:
        return f"{self.target!r}^{self.exponent}"


@register_op(Power)
def _power(p, bloq):
    for _ in range(p.exponent):
        bloq.add(p.target, tuple(range(p.num_qreg)))


# Add SELECT
