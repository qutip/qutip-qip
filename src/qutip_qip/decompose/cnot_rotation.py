"""
Decompose gates in CNOT + 1 qubit Rotation (RX, RY, RZ)
We only 2 rotation gates, the third one can be decomposed in terms of other two.
"""

import numpy as np

from qutip_qip.operations import DEFAULT_REPOSITORY, register_op
from qutip_qip.operations.gates import (
    X,
    Y,
    Z,
    S,
    Sdag,
    T,
    Tdag,
    SQRTXdag,
    R,
    QASMU,
    H,
    PHASE,
    RX,
    RY,
    RZ,
    CX,
    MS,
    RZX,
    ISWAP,
    ISWAPdag,
    SQRTSWAP,
    SQRTSWAPdag,
    SQRTISWAP,
    SQRTISWAPdag,
    SQRTX,
    CRX,
    CRY,
    CRZ,
    SWAP,
    FREDKIN,
    TOFFOLI,
    BERKELEY,
    BERKELEYdag,
    SWAPALPHA,
)

PI = np.pi

CNOT_ROTATION_DECOMPOSITION = DEFAULT_REPOSITORY.scope()


# Single qubit
@register_op(X, repository=CNOT_ROTATION_DECOMPOSITION)
def _X(op, bloq):
    bloq.add_global_phase(PI / 2)
    bloq.add(RX(PI), 0)


@register_op(Y, repository=CNOT_ROTATION_DECOMPOSITION)
def _Y(op, bloq):
    bloq.add_global_phase(PI / 2)
    bloq.add(RY(PI), 0)


@register_op(Z, repository=CNOT_ROTATION_DECOMPOSITION)
def _Z(op, bloq):
    bloq.add_global_phase(PI / 2)
    bloq.add(RZ(PI), 0)


@register_op(H, repository=CNOT_ROTATION_DECOMPOSITION)
def _H(op, bloq):
    bloq.add_global_phase(PI / 2)
    bloq.add(RY(PI / 2), 0)
    bloq.add(RX(PI), 0)


@register_op(S, repository=CNOT_ROTATION_DECOMPOSITION)
def _S(op, bloq):
    bloq.add_global_phase(PI / 4)
    bloq.add(RZ(PI / 2), 0)


@register_op(Sdag, repository=CNOT_ROTATION_DECOMPOSITION)
def _Sdag(op, bloq):
    bloq.add_global_phase(-PI / 4)
    bloq.add(RZ(-PI / 2), 0)


@register_op(T, repository=CNOT_ROTATION_DECOMPOSITION)
def _T(op, bloq):
    bloq.add_global_phase(PI / 8)
    bloq.add(RZ(PI / 4), 0)


@register_op(Tdag, repository=CNOT_ROTATION_DECOMPOSITION)
def _Tdag(op, bloq):
    bloq.add_global_phase(-PI / 8)
    bloq.add(RZ(-PI / 4), 0)


@register_op(SQRTX, repository=CNOT_ROTATION_DECOMPOSITION)
def _SQRTNOT(op, bloq):
    bloq.add_global_phase(PI / 4)
    bloq.add(RX(PI / 2), 0)


@register_op(SQRTXdag, repository=CNOT_ROTATION_DECOMPOSITION)
def _SQRTXdag(op, bloq):
    bloq.add_global_phase(-PI / 4)
    bloq.add(RX(-PI / 2), 0)


@register_op(R, repository=CNOT_ROTATION_DECOMPOSITION)
def _R(op, bloq):
    bloq.add(RZ(-op.phi), 0)
    bloq.add(RX(op.theta), 0)
    bloq.add(RZ(op.phi), 0)


@register_op(QASMU, repository=CNOT_ROTATION_DECOMPOSITION)
def _QASMU(op, bloq):
    bloq.add(RZ(op.gamma), 0)
    bloq.add(RY(op.theta), 0)
    bloq.add(RZ(op.phi), 0)


@register_op(PHASE, repository=CNOT_ROTATION_DECOMPOSITION)
def _PHASE(op, bloq):
    bloq.add_global_phase(op.theta / 2)
    bloq.add(RZ(op.theta), 0)


@register_op(RX, repository=CNOT_ROTATION_DECOMPOSITION)
def _RX(op, bloq):
    bloq.add(RY(-PI / 2), 0)
    bloq.add(RZ(op.theta), 0)
    bloq.add(RY(PI / 2), 0)


@register_op(RY, repository=CNOT_ROTATION_DECOMPOSITION)
def _RY(op, bloq):
    bloq.add(RZ(-PI / 2), 0)
    bloq.add(RX(op.theta), 0)
    bloq.add(RZ(PI / 2), 0)


@register_op(RZ, repository=CNOT_ROTATION_DECOMPOSITION)
def _RZ(op, bloq):
    bloq.add(RX(-PI / 2), 0)
    bloq.add(RY(op.theta), 0)
    bloq.add(RX(PI / 2), 0)


# Two qubit-gates
@register_op(CRX, repository=CNOT_ROTATION_DECOMPOSITION)
def _CRX(op, bloq):
    bloq.add(RY(-PI / 2), 1)
    bloq.add(CRZ(op.theta), (0, 1))
    bloq.add(RY(PI / 2), 1)


@register_op(CRY, repository=CNOT_ROTATION_DECOMPOSITION)
def _CRY(op, bloq):
    bloq.add(RY(op.theta / 2), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RY(-op.theta / 2), 1)
    bloq.add(CX, (0, 1))


@register_op(CRZ, repository=CNOT_ROTATION_DECOMPOSITION)
def _CRZ(op, bloq):
    bloq.add(RZ(op.theta / 2), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RZ(-op.theta / 2), 1)
    bloq.add(CX, (0, 1))


@register_op(SWAP, repository=CNOT_ROTATION_DECOMPOSITION)
def _SWAP(op, bloq):
    bloq.add(CX, (0, 1))
    bloq.add(CX, (1, 0))
    bloq.add(CX, (0, 1))


@register_op(ISWAP, repository=CNOT_ROTATION_DECOMPOSITION)
def _ISWAP(op, bloq):
    bloq.add(RX(PI / 2), 0)
    bloq.add(RX(PI / 2), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RX(-PI / 2), 0)
    bloq.add(RZ(-PI / 2), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RX(-PI / 2), 0)
    bloq.add(RX(-PI / 2), 1)


@register_op(ISWAPdag, repository=CNOT_ROTATION_DECOMPOSITION)
def _ISWAPdag(op, bloq):
    bloq.add(RX(PI / 2), 0)
    bloq.add(RX(PI / 2), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RX(PI / 2), 0)
    bloq.add(RZ(PI / 2), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RX(-PI / 2), 0)
    bloq.add(RX(-PI / 2), 1)


@register_op(MS, repository=CNOT_ROTATION_DECOMPOSITION)
def _MS(op, bloq):
    bloq.add(RZ(-op.phi), 0)
    bloq.add(RZ(-op.phi), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RX(op.theta), 0)
    bloq.add(CX, (0, 1))
    bloq.add(RZ(op.phi), 0)
    bloq.add(RZ(op.phi), 1)


@register_op(RZX, repository=CNOT_ROTATION_DECOMPOSITION)
def _RZX(op, bloq):
    bloq.add(RY(-PI / 2), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RZ(op.theta), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RY(PI / 2), 1)


@register_op(SWAPALPHA, repository=CNOT_ROTATION_DECOMPOSITION)
def _SWAPALPHA(op, bloq):
    theta = PI / 2 * (1 + op.alpha)

    bloq.add_global_phase(theta / 2)
    bloq.add(RZ(-PI / 2), 1)
    bloq.add(CX, (1, 0))
    bloq.add(RZ(theta), 0)
    bloq.add(RY(-theta), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RY(theta), 1)
    bloq.add(CX, (1, 0))
    bloq.add(RZ(PI / 2), 0)


@register_op(SQRTSWAP, repository=CNOT_ROTATION_DECOMPOSITION)
def _SQRTSWAP(op, bloq):
    bloq.add(SWAPALPHA(0.5), (0, 1))


@register_op(SQRTSWAPdag, repository=CNOT_ROTATION_DECOMPOSITION)
def _SQRTSWAPdag(op, bloq):
    bloq.add(SWAPALPHA(-0.5), (0, 1))


@register_op(SQRTISWAP, repository=CNOT_ROTATION_DECOMPOSITION)
def _SQRTISWAP(op, bloq):
    bloq.add(RX(PI / 2), 0)
    bloq.add(RX(PI / 2), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RX(-PI / 4), 0)
    bloq.add(RZ(-PI / 4), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RX(-PI / 2), 0)
    bloq.add(RX(-PI / 2), 1)


@register_op(SQRTISWAPdag, repository=CNOT_ROTATION_DECOMPOSITION)
def _SQRTISWAPdag(op, bloq):
    bloq.add(RX(PI / 2), 0)
    bloq.add(RX(PI / 2), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RX(PI / 4), 0)
    bloq.add(RZ(PI / 4), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RX(-PI / 2), 0)
    bloq.add(RX(-PI / 2), 1)


@register_op(BERKELEY, repository=CNOT_ROTATION_DECOMPOSITION)
def _BERKELEY(op, bloq):
    bloq.add(RX(PI / 2), 0)
    bloq.add(RX(PI / 2), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RX(-PI / 2), 0)
    bloq.add(RZ(-PI / 4), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RX(-PI / 2), 0)
    bloq.add(RX(-PI / 2), 1)


@register_op(BERKELEYdag, repository=CNOT_ROTATION_DECOMPOSITION)
def _BERKELEYdag(op, bloq):
    bloq.add(RX(PI / 2), 0)
    bloq.add(RX(PI / 2), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RX(PI / 2), 0)
    bloq.add(RZ(PI / 4), 1)
    bloq.add(CX, (0, 1))
    bloq.add(RX(-PI / 2), 0)
    bloq.add(RX(-PI / 2), 1)


# Three qubit gates
@register_op(FREDKIN, repository=CNOT_ROTATION_DECOMPOSITION)
def _FREDKIN(op, bloq):
    ctrl, *target = bloq.qreg  # 1 control and 2 target

    bloq.add_global_phase(PI / 8)
    bloq.add(CX, (target[1], target[0]))
    bloq.add(RZ(PI), target[1])
    bloq.add(RX(PI / 2), target[1])
    bloq.add(RZ(-PI / 2), target[1])
    bloq.add(RX(PI / 2), target[1])
    bloq.add(RZ(PI), target[1])
    bloq.add(CX, target)
    bloq.add(RZ(-PI / 4), target[1])
    bloq.add(CX, (ctrl, target[1]))
    bloq.add(RZ(PI / 4), target[1])
    bloq.add(CX, target)
    bloq.add(RZ(PI / 4), target[0])
    bloq.add(RZ(-PI / 4), target[1])
    bloq.add(CX, (ctrl, target[0]))
    bloq.add(CX, (ctrl, target[1]))
    bloq.add(RZ(PI / 4), ctrl)
    bloq.add(RZ(-PI / 4), target[0])
    bloq.add(CX, (ctrl, target[0]))
    bloq.add(RZ(-3 * PI / 4), target[1])
    bloq.add(RX(PI / 2), target[1])
    bloq.add(RZ(-PI / 2), target[1])
    bloq.add(RX(PI / 2), target[1])
    bloq.add(RZ(PI), target[1])
    bloq.add(CX, (target[1], target[0]))


@register_op(TOFFOLI, repository=CNOT_ROTATION_DECOMPOSITION)
def _TOFFOLI(op, bloq):
    *ctrls, target = bloq.qreg

    bloq.add_global_phase(9 * PI / 8)
    bloq.add(RZ(PI / 4), ctrls[0])
    bloq.add(CX, ctrls)
    bloq.add(RZ(-PI / 4), ctrls[1])
    bloq.add(CX, ctrls)
    bloq.add(RY(PI / 2), target)
    bloq.add(RX(PI), target)
    bloq.add(RZ(PI / 4), ctrls[1])
    bloq.add(RZ(PI / 4), target)
    bloq.add(CX, (ctrls[0], target))
    bloq.add(RZ(-PI / 4), target)
    bloq.add(CX, (ctrls[1], target))
    bloq.add(RZ(PI / 4), target)
    bloq.add(CX, (ctrls[0], target))
    bloq.add(RZ(-PI / 4), target)
    bloq.add(CX, (ctrls[1], target))
    bloq.add(RY(PI / 2), target)
    bloq.add(RX(PI), target)
