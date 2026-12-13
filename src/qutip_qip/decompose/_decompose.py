import numpy as np

from qutip_qip.decompose.cnot_rotation import CNOT_ROTATION_DECOMPOSITION
from qutip_qip.operations import register_op
from qutip_qip.operations.gates import (
    RX,
    RY,
    RZ,
    CX,
    ISWAP,
    SQRTSWAP,
    SQRTISWAP,
    CZ,
    SWAP,
)

PI = np.pi

CZ_DECOMPOSITION = CNOT_ROTATION_DECOMPOSITION.scope()
ISWAP_DECOMPOSITION = CNOT_ROTATION_DECOMPOSITION.scope()
SQRTSWAP_DECOMPOSITION = CNOT_ROTATION_DECOMPOSITION.scope()
SQRTISWAP_DECOMPOSITION = CNOT_ROTATION_DECOMPOSITION.scope()


@register_op(CX, repository=CZ_DECOMPOSITION)
def _CX(op, bloq):
    ctrl, target = bloq.qreg

    bloq.add(RY(-PI / 2), target)
    bloq.add(CZ, (ctrl, target))
    bloq.add(RY(PI / 2), target)


@register_op(CX, repository=ISWAP_DECOMPOSITION)
def _CX(op, bloq):
    ctrl, target = bloq.qreg

    bloq.add_global_phase(PI / 4)
    bloq.add(ISWAP, (ctrl, target))
    bloq.add(RZ(-PI / 2), target)
    bloq.add(RY(-PI / 2), ctrl)
    bloq.add(RZ(PI / 2), ctrl)
    bloq.add(ISWAP, (ctrl, target))
    bloq.add(RY(-PI / 2), target)
    bloq.add(RZ(PI / 2), target)


@register_op(SWAP, repository=ISWAP_DECOMPOSITION)
def _SWAP(op, bloq):
    bloq.add_global_phase(PI / 4)
    bloq.add(ISWAP, (0, 1))
    bloq.add(RX(-PI / 2), 0)
    bloq.add(ISWAP, (0, 1))
    bloq.add(RX(-PI / 2), 1)
    bloq.add(ISWAP, (0, 1))
    bloq.add(RX(-PI / 2), 0)


@register_op(CX, repository=SQRTSWAP_DECOMPOSITION)
def _CX(op, bloq):
    ctrl, target = bloq.qreg

    bloq.add(RY(PI / 2), target)
    bloq.add(SQRTSWAP, (ctrl, target))
    bloq.add(RZ(PI), ctrl)
    bloq.add(SQRTSWAP, (ctrl, target))
    bloq.add(RZ(-PI / 2), target)
    bloq.add(RY(-PI / 2), target)
    bloq.add(RZ(-PI / 2), ctrl)


@register_op(CX, repository=SQRTISWAP_DECOMPOSITION)
def _CX(op, bloq):
    ctrl, target = bloq.qreg

    bloq.add_global_phase(7 / 4 * PI)
    bloq.add(RY(-PI / 2), ctrl)
    bloq.add(RX(PI / 2), ctrl)
    bloq.add(RX(-PI / 2), target)
    bloq.add(SQRTISWAP, (ctrl, target))
    bloq.add(RX(PI), ctrl)
    bloq.add(SQRTISWAP, (ctrl, target))
    bloq.add(RY(PI / 2), ctrl)
    bloq.add(RZ(PI), ctrl)
