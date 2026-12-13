import pytest
import numpy as np
from unittest.mock import patch
from qutip_qip.circuit import QubitCircuit
from qutip_qip.circuit.draw import TextRenderer
from qutip_qip.operations import Controlled
from qutip_qip.operations.gates import (
    IDENTITY,
    X,
    H,
    CX,
    CRX,
    CPHASE,
    SWAP,
    ISWAP,
    TOFFOLI,
    FREDKIN,
    BERKELEY,
)
from qutip_qip.operations.measurement import Mz


@pytest.fixture
def qc1():
    qc = QubitCircuit(4)
    qc.add_gate(ISWAP, targets=[2, 3])
    qc.add_gate(CRX(np.pi / 2), targets=[0], controls=[1])
    qc.add_gate(SWAP, targets=[0, 3])
    qc.add_gate(BERKELEY, targets=[0, 3])
    qc.add_gate(FREDKIN, controls=[3], targets=[1, 2])
    qc.add_gate(TOFFOLI, controls=[0, 2], targets=[1])
    qc.add_gate(CX, controls=[0], targets=[1])
    qc.add_gate(CRX(0.5), controls=[2], targets=[3])
    qc.add_gate(SWAP, targets=[0, 3])
    return qc


def test_layout_qc1(qc1):
    tr = TextRenderer(qc1)
    tr.layout()
    assert tr._render_strs == {
        "top_frame": [
            "        ┌──┴──┐     │   │          │                    │          │      │    ",
            "                    │   │          │  │         │  ┌────┴────┐  ┌────┐    │    ",
            "        │       │   │   │          │  ┌────┴────┐                  │      │    ",
            "        ┌───────┐       ┌──────────┐                            ┌─────┐        ",
        ],
        "mid_frame": [
            " q0 :───┤ CRX ├─────╳───┤ BERKELEY ├────────────────────█──────────█──────╳────",
            " q1 :──────█────────│── │          │ ─┤ FREDKIN ├──┤ TOFFOLI ├──┤ CX ├────│────",
            " q2 :───┤ ISWAP ├───│── │          │ ─┤         ├───────█──────────█──────│────",
            " q3 :───┤       ├───╳───┤          ├───────█────────────────────┤ CRX ├───╳────",
        ],
        "bot_frame": [
            "        └─────┘         └──────────┘                                           ",
            "           │        │   │          │  └─────────┘  └────┬────┘  └──┬─┘    │    ",
            "        └───────┘   │   │          │  │         │       │                 │    ",
            "        │       │   │   │          │       │                    └──┬──┘   │    ",
        ],
    }


@pytest.fixture
def qc2():
    qc = QubitCircuit(4, num_cbits=2)
    qc.add_gate(H, targets=[0])
    qc.add_gate(H, targets=[0])
    qc.add_gate(CX, controls=[1], targets=[0])
    qc.add_gate(X, targets=[2])
    qc.add_gate(CX, controls=[0], targets=[1])
    qc.add_gate(SWAP, targets=[0, 3])
    qc.add_gate(BERKELEY, targets=[0, 3])
    qc.add_gate(FREDKIN, controls=[3], targets=[1, 2])
    qc.add_gate(CX, controls=[0], targets=[1])
    qc.add_gate(CRX(0.5), controls=[0], targets=[1])
    qc.add_gate(SWAP, targets=[0, 3])
    qc.add_gate(SWAP, targets=[0, 3])
    qc.add_measurement(Mz, targets=[0], classical_store=0)
    qc.add_measurement(Mz, targets=[1], classical_store=1)
    return qc


def test_layout_qc2(qc2):
    tr = TextRenderer(qc2)
    tr.layout()
    assert tr._render_strs == {
        "top_frame": [
            "        ┌───┐  ┌───┐  ┌──┴─┐     │     │   │          │                  │       │      │    │   ┌───┐    ║     ",
            "                              ┌────┐   │   │          │  │         │  ┌────┐  ┌─────┐   │    │          ┌───┐   ",
            "        ┌───┐                          │   │          │  ┌────┴────┐                    │    │                  ",
            "                                           ┌──────────┐                                                         ",
            "                                                                                                   ║            ",
            "                                                                                                   ║      ║     ",
        ],
        "mid_frame": [
            " q0 :───┤ H ├──┤ H ├──┤ CX ├─────█─────╳───┤ BERKELEY ├──────────────────█───────█──────╳────╳───┤ M ├────║─────",
            " q1 :────────────────────█────┤ CX ├───│── │          │ ─┤ FREDKIN ├──┤ CX ├──┤ CRX ├───│────│──────────┤ M ├───",
            " q2 :───┤ X ├──────────────────────────│── │          │ ─┤         ├────────────────────│────│──────────────────",
            " q3 :──────────────────────────────────╳───┤          ├───────█─────────────────────────╳────╳──────────────────",
            " c0 :══════════════════════════════════════════════════════════════════════════════════════════════╩════════════",
            " c1 :══════════════════════════════════════════════════════════════════════════════════════════════║══════╩═════",
        ],
        "bot_frame": [
            "        └───┘  └───┘  └────┘               └──────────┘                                          └─╥─┘    ║     ",
            "                         │    └──┬─┘   │   │          │  └─────────┘  └──┬─┘  └──┬──┘   │    │          └─╥─┘   ",
            "        └───┘                          │   │          │  │         │                    │    │                  ",
            "                                       │   │          │       │                         │    │                  ",
            "                                                                                                                ",
            "                                                                                                   ║            ",
        ],
    }


def test_layout_qc3(qc3):
    tr = TextRenderer(qc3)
    tr.layout()
    assert tr._render_strs == {
        "top_frame": [
            "        ┌───┐  ┌──┴─┐     │     │   │          │                  │       │     ┌───┐   │        │                                ║     ",
            "                       ┌────┐   │   │          │  │         │  ┌────┐  ┌─────┐          │        │                   │       │  ┌───┐   ",
            "        ┌───┐                   │   │          │  ┌────┴────┐                           │   ┌─────────┐       │      │       │          ",
            "                                    ┌──────────┐                                                         ┌────────┐  ┌───────┐          ",
            "                                                                                  ║                                                     ",
            "                                                                                  ║                                               ║     ",
        ],
        "mid_frame": [
            " q0 :───┤ H ├──┤ CX ├─────█─────╳───┤ BERKELEY ├──────────────────█───────█─────┤ M ├───╳────────█────────────────────────────────║─────",
            " q1 :─────────────█────┤ CX ├───│── │          │ ─┤ FREDKIN ├──┤ CX ├──┤ CRX ├──────────│────────█───────────────────┤ ISWAP ├──┤ M ├───",
            " q2 :───┤ X ├───────────────────│── │          │ ─┤         ├───────────────────────────│───┤ TOFFOLI ├───────█───── │       │ ─────────",
            " q3 :───────────────────────────╳───┤          ├───────█────────────────────────────────╳────────────────┤ CPHASE ├──┤       ├──────────",
            " c0 :═════════════════════════════════════════════════════════════════════════════╩═════════════════════════════════════════════════════",
            " c1 :═════════════════════════════════════════════════════════════════════════════║═══════════════════════════════════════════════╩═════",
        ],
        "bot_frame": [
            "        └───┘  └────┘               └──────────┘                                └─╥─┘                                             ║     ",
            "                  │    └──┬─┘   │   │          │  └─────────┘  └──┬─┘  └──┬──┘          │        │                   └───────┘  └─╥─┘   ",
            "        └───┘                   │   │          │  │         │                           │   └────┬────┘              │       │          ",
            "                                │   │          │       │                                │                └────┬───┘  │       │          ",
            "                                                                                                                                        ",
            "                                                                                  ║                                                     ",
        ],
    }


@pytest.fixture
def qc3():
    qc = QubitCircuit(4, num_cbits=2)
    qc.add_gate(H, targets=[0])
    qc.add_gate(CX, controls=[1], targets=[0])
    qc.add_gate(X, targets=[2])
    qc.add_gate(CX, controls=[0], targets=[1])
    qc.add_gate(SWAP, targets=[0, 3])
    qc.add_gate(BERKELEY, targets=[0, 3])
    qc.add_gate(FREDKIN, controls=[3], targets=[1, 2])
    qc.add_gate(CX, controls=[0], targets=[1])
    qc.add_gate(CRX(0.5), controls=[0], targets=[1])
    qc.add_measurement(Mz, targets=[0], classical_store=0)
    qc.add_gate(SWAP, targets=[0, 3])
    qc.add_gate(TOFFOLI, controls=[0, 1], targets=[2])
    qc.add_gate(CPHASE(0.75), controls=[2], targets=[3])
    qc.add_gate(ISWAP, targets=[1, 3])
    qc.add_measurement(Mz, targets=[1], classical_store=1)
    return qc


@pytest.fixture
def qc4():
    i = Controlled(IDENTITY, num_ctrl_qreg=1, name="i")
    ii = Controlled(IDENTITY, num_ctrl_qreg=2, name="ii")
    iii = Controlled(IDENTITY, num_ctrl_qreg=1, ctrl_value=0, name="iii")

    qc = QubitCircuit(5, num_cbits=2)
    qc.add_gate(X, targets=0, classical_controls=[0, 1], classical_control_value=0)
    qc.add_gate(i, targets=1, controls=2)
    qc.add_gate(
        ii,
        targets=1,
        classical_controls=1,
        controls=[3, 4],
        classical_control_value=1,
    )
    qc.add_gate(
        iii,
        targets=1,
        classical_controls=1,
        controls=4,
        classical_control_value=1,
    )
    qc.add_gate(ii, targets=2, controls=[4, 3])
    qc.add_gate(SWAP, targets=[0, 1])
    return qc


def test_layout_draws_the_condition_each_gate_runs_under():
    qc = QubitCircuit(1, num_cbits=2)
    with qc.if_(0, 0):
        qc.add(X, qreg=0)
    with qc.else_():
        qc.add(X, qreg=0)
    with qc.if_((0, 1), 2):
        qc.add(X, qreg=0)
    with qc.else_():
        qc.add(X, qreg=0)

    tr = TextRenderer(qc)
    tr.layout()
    assert tr._render_strs["mid_frame"][2] == " c1 :═════║══════║══════□══════□═════"
    assert tr._render_strs["mid_frame"][1] == " c0 :═════□══════█══════█══════█═════"
    assert tr._render_strs["bot_frame"][1] == "                               ≠     "


def test_layout_merges_nested_conditions_on_same_cbits():
    qc = QubitCircuit(1, num_cbits=2)
    with qc.if_((0, 1), 0):
        qc.add(X, qreg=0)
    with qc.else_():
        with qc.if_((0, 1), 1):
            qc.add(X, qreg=0)
        with qc.else_():
            qc.add(X, qreg=0)

    tr = TextRenderer(qc)
    tr.layout()
    assert tr._render_strs["mid_frame"][2] == " c1 :═════□══════█══════□═════"
    assert tr._render_strs["mid_frame"][1] == " c0 :═════□══════□══════█═════"
    assert tr._render_strs["bot_frame"][1] == "                        ≥     "


@pytest.mark.parametrize(
    ("gate", "qubits"),
    [(CX, (0, 1)), (TOFFOLI, (0, 1, 2)), (SWAP, (0, 2))],
)
def test_layout_joins_classical_control_to_lowest_wire_of_gate(gate, qubits):
    qc = QubitCircuit(3, num_cbits=1)
    with qc.if_(0, 1):
        qc.add(gate, qreg=qubits)

    tr = TextRenderer(qc)
    tr.layout()
    lines = [line for part in tr._render_strs.values() for line in part]
    assert len({len(line) for line in lines}) == 1
    assert "█" in tr._render_strs["mid_frame"][3]


def test_layout_qc4(qc4):
    tr = TextRenderer(qc4)
    tr.layout()
    assert tr._render_strs == {
        "top_frame": [
            "        ┌───┐     ║       ║      │       ",
            "        ┌─┴─┐  ┌──┴─┐  ┌──┴──┐           ",
            "                  │       │     ┌──┴─┐   ",
            "                  │       │        │     ",
            "                                         ",
            "          ║                              ",
            "          ║       ║       ║              ",
        ],
        "mid_frame": [
            " q0 :───┤ X ├─────║───────║──────╳───────",
            " q1 :───┤ i ├──┤ ii ├──┤ iii ├───╳───────",
            " q2 :─────█───────│───────│─────┤ ii ├───",
            " q3 :─────────────█───────│────────█─────",
            " q4 :─────────────█───────█────────█─────",
            " c0 :═════□══════════════════════════════",
            " c1 :═════□═══════█═══════█══════════════",
        ],
        "bot_frame": [
            "        └─╥─┘     ║       ║              ",
            "        └───┘  └──╥─┘  └──╥──┘   │       ",
            "          │       │       │     └────┘   ",
            "                  │       │        │     ",
            "                  │       │        │     ",
            "                                         ",
            "          ║                              ",
        ],
    }


@pytest.mark.parametrize("qc_fixture", ["qc1", "qc2", "qc3"])
def test_render_str_len(request, qc_fixture):
    """
    Check if all render wire lengths are the same.
    """
    qc = request.getfixturevalue(qc_fixture)
    tr = TextRenderer(qc)
    tr.layout()
    render_str = tr._render_strs

    assert (
        len(set([len(wire) for wire in render_str])) == 1
    ), "Render wires have different lengths."


@pytest.mark.parametrize("qc_fixture", ["qc1", "qc2", "qc3"])
def test_matrenderer(request, qc_fixture):
    """
    Check if Matplotlib renderer works without error.
    """
    pytest.importorskip("matplotlib")
    qc = request.getfixturevalue(qc_fixture)

    with patch("matplotlib.pyplot.show"):  # to avoid showing the plot
        qc.draw("matplotlib")


@pytest.mark.parametrize("qc_fixture", ["qc1", "qc2", "qc3"])
def test_circuit_saving(request, qc_fixture, tmpdir):
    """
    Test if the different renderers can save the circuit in different formats.
    """
    pytest.importorskip("matplotlib")
    qc = request.getfixturevalue(qc_fixture)

    # test MatRenderer
    with patch("matplotlib.pyplot.show"):  # to avoid showing the plot
        qc.draw("matplotlib", save=True, file_path=str(tmpdir.join("test")))
    assert tmpdir.join("test.png").check(), "MatRenderer saved PNG file not found."

    # test TextRenderer
    qc.draw("text", save=True, file_path=str(tmpdir.join("test")))
    assert tmpdir.join("test.txt").check(), "TextRenderer saved TXT file not found."
