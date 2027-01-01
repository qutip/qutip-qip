import pytest
import os
import shutil
import numpy as np
from pathlib import Path


import qutip
from qutip import (
    tensor,
    Qobj,
    ptrace,
    rand_ket,
    fock_dm,
    basis,
    bell_state,
    ket2dm,
    identity,
)
from qutip.measurement import measurement_statistics

from qutip_qip.circuit import (
    QubitCircuit,
    CircuitSimulator,
    CircuitInstruction,
    GateInstruction,
    MeasurementInstruction,
)
from qutip_qip.circuit.draw import TeXRenderer
from qutip_qip.decompose.decompose_single_qubit_gate import _ZYZ_rotation
from qutip_qip.operations import (
    Gate,
    Measurement,
    gate_sequence_product,
    expand_operator,
)
import qutip_qip.operations.gates as gates
from qutip_qip.operations.measurement import Mx, Mz
from qutip_qip.algorithms import BitFlipCode, PhaseFlipCode
from qutip_qip.transpiler import to_chain_structure
from qutip_qip.qasm import read_qasm


def _op_dist(A, B):
    return (A - B).norm()


def _teleportation_circuit():
    teleportation = QubitCircuit(
        3, num_cbits=2, input_states=["q0", "0", "0", "c0", "c1"]
    )

    teleportation.add_gate(gates.H, targets=[1])
    teleportation.add_gate(gates.CX, targets=[2], controls=[1])
    teleportation.add_gate(gates.CX, targets=[1], controls=[0])
    teleportation.add_gate(gates.H, targets=[0])
    teleportation.add_measurement(Mz, targets=[0], classical_store=1)
    teleportation.add_measurement(Mz, targets=[1], classical_store=0)
    teleportation.add_gate(gates.X, targets=[2], classical_controls=[0])
    teleportation.add_gate(gates.Z, targets=[2], classical_controls=[1])

    return teleportation


def _teleportation_circuit2():
    teleportation = QubitCircuit(
        3, num_cbits=2, input_states=["q0", "0", "0", "c0", "c1"]
    )

    teleportation.add_gate(gates.H, targets=[1])
    teleportation.add_gate(gates.CX, targets=[2], controls=[1])
    teleportation.add_gate(gates.CX, targets=[1], controls=[0])
    teleportation.add_gate(gates.H, targets=[0])
    teleportation.add_gate(gates.CX, targets=[2], controls=[1])
    teleportation.add_gate(gates.CZ, targets=[2], controls=[0])

    return teleportation


def _measurement_circuit():
    qc = QubitCircuit(2, num_cbits=2)

    qc.add_measurement(Mz, targets=[0], classical_store=0)
    qc.add_measurement(Mz, targets=[1], classical_store=1)

    return qc


def _get_probs(state, measurement_obj, targets):
    """Helper to get probabilities"""
    if isinstance(measurement_obj, type):
        measurement_obj = measurement_obj()
    n = int(np.log2(state.shape[0]))
    raw_ops = measurement_obj.get_measurement_ops()
    expanded_ops = [
        expand_operator(oper=op, dims=[2] * n, targets=targets) for op in raw_ops
    ]

    _, probabilities = measurement_statistics(state, expanded_ops)
    return probabilities


class TestQubitCircuit:
    """
    A test class for the QuTiP functions for Circuit resolution.
    """

    @pytest.mark.parametrize(
        ["gate_from", "gate_to", "targets", "controls"],
        [
            pytest.param(gates.SWAP, "CX", [0, 1], [], id="SWAPtoCX"),
            pytest.param(gates.ISWAP, "CX", [0, 1], [], id="ISWAPtoCX"),
            pytest.param(gates.CZ, "CX", [1], [0], id="CZtoCX"),
            pytest.param(gates.CX, "CZ", [0], [1], id="CXtoCZ"),
            pytest.param(gates.CX, "SQRTSWAP", [0], [1], id="CXtoSQRTSWAP"),
            pytest.param(gates.CX, "SQRTISWAP", [0], [1], id="CXtoSQRTISWAP"),
            pytest.param(gates.CX, "ISWAP", [0], [1], id="CXtoISWAP"),
        ],
    )
    def testresolve(self, gate_from, gate_to, targets, controls):
        qc1 = QubitCircuit(2)
        qc1.add_gate(gate_from, targets=targets, controls=controls)
        U1 = qc1.compute_unitary()
        qc2 = qc1.resolve_gates(basis=gate_to)
        U2 = qc2.compute_unitary()
        assert _op_dist(U1, U2) < 1e-12

    def testHdecompose(self):
        """
        H to rotation: compare unitary matrix for H and product of
        resolved matrices in terms of rotation gates.
        """
        qc1 = QubitCircuit(1)
        qc1.add_gate(gates.H, targets=0)
        U1 = qc1.compute_unitary()
        qc2 = qc1.resolve_gates()
        U2 = qc2.compute_unitary()
        assert _op_dist(U1, U2) < 1e-12

    def testFREDKINdecompose(self):
        """
        FREDKIN to rotation and CNOT: compare unitary matrix for FREDKIN and product of
        resolved matrices in terms of rotation gates and CNOT.
        """
        qc1 = QubitCircuit(3)
        qc1.add_gate(gates.FREDKIN, targets=[0, 1], controls=[2])
        U1 = qc1.compute_unitary()
        qc2 = qc1.resolve_gates()
        U2 = qc2.compute_unitary()
        assert _op_dist(U1, U2) < 1e-12

    def testTOFFOLIdecompose(self):
        """
        TOFFOLI to rotation and CNOT: compare unitary matrix for TOFFOLI and product of
        resolved matrices in terms of rotation gates and CNOT.
        """
        qc1 = QubitCircuit(3)
        qc1.add_gate(gates.TOFFOLI, targets=[2], controls=[0, 1])
        U1 = qc1.compute_unitary()
        qc2 = qc1.resolve_gates()
        U2 = qc2.compute_unitary()
        assert _op_dist(U1, U2) < 1e-12

    def test_add_gate(self):
        """
        Addition of a gate object directly to a `QubitCircuit`
        """
        qc = QubitCircuit(6)
        qc.add_gate(gates.CX, targets=[1], controls=[0])
        qc.add_gate(gates.SWAP, targets=[1, 4])
        qc.add_gate(gates.TOFFOLI, controls=[0, 1], targets=[2])
        qc.add_gate(gates.H, targets=[3])
        qc.add_gate(gates.SWAP, targets=[1, 4])
        qc.add_gate(gates.RY(np.pi / 2), targets=4)
        qc.add_gate(gates.RY(np.pi / 2), targets=5)
        qc.add_gate(gates.RX(-np.pi / 2), targets=[3])

        # Test explicit gate addition
        assert qc.instructions[0].operation == gates.CX
        assert qc.instructions[0].targets == (1,)
        assert qc.instructions[0].controls == (0,)

        # Test direct gate addition
        assert qc.instructions[1].operation == gates.SWAP
        assert qc.instructions[1].targets == (1, 4)

        # Test specified position gate addition
        assert qc.instructions[3].operation == gates.H
        assert qc.instructions[3].targets == (3,)

        # Test adding 1 qubit gate on [start, end] qubits
        assert isinstance(qc.instructions[5].operation, gates.RY)
        assert qc.instructions[5].targets == (4,)
        assert qc.instructions[5].operation.arg_value[0] == np.pi / 2
        assert isinstance(qc.instructions[6].operation, gates.RY)
        assert qc.instructions[6].targets == (5,)
        assert qc.instructions[6].operation.arg_value[0] == np.pi / 2

        # Test adding 1 qubit gate on qubits [3]
        assert isinstance(qc.instructions[7].operation, gates.RX)
        assert qc.instructions[7].targets == (3,)
        assert qc.instructions[7].operation.arg_value[0] == -np.pi / 2

        class DUMMY1(Gate):
            num_qubits = 1
            self_inverse = False

            def __init__(self, **kwargs):
                super().__init__(**kwargs)

            def get_qobj(self, dtype):
                pass

        class DUMMY2(DUMMY1):
            pass

        qc.add_gate(DUMMY1, targets=0)
        qc.add_gate(DUMMY2, targets=0)

        # Test adding gates at multiple (sorted) indices at once.
        # NOTE: Every insertion shifts the indices in the original list of
        #       gates by an additional position to the right.
        expected_gate_names = [
            "CX",
            "SWAP",
            "TOFFOLI",
            "H",
            "SWAP",
            "RY",
            "RY",
            "RX",
            "DUMMY1",
            "DUMMY2",
        ]
        actual_gate_names = [ins.operation.name for ins in qc.instructions]
        assert actual_gate_names == expected_gate_names

    def test_add_circuit(self):
        """
        Addition of a circuit to a `QubitCircuit`
        """

        qc = QubitCircuit(6, num_cbits=2)
        qc.add_gate(gates.CX, targets=[1], controls=[0])
        qc.add_gate(gates.SWAP, targets=[1, 4])
        qc.add_gate(gates.TOFFOLI, controls=[0, 1], targets=[2])
        qc.add_gate(gates.H, targets=[3])
        qc.add_gate(gates.SWAP, targets=[1, 4])
        qc.add_measurement(Mz, targets=[0], classical_store=[1])
        qc.add_gate(gates.RY(1.570796), targets=4)
        qc.add_gate(gates.RY(1.570796), targets=5)
        qc.add_gate(gates.CRX(np.pi / 2), controls=[1], targets=[2])

        qc1 = QubitCircuit(6, num_cbits=2)
        qc1.add_circuit(qc)

        # Test if all gates and measurements are added
        assert len(qc1.instructions) == len(qc.instructions)

        for i in range(len(qc1.instructions)):
            assert (
                qc1.instructions[i].operation.name == qc.instructions[i].operation.name
            )
            assert qc1.instructions[i].qubits[0] == qc.instructions[i].qubits[0]
            if qc1.instructions[i].is_gate_instruction() and (
                qc.instructions[i].is_gate_instruction()
            ):
                if qc.instructions[i].operation.is_controlled:
                    assert qc1.instructions[i].controls == qc.instructions[i].controls
                assert (
                    qc1.instructions[i].cbits_ctrl_value
                    == qc.instructions[i].cbits_ctrl_value
                )
            elif (
                qc1.instructions[i].is_measurement_instruction()
                and qc.instructions[i].is_measurement_instruction()
            ):
                assert qc1.instructions[i].cbits == qc.instructions[i].cbits

        # Test exception when qubit out of range
        pytest.raises(NotImplementedError, qc1.add_circuit, qc, start=4)

        qc2 = QubitCircuit(8, num_cbits=2)
        qc2.add_circuit(qc, start=2)

        # Test if all gates are added
        assert len(qc2.instructions) == len(qc.instructions)

        # Test if the positions are correct
        for i in range(len(qc2.instructions)):
            if qc.instructions[i].is_gate_instruction():
                assert (
                    qc2.instructions[i].targets[0] == qc.instructions[i].targets[0] + 2
                )
                if qc.instructions[i].operation.is_controlled:
                    assert (
                        qc2.instructions[i].controls[0]
                        == qc.instructions[i].controls[0] + 2
                    )

    def test_add_state(self):
        """
        Addition of input and output states to a circuit.
        """
        qc = QubitCircuit(3)

        qc.add_state("0", targets=[0])
        qc.add_state("+", targets=[1], state_type="output")
        qc.add_state("-", targets=[1])

        assert qc.input_states[0] == "0"
        assert qc.input_states[2] is None
        assert qc.output_states[1] == "+"

        qc1 = QubitCircuit(10)

        qc1.add_state("0", targets=[2, 3, 5, 6])
        qc1.add_state("+", targets=[1, 4, 9])
        qc1.add_state("A", targets=[1, 4, 9], state_type="output")
        qc1.add_state("A", targets=[1, 4, 9], state_type="output")
        qc1.add_state("beta", targets=[0], state_type="output")
        assert qc1.input_states[0] is None

        assert qc1.input_states[2] == "0"
        assert qc1.input_states[3] == "0"
        assert qc1.input_states[6] == "0"
        assert qc1.input_states[1] == "+"
        assert qc1.input_states[4] == "+"

        assert qc1.output_states[2] is None
        assert qc1.output_states[1] == "A"
        assert qc1.output_states[4] == "A"
        assert qc1.output_states[9] == "A"

        assert qc1.output_states[0] == "beta"

    def test_add_measurement(self):
        """
        Addition of Measurement Object to a circuit.
        """

        qc = QubitCircuit(3, num_cbits=3)

        qc.add_measurement(Mz, targets=[0], classical_store=0)
        qc.add_gate(gates.CX, targets=[1], controls=[0])
        qc.add_gate(gates.TOFFOLI, controls=[0, 1], targets=[2])
        qc.add_measurement(Mz, targets=[2], classical_store=1)
        qc.add_gate(gates.H, targets=[1], classical_controls=[0, 1])
        qc.add_measurement(Mz, targets=[1], classical_store=2)

        # checking correct addition of measurements
        assert qc.instructions[0].qubits[0] == 0
        assert qc.instructions[0].cbits[0] == 0
        assert issubclass(qc.instructions[3].operation, Measurement)
        assert qc.instructions[5].cbits[0] == 2

        # checking if gates are added correctly with measurements
        assert qc.instructions[2].operation == gates.TOFFOLI
        assert qc.instructions[4].cbits == (0, 1)

    @pytest.mark.parametrize("gate", [gates.X, gates.Y, gates.Z, gates.S, gates.T])
    def test_exceptions(self, gate):
        """
        Text exceptions are thrown correctly for inadequate inputs
        """
        qc = QubitCircuit(2)
        pytest.raises(ValueError, qc.add_gate, gate, targets=[1], controls=[0])

    def test_single_qubit_gates(self):
        """
        Text single qubit gates are added correctly
        """
        qc = QubitCircuit(3)

        qc.add_gate(gates.X, targets=[0])
        qc.add_gate(gates.CY, targets=[1], controls=[0])
        qc.add_gate(gates.Y, targets=[2])
        qc.add_gate(gates.CS, targets=[0], controls=[1])
        qc.add_gate(gates.Z, targets=[1])
        qc.add_gate(gates.CT, targets=[1], controls=[2])
        qc.add_gate(gates.CZ, targets=[0], controls=[1])
        qc.add_gate(gates.S, targets=[1])
        qc.add_gate(gates.T, targets=[2])

        assert qc.instructions[8].operation == gates.T
        assert qc.instructions[7].operation == gates.S
        assert qc.instructions[6].operation == gates.CZ
        assert qc.instructions[5].operation == gates.CT
        assert qc.instructions[4].operation == gates.Z
        assert qc.instructions[3].operation == gates.CS
        assert qc.instructions[2].operation == gates.Y
        assert qc.instructions[1].operation == gates.CY
        assert qc.instructions[0].operation == gates.X

        assert qc.instructions[8].targets == (2,)
        assert qc.instructions[7].targets == (1,)
        assert qc.instructions[6].targets == (0,)
        assert qc.instructions[5].targets == (1,)
        assert qc.instructions[4].targets == (1,)
        assert qc.instructions[3].targets == (0,)
        assert qc.instructions[2].targets == (2,)
        assert qc.instructions[1].targets == (1,)
        assert qc.instructions[0].targets == (0,)

        assert qc.instructions[6].controls == (1,)
        assert qc.instructions[5].controls == (2,)
        assert qc.instructions[3].controls == (1,)
        assert qc.instructions[1].controls == (0,)

    def test_reverse(self):
        """
        Reverse a quantum circuit
        """
        qc = QubitCircuit(3, num_cbits=1)

        qc.add_gate(gates.RX(3.141, arg_label=r"\pi/2"), targets=[0])
        qc.add_gate(gates.CX, targets=[1], controls=[0])
        qc.add_measurement(Mz, targets=[1], classical_store=0)
        qc.add_gate(gates.H, targets=[2])
        # Keep input output same

        qc.add_state("0", targets=[0])
        qc.add_state("+", targets=[1], state_type="output")
        qc.add_state("-", targets=[1])

        qc_rev = qc.reverse_circuit()

        assert qc_rev.instructions[0].operation == gates.H
        assert issubclass(qc_rev.instructions[1].operation, Measurement)
        assert qc_rev.instructions[2].operation == gates.CX
        assert isinstance(qc_rev.instructions[3].operation, gates.RX)

        assert qc_rev.input_states[0] == "0"
        assert qc_rev.input_states[2] is None
        assert qc_rev.output_states[1] == "+"

    def test_user_gate(self):
        """
        User defined gate for QubitCircuit
        """

        def customer_gate1(arg_values):
            mat = np.zeros((4, 4), dtype=np.complex128)
            mat[0, 0] = mat[1, 1] = 1.0
            mat[2:4, 2:4] = gates.RX(arg_values).get_qobj().full()
            return Qobj(mat, dims=[[2, 2], [2, 2]])

        class T1(Gate):
            num_qubits = 1
            self_inverse = True

            def __init__(self):
                pass

            @staticmethod
            def get_qobj(dtype="Dense"):
                mat = np.array([[1.0, 0], [0.0, 1.0j]])
                return Qobj(mat, dims=[[2], [2]])

        qc = QubitCircuit(3)
        qc.add_gate(gates.CRX(np.pi / 2), targets=[2], controls=[1])
        qc.add_gate(T1, targets=[1])
        props = qc.propagators()
        result1 = tensor(identity(2), customer_gate1(np.pi / 2))
        np.testing.assert_allclose(props[0].full(), result1.full())
        result2 = tensor(identity(2), T1.get_qobj(), identity(2))
        np.testing.assert_allclose(props[1].full(), result2.full())

    def test_old_user_gates_string_support(self):
        """
        Deprecated custom gates through ``qc.user_gates``.
        """

        def custom_h():
            return gates.H.get_qobj()

        def custom_rx(theta):
            return gates.RX(theta).get_qobj()

        def ctrl_rx(theta):
            c = np.cos(theta / 2)
            s = np.sin(theta / 2)
            return Qobj(
                [
                    [1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, c, -1.0j * s],
                    [0, 0, -1.0j * s, c],
                ],
                dims=[[2, 2], [2, 2]],
            )

        # 1) No-parameter custom gate.
        qc_h = QubitCircuit(1)
        with pytest.warns(DeprecationWarning):
            qc_h.user_gates = {"CUSTOMH": custom_h}
        qc_h.add_gate("CUSTOMH", targets=[0])
        assert qc_h.instructions[0].operation.name == "CUSTOMH"
        assert _op_dist(qc_h.compute_unitary(), gates.H.get_qobj()) < 1e-12

        # 2) Single-parameter custom gate.
        theta_rx = np.pi / 3
        qc_rx = QubitCircuit(1)
        with pytest.warns(DeprecationWarning):
            qc_rx.user_gates = {"CUSTOMRX": custom_rx}
        with pytest.warns(DeprecationWarning):
            qc_rx.add_gate("CUSTOMRX", targets=[0], arg_value=theta_rx)
        assert qc_rx.instructions[0].operation.name == "CUSTOMRX"
        assert qc_rx.instructions[0].operation.arg_value == (theta_rx,)
        assert _op_dist(qc_rx.compute_unitary(), gates.RX(theta_rx).get_qobj()) < 1e-12

        # 3) Controlled custom gate (2-qubit matrix with explicit control).
        theta_ctrl = np.pi / 5
        qc_ctrl = QubitCircuit(2)
        with pytest.warns(DeprecationWarning):
            qc_ctrl.user_gates = {"CTRLRX": ctrl_rx}
        with pytest.warns(DeprecationWarning):
            qc_ctrl.add_gate("CTRLRX", controls=[0], targets=[1], arg_value=theta_ctrl)
        assert qc_ctrl.instructions[0].operation.name == "CTRLRX"
        assert qc_ctrl.instructions[0].qubits == (0, 1)
        assert _op_dist(qc_ctrl.compute_unitary(), ctrl_rx(theta_ctrl)) < 1e-12

    def test_N_level_system(self):
        """
        Test for circuit with N-level system.
        """
        mat3 = qutip.rand_unitary(3)

        class CTRLMAT3(Gate):
            num_qubits = 2
            self_inverse = False

            def validate_params(self):
                pass

            @staticmethod
            def get_qobj(dtype="Dense"):
                """
                A qubit control an operator acting on a 3 level system
                """
                dim = mat3.dims[0][0]
                return tensor(fock_dm(2, 1), mat3) + tensor(
                    fock_dm(2, 0), identity(dim)
                )

        qc = QubitCircuit(2, dims=[3, 2])
        qc.add_gate(CTRLMAT3, targets=[1, 0])
        props = qc.propagators()
        final_fid = qutip.average_gate_fidelity(mat3, ptrace(props[0], 0) - 1)
        assert pytest.approx(final_fid, 1.0e-6) == 1

        init_state = basis([3, 2], [0, 1])
        result = qc.run(init_state)
        final_fid = qutip.fidelity(result, props[0] * init_state)
        assert pytest.approx(final_fid, 1.0e-6) == 1.0

    @pytest.mark.repeat(10)
    def test_run_teleportation(self):
        """
        Test circuit run and mid-circuit measurement functionality
        by repeating the teleportation circuit on multiple random kets
        """

        teleportation = _teleportation_circuit()

        state = tensor(rand_ket(2), basis(2, 0), basis(2, 0))
        initial_probabilities = _get_probs(state, Mz, [0])

        teleportation_sim = CircuitSimulator(teleportation)
        teleportation_sim_results = teleportation_sim.run(state)
        state_final = teleportation_sim_results.get_final_states(0)

        final_probabilities = _get_probs(state_final, Mz, [2])

        np.testing.assert_allclose(initial_probabilities, final_probabilities)

    def test_classical_control(self):
        qc = QubitCircuit(1, num_cbits=2)
        qc.add_gate(
            gates.X,
            targets=[0],
            classical_controls=[0, 1],
            classical_control_value=1,
        )
        result = qc.run(basis(2, 0), cbits=[1, 0])
        fid = qutip.fidelity(result, basis(2, 0))
        assert pytest.approx(fid, 1.0e-6) == 1

        qc = QubitCircuit(1, num_cbits=2)
        qc.add_gate(
            gates.X,
            targets=[0],
            classical_controls=[0, 1],
            classical_control_value=2,
        )
        result = qc.run(basis(2, 0), cbits=[1, 0])
        fid = qutip.fidelity(result, basis(2, 1))
        assert pytest.approx(fid, 1.0e-6) == 1

    def test_runstatistics_teleportation(self):
        """
        Test circuit run_statistics on teleportation circuit
        """

        teleportation = _teleportation_circuit()

        original_state = tensor(rand_ket(2), basis(2, 0), basis(2, 0))
        initial_probabilities = _get_probs(original_state, Mz, [0])

        teleportation_results = teleportation.run_statistics(original_state)
        states = teleportation_results.get_final_states()
        probabilities = teleportation_results.get_probabilities()

        for i, state in enumerate(states):
            state_final = state
            prob = probabilities[i]
            final_probabilities = _get_probs(state_final, Mz, [2])
            np.testing.assert_allclose(initial_probabilities, final_probabilities)
            assert prob == pytest.approx(0.25, abs=1e-7)

        mixed_state = sum(p * ket2dm(s) for p, s in zip(probabilities, states))
        dm_state = ket2dm(original_state)

        teleportation2 = _teleportation_circuit2()

        final_state = teleportation2.run(dm_state)
        probs1 = _get_probs(final_state, Mz, [2])
        probs2 = _get_probs(mixed_state, Mz, [2])

        np.testing.assert_allclose(probs1, probs2)

    def test_measurement_circuit(self):

        qc = _measurement_circuit()
        simulator = CircuitSimulator(qc)
        labels = ["00", "01", "10", "11"]

        for label in labels:
            state = bell_state(label)
            simulator.run(state)
            if label[0] == "0":
                assert simulator.cbits[0] == simulator.cbits[1]
            else:
                assert simulator.cbits[0] != simulator.cbits[1]

    def test_circuit_with_selected_measurement_result(self):
        qc = QubitCircuit(num_qubits=1, num_cbits=1)
        qc.add_gate(gates.H, targets=0)
        qc.add_measurement(Mz, targets=0, classical_store=0)

        # We reset the random seed so that
        # if we don's select the measurement result,
        # the two circuit should return the same value.
        np.random.seed(0)
        final_state = qc.run(qutip.basis(2, 0), cbits=[0], measure_results=[0])
        fid = pytest.approx(qutip.fidelity(final_state, basis(2, 0)))
        assert fid == 1.0
        np.random.seed(0)
        final_state = qc.run(qutip.basis(2, 0), cbits=[0], measure_results=[1])
        fid = pytest.approx(qutip.fidelity(final_state, basis(2, 1)))
        assert fid == 1.0

    def test_run_default_zero_state(self):
        """Test that qc.run() without a state argument defaults to |00...0>."""
        # Single qubit: X gate should map |0> to |1>
        qc = QubitCircuit(num_qubits=1)
        qc.add_gate(gates.X, targets=0)
        result = qc.run()
        assert qutip.fidelity(result, basis(2, 1)) == pytest.approx(
            1.0, rel=1e-6, abs=1e-6
        )

        # Two qubits: default |00>, apply X on qubit 0, expect |10>
        qc2 = QubitCircuit(num_qubits=2)
        qc2.add_gate(gates.X, targets=0)
        result2 = qc2.run()
        expected = tensor(basis(2, 1), basis(2, 0))
        assert qutip.fidelity(result2, expected) == pytest.approx(
            1.0, rel=1e-6, abs=1e-6
        )

    def test_gate_product(self):

        filename = "qft.qasm"
        filepath = Path(__file__).parent / "qasm_files" / filename
        qc = read_qasm(filepath)

        U_list_expanded = qc.propagators()
        U_list = qc.propagators(expand=False)

        inds_list = []

        for circ_instruction in qc.instructions:
            if circ_instruction.is_measurement_instruction():
                continue
            else:
                inds_list.append(circ_instruction.qubits)

        U_1, _ = gate_sequence_product(U_list, inds_list=inds_list, expand=True)
        U_2 = gate_sequence_product(U_list_expanded, left_to_right=True, expand=False)

        np.testing.assert_allclose(U_1.full(), U_2.full())

    def test_wstate(self):

        filename = "w-state.qasm"
        filepath = Path(__file__).parent / "qasm_files" / filename
        qc = read_qasm(filepath)

        rand_state = rand_ket(2)
        state = tensor(basis(2, 0), basis(2, 0), basis(2, 0), rand_state)

        probs_initial = _get_probs(state, Mz, [3])

        simulator = CircuitSimulator(qc)

        result = simulator.run_statistics(state)
        final_states = result.get_final_states()
        result_cbits = result.get_cbits()

        for i, final_state in enumerate(final_states):
            probs_final = _get_probs(final_state, Mz, [3])
            np.testing.assert_allclose(probs_initial, probs_final)
            assert sum(result_cbits[i]) == 1

    _latex_template = r"""
\documentclass[border=3pt]{standalone}
\usepackage[braket]{qcircuit}
\begin{document}
\Qcircuit @C=1cm @R=1cm {
%s}
\end{document}
"""

    def test_latex_code_teleportation_circuit(self):
        qc = _teleportation_circuit()
        renderer = TeXRenderer(qc)
        latex = renderer.latex_code()
        assert latex == renderer._latex_template % "\n".join(
            [
                r" & \lstick{c1} &  \qw  &  \qw  &  \qw  &  \qw"
                r"  &  \qw \cwx[4]  &  \qw  &  \qw  &  \ctrl{2}  & \qw \\ ",
                r" & \lstick{c0} &  \qw  &  \qw  &  \qw  &  \qw"
                r"  &  \qw  &  \qw \cwx[2]  &  \ctrl{1}  &  \qw  & \qw \\ ",
                r" & \lstick{\ket{0}} &  \qw  &  \targ  &  \qw  &  \qw"
                r"  &  \qw  &  \qw  &  \gate{X}  &  \gate{Z}  & \qw \\ ",
                r" & \lstick{\ket{0}} &  \gate{H}  &  \ctrl{-1}  &"
                r"  \targ  &  \qw  &  \qw  &  \meter &  \qw  &  \qw  & \qw \\ ",
                r" & \lstick{\ket{q0}} &  \qw  &  \qw  &  \ctrl{-1}  &"
                r"  \gate{H}  &  \meter &  \qw  &  \qw  &  \qw  & \qw \\ ",
                "",
            ]
        )

    def test_latex_code_classical_controls(self):
        qc = QubitCircuit(1, num_cbits=1, reverse_states=True)
        qc.add_gate(gates.X, targets=0, classical_controls=[0])
        renderer = TeXRenderer(qc)
        latex = TeXRenderer(qc).latex_code()
        assert latex == renderer._latex_template % "\n".join(
            [
                r" &  &  \ctrl{1}  & \qw \\ ",
                r" &  &  \gate{X}  & \qw \\ ",
                "",
            ]
        )

        qc = QubitCircuit(1, num_cbits=1, reverse_states=False)
        qc.add_gate(gates.X, targets=0, classical_controls=[0])
        renderer = TeXRenderer(qc)
        latex = TeXRenderer(qc).latex_code()
        assert latex == renderer._latex_template % "\n".join(
            [
                r" &  &  \gate{X}  & \qw \\ ",
                r" &  &  \ctrl{-1}  & \qw \\ ",
                "",
            ]
        )

    H = Qobj([[1 / np.sqrt(2), 1 / np.sqrt(2)], [1 / np.sqrt(2), -1 / np.sqrt(2)]])
    H_zyz_gates = _ZYZ_rotation(H)
    H_zyz_quantum_circuit = QubitCircuit(1)
    for g in H_zyz_gates:
        H_zyz_quantum_circuit.add_gate(g, targets=[0])  # TODO CHECK
    sigmax_zyz_gates = _ZYZ_rotation(gates.X.get_qobj())
    sigmax_zyz_quantum_circuit = QubitCircuit(1)
    for g in sigmax_zyz_gates:
        sigmax_zyz_quantum_circuit.add_gate(g, targets=[0])

    @pytest.mark.parametrize(
        "valid_input, correct_result",
        [
            (H_zyz_quantum_circuit, H),
            (sigmax_zyz_quantum_circuit, gates.X.get_qobj()),
        ],
    )
    def test_compute_unitary(self, valid_input, correct_result):
        final_output = valid_input.compute_unitary()
        assert isinstance(final_output, Qobj)
        assert final_output == correct_result

    def test_latex_code(self):
        qc = QubitCircuit(1, num_cbits=1, reverse_states=True)
        qc.add_measurement(Mz, targets=0, classical_store=0)
        exp = " &  &  \\qw \\cwx[1]  & \\qw \\\\ \n &  &  \\meter & \\qw \\\\ \n"

        renderer = TeXRenderer(qc)
        assert renderer.latex_code() == renderer._latex_template % exp

    def test_latex_code_non_reversed(self):
        qc = QubitCircuit(1, num_cbits=1, reverse_states=False)
        qc.add_measurement(Mz, targets=0, classical_store=0)
        exp = " &  &  \\meter & \\qw \\\\ \n &  " + "&  \\qw \\cwx[-1]  & \\qw \\\\ \n"
        renderer = TeXRenderer(qc)
        assert renderer.latex_code() == renderer._latex_template % exp

    @pytest.mark.skipif(shutil.which("pdflatex") is None, reason="requires pdflatex")
    def test_export_image(self, in_temporary_directory):
        from qutip_qip.circuit.draw import CONVERTERS

        qc = QubitCircuit(2, reverse_states=False)
        qc.add_gate(gates.CZ, controls=[0], targets=[1])

        if "png" in CONVERTERS:
            file_png200 = "exported_pic_200.png"
            file_png400 = "exported_pic_400.png"
            qc.draw("latex", "png", 200, file_png200.split(".")[0], True)
            qc.draw("latex", "png", 400.5, file_png400.split(".")[0], True)
            assert file_png200 in os.listdir(".")
            assert file_png400 in os.listdir(".")
            assert os.stat(file_png200).st_size < os.stat(file_png400).st_size
        if "svg" in CONVERTERS:
            file_svg = "exported_pic.svg"
            qc.draw("svg", file_svg.split(".")[0], True)
            assert file_svg in os.listdir(".")

    def test_circuit_chain_structure(self):
        """
        Test if the transpiler correctly inherit the properties of a circuit.
        """
        qc = QubitCircuit(3, reverse_states=True)
        qc.add_gate(gates.CX, targets=[2], controls=[0])
        qc2 = to_chain_structure(qc)

        assert qc2.reverse_states is True
        assert qc2.input_states == [None] * 3


class TestAddGateError:
    def test_add_gate_errors(self):
        qc = QubitCircuit(3, num_cbits=1)

        with pytest.raises(ValueError):
            qc.add_gate("123")  # Can only pass standard gate name as strings

        with pytest.raises(TypeError):

            class BadGate: ...  # Doesn't inherit for Gate

            qc.add_gate(BadGate)

        with pytest.raises(TypeError):

            class AbstractGate(Gate): ...  # Doesn't define num_qubits, get_qobj

            qc.add_gate(AbstractGate)

        with pytest.raises(TypeError):
            qc.add_gate(gates.RX, targets=[0])  # RX must be initialized

        with pytest.raises(TypeError):
            qc.add_gate(gates.X(), targets=[0])  # X can't be initialized

        with pytest.raises(ValueError):
            qc.add_gate(
                gates.CX, targets=[], controls=[]
            )  # targets, controls are empty

        with pytest.raises(ValueError):
            qc.add_gate(gates.CX, targets=[0], controls=[])

        with pytest.raises(ValueError):
            qc.add_gate(gates.CX, targets=[1, 2], controls=[])

        with pytest.raises(ValueError):
            qc.add_gate(gates.CX, targets=[1], controls=[-1])

        with pytest.raises(ValueError):
            qc.add_gate(gates.CX, targets=[-1], controls=[1])

        with pytest.raises(ValueError):
            qc.add_gate(
                gates.X,
                targets=[0],
                classical_controls=[-1],  # Each entry must be non -negative
                classical_control_value=1,
            )

        with pytest.raises(TypeError):
            qc.add_gate(
                gates.X,
                targets=[0],
                classical_controls=[0],
                classical_control_value="1",  # Can't be string
            )

        with pytest.raises(ValueError):
            qc.add_gate(
                gates.X,
                targets=[0],
                classical_controls=[0],
                classical_control_value=2,  # Incorrect
            )

        with pytest.raises(ValueError):
            qc.add_gate(
                gates.X,
                targets=[0],
                classical_controls=[0],
                classical_control_value=-1,  # Can't be negative
            )


class TestInstructionErrors:
    def test_instruction_post_init_errors(self):
        class MockInstruction(CircuitInstruction):
            def to_qasm(self, qasm_out):
                pass

            def __str__(self):
                return ""

        with pytest.raises(ValueError):
            # Circuit Instruction must operate on at least one qubit or cbit
            MockInstruction("gate", qubits=(), cbits=())

        with pytest.raises(TypeError):
            MockInstruction(
                "gate", qubits=[0], cbits=()
            )  # Must pass a tuple for qubits

        with pytest.raises(ValueError):
            MockInstruction(
                "gate", qubits=(0.5,), cbits=()
            )  # All qubit indices must be an int

        with pytest.raises(ValueError):
            MockInstruction(
                "gate", qubits=(-1,), cbits=()
            )  # qubit indices must be non-negative

        with pytest.raises(ValueError, match="Found repeated qubits"):
            MockInstruction("gate", qubits=(0, 0), cbits=())

        with pytest.raises(ValueError, match="Found repeated cbits"):
            MockInstruction("gate", qubits=(0,), cbits=(0, 0))

    def test_gate_instruction_errors(self):
        with pytest.raises(TypeError):
            GateInstruction(operation="not a gate", qubits=(0,))

        with pytest.raises(ValueError):
            GateInstruction(operation=gates.X, qubits=(0, 1))  # requires 1 qubits

        with pytest.raises(ValueError):
            GateInstruction(operation=gates.X, qubits=(0,), cbits=(0,))
            # cbits_ctrl_value can't be None if classical controls are provided

        with pytest.raises(ValueError):
            # Classical Control value can't be negative
            GateInstruction(
                operation=gates.X, qubits=(0,), cbits=(0,), cbits_ctrl_value=-1
            )

        with pytest.raises(ValueError):
            # Classical Control value can't be greater than 1 in this case
            GateInstruction(
                operation=gates.X, qubits=(0,), cbits=(0,), cbits_ctrl_value=2
            )

    def test_gate_instruction_attr_forwarding(self):
        """
        Temporarily test that GateInstruction forwards attributes of the underlying gate operation.
        """
        instr = GateInstruction(operation=gates.RX(np.pi / 3), qubits=(0,))

        with pytest.warns(DeprecationWarning):
            assert instr.name == "RX"
        with pytest.warns(DeprecationWarning):
            assert instr.num_qubits == 1
        with pytest.warns(DeprecationWarning):
            assert np.isclose(instr.arg_value, np.pi / 3)

    def test_measurement_instruction_errors(self):
        with pytest.raises(TypeError):
            # Operation must be of type Measurement
            MeasurementInstruction(operation="M0", qubits=(0,), cbits=(0,))

        with pytest.raises(ValueError):
            # Measurement requires equal number of qubits and cbits
            MeasurementInstruction(operation=Mz, qubits=(0, 1), cbits=(0,))


def test_gates_class():
    init_state = qutip.rand_ket([2, 2, 2])

    circuit1 = QubitCircuit(3)
    circuit1.add_gate(gates.X, targets=1)
    circuit1.add_gate(gates.Y, targets=1)
    circuit1.add_gate(gates.Z, targets=2)
    circuit1.add_gate(gates.RX(np.pi / 4), targets=0)
    circuit1.add_gate(gates.RY(np.pi / 4), targets=0)
    circuit1.add_gate(gates.RZ(np.pi / 4), targets=1)
    circuit1.add_gate(gates.H, targets=0)
    circuit1.add_gate(gates.SQRTX, targets=0)
    circuit1.add_gate(gates.S, targets=2)
    circuit1.add_gate(gates.T, targets=1)
    circuit1.add_gate(gates.R(arg_value=(np.pi / 4, np.pi / 6)), targets=1)
    circuit1.add_gate(
        gates.QASMU(arg_value=(np.pi / 4, np.pi / 4, np.pi / 4)), targets=0
    )
    circuit1.add_gate(gates.CX, controls=0, targets=1)
    circuit1.add_gate(gates.CPHASE(np.pi / 4), controls=0, targets=1)
    circuit1.add_gate(gates.SWAP, targets=[0, 1])
    circuit1.add_gate(gates.ISWAP, targets=[2, 1])
    circuit1.add_gate(gates.CZ, controls=[0], targets=[2])
    circuit1.add_gate(gates.SQRTSWAP, [2, 0])
    circuit1.add_gate(gates.SQRTISWAP, [0, 1])
    circuit1.add_gate(gates.SWAPALPHA(np.pi / 4), [1, 2])
    circuit1.add_gate(gates.MS(arg_value=(np.pi / 4, np.pi / 7)), targets=[1, 0])
    circuit1.add_gate(gates.TOFFOLI, controls=[2, 0], targets=[1])
    circuit1.add_gate(gates.FREDKIN, controls=[0], targets=[1, 2])
    circuit1.add_gate(gates.BERKELEY, targets=[1, 0])
    circuit1.add_gate(gates.RZX(1.0), targets=[1, 0])
    result1 = circuit1.run(init_state)

    circuit2 = QubitCircuit(3)
    circuit2.add_gate(gates.X, targets=1)
    circuit2.add_gate(gates.Y, targets=1)
    circuit2.add_gate(gates.Z, targets=2)
    circuit2.add_gate(gates.RX(np.pi / 4), targets=0)
    circuit2.add_gate(gates.RY(np.pi / 4), targets=0)
    circuit2.add_gate(gates.RZ(np.pi / 4), targets=1)
    circuit2.add_gate(gates.H, targets=0)
    circuit2.add_gate(gates.SQRTX, targets=0)
    circuit2.add_gate(gates.S, targets=2)
    circuit2.add_gate(gates.T, targets=1)
    circuit2.add_gate(gates.R(arg_value=(np.pi / 4, np.pi / 6)), targets=1)
    circuit2.add_gate(
        gates.QASMU(arg_value=(np.pi / 4, np.pi / 4, np.pi / 4)), targets=0
    )
    circuit2.add_gate(gates.CX, controls=0, targets=1)
    circuit2.add_gate(gates.CPHASE(np.pi / 4), controls=0, targets=1)
    circuit2.add_gate(gates.SWAP, targets=[0, 1])
    circuit2.add_gate(gates.ISWAP, targets=[2, 1])
    circuit2.add_gate(gates.CZ, controls=[0], targets=[2])
    circuit2.add_gate(gates.SQRTSWAP, targets=[2, 0])
    circuit2.add_gate(gates.SQRTISWAP, targets=[0, 1])
    circuit2.add_gate(gates.SWAPALPHA(np.pi / 4), targets=[1, 2])
    circuit2.add_gate(gates.MS(arg_value=(np.pi / 4, np.pi / 7)), targets=[1, 0])
    circuit2.add_gate(gates.TOFFOLI, controls=[2, 0], targets=[1])
    circuit2.add_gate(gates.FREDKIN, controls=[0], targets=[1, 2])
    circuit2.add_gate(gates.BERKELEY, targets=[1, 0])
    circuit2.add_gate(gates.RZX(1.0), targets=[1, 0])
    result2 = circuit2.run(init_state)

    assert pytest.approx(qutip.fidelity(result1, result2), 1.0e-6) == 1


class TestDensityMatrixClassicalFeedback:
    """
    Tests for classical feedback after measurement in density matrix simulation.
    """

    @pytest.mark.parametrize("initial_cbits", [None, [0], [1]])
    @pytest.mark.parametrize(
        "state_label, initial_state, expected_cbits",
        [
            ("zero_dm", ket2dm(basis(2, 0)), [0]),
            ("one_dm", ket2dm(basis(2, 1)), [1]),
            (
                "plus_dm",
                ket2dm((basis(2, 0) + basis(2, 1)).unit()),
                None,
            ),
            ("mixed_dm", identity(2) / 2, None),
            ("one_ket", basis(2, 1), [1]),
        ],
    )
    def test_single_qubit_measurement_reset(
        self, state_label, initial_state, expected_cbits, initial_cbits
    ):
        """Measure qubit 0 and flip it back to |0> if outcome is 1."""
        qc = QubitCircuit(1, num_cbits=1)
        qc.add_measurement(Mz, targets=[0], classical_store=0)
        qc.add_gate(
            gates.X,
            targets=[0],
            classical_controls=[0],
            classical_control_value=1,
        )

        sim = CircuitSimulator(qc, mode="density_matrix_simulator")
        cbits_arg = list(initial_cbits) if initial_cbits is not None else None
        result = sim.run(initial_state, cbits=cbits_arg)

        expected = ket2dm(basis(2, 0))
        np.testing.assert_allclose(
            result.get_final_states(0).full(), expected.full(), atol=1e-12
        )
        assert sim.cbits == expected_cbits
        if initial_cbits is not None:
            assert cbits_arg == initial_cbits

        if initial_state.isoper:
            dm_out = qc.run(initial_state, cbits=cbits_arg)
            np.testing.assert_allclose(dm_out.full(), expected.full(), atol=1e-12)

    def test_two_qubit_correlated_feedback(self):
        """Measurement on q0 classically controlling X on q1 preserves correlations."""
        qc = QubitCircuit(2, num_cbits=1)
        qc.add_measurement(Mz, targets=[0], classical_store=0)
        qc.add_gate(
            gates.X,
            targets=[1],
            classical_controls=[0],
            classical_control_value=1,
        )

        plus = (basis(2, 0) + basis(2, 1)).unit()
        init_ket = tensor(plus, basis(2, 0))
        init_dm = ket2dm(init_ket)
        expected = 0.5 * ket2dm(tensor(basis(2, 0), basis(2, 0))) + 0.5 * ket2dm(
            tensor(basis(2, 1), basis(2, 1))
        )

        out_dm = qc.run(init_dm)
        np.testing.assert_allclose(out_dm.full(), expected.full(), atol=1e-12)

        # Matches ensemble average of statevector run_statistics
        stats = qc.run_statistics(init_ket)
        ensemble_from_ket = sum(
            p * ket2dm(s)
            for p, s in zip(stats.get_probabilities(), stats.get_final_states())
        )
        np.testing.assert_allclose(out_dm.full(), ensemble_from_ket.full(), atol=1e-12)

        # Also verify maximally mixed q0 input
        mixed_init = tensor(identity(2) / 2, ket2dm(basis(2, 0)))
        out_mixed = qc.run(mixed_init)
        np.testing.assert_allclose(out_mixed.full(), expected.full(), atol=1e-12)

    def test_multi_cbit_controls_and_control_values(self):
        """Multi-bit classical controls match exact register bit order and values."""
        qc = QubitCircuit(3, num_cbits=2)
        qc.add_gate(gates.H, targets=[0])
        qc.add_gate(gates.H, targets=[1])
        qc.add_measurement(Mz, targets=[0], classical_store=0)
        qc.add_measurement(Mz, targets=[1], classical_store=1)
        # Apply X on q2 only when (c0, c1) == (1, 0), i.e., control value 0b10
        qc.add_gate(
            gates.X,
            targets=[2],
            classical_controls=[0, 1],
            classical_control_value=0b10,
        )
        # Apply X on q2 only when (c1, c0) == (1, 0), i.e., c0=0, c1=1
        qc.add_gate(
            gates.X,
            targets=[2],
            classical_controls=[1, 0],
            classical_control_value=0b10,
        )
        # Apply X on q2 when (c0, c1) == (0, 0), i.e., control value 0
        qc.add_gate(
            gates.X,
            targets=[2],
            classical_controls=[0, 1],
            classical_control_value=0,
        )

        init_ket = tensor(basis(2, 0), basis(2, 0), basis(2, 0))
        out_dm = qc.run(ket2dm(init_ket))
        # Branches (0,0), (0,1), (1,0) flip q2 to |1>; branch (1,1) leaves q2 as |0>
        expected = 0.25 * (
            ket2dm(tensor(basis(2, 0), basis(2, 0), basis(2, 1)))
            + ket2dm(tensor(basis(2, 0), basis(2, 1), basis(2, 1)))
            + ket2dm(tensor(basis(2, 1), basis(2, 0), basis(2, 1)))
            + ket2dm(tensor(basis(2, 1), basis(2, 1), basis(2, 0)))
        )
        np.testing.assert_allclose(out_dm.full(), expected.full(), atol=1e-12)

    def test_repeated_measurement_overwriting_cbit(self):
        """Overwriting a cbit updates branches and merges identical register keys."""
        # Case 1: Overwriting swaps classical branch keys (0,) <-> (1,)
        qc_swap = QubitCircuit(2, num_cbits=1)
        qc_swap.add_measurement(Mz, targets=[0], classical_store=0)
        qc_swap.add_gate(
            gates.X, targets=[1], classical_controls=[0], classical_control_value=1
        )
        qc_swap.add_measurement(Mz, targets=[1], classical_store=0)
        qc_swap.add_gate(
            gates.X, targets=[0], classical_controls=[0], classical_control_value=1
        )

        plus = (basis(2, 0) + basis(2, 1)).unit()
        init_ket = tensor(plus, basis(2, 1))
        out_dm = qc_swap.run(ket2dm(init_ket))
        expected = tensor(ket2dm(basis(2, 1)), identity(2) / 2)
        np.testing.assert_allclose(out_dm.full(), expected.full(), atol=1e-12)

        # Case 2: Overwriting with deterministic outcome merges branches back to 1
        qc_merge = QubitCircuit(2, num_cbits=1)
        qc_merge.add_measurement(Mz, targets=[0], classical_store=0)
        qc_merge.add_measurement(Mz, targets=[1], classical_store=0)
        qc_merge.add_gate(
            gates.X, targets=[0], classical_controls=[0], classical_control_value=1
        )

        sim = CircuitSimulator(qc_merge, mode="density_matrix_simulator")
        sim.initialize(ket2dm(tensor(plus, basis(2, 0))))
        sim.step()  # Mz(q0 -> c0): 2 branches
        assert sim.cbits is None
        sim.step()  # Mz(q1 -> c0): deterministically 0, merges to single branch (0,)
        assert sim.cbits == [0]
        sim.step()  # X(q0 if c0 == 1): should not fire
        expected_merge = tensor(identity(2) / 2, ket2dm(basis(2, 0)))
        np.testing.assert_allclose(sim.state.full(), expected_merge.full(), atol=1e-12)

    def test_teleportation_density_matrix(self):
        """Teleportation circuit works directly on pure and mixed density matrices."""
        tele = _teleportation_circuit()
        rng = np.random.default_rng(1234)
        psi = rand_ket(2, seed=rng)
        plus = (basis(2, 0) + basis(2, 1)).unit()
        mixed_in = 0.7 * ket2dm(plus) + 0.3 * ket2dm(basis(2, 1))

        for rho_in in [ket2dm(psi), mixed_in]:
            init_dm = tensor(rho_in, ket2dm(basis(2, 0)), ket2dm(basis(2, 0)))
            out_dm = tele.run(init_dm)
            np.testing.assert_allclose(
                out_dm.ptrace(2).full(), rho_in.full(), atol=1e-12
            )

            stats = tele.run_statistics(init_dm)
            assert len(stats.get_final_states()) == 4
            np.testing.assert_allclose(stats.get_probabilities(), [0.25] * 4)
            ensemble = sum(
                p * s
                for p, s in zip(stats.get_probabilities(), stats.get_final_states())
            )
            np.testing.assert_allclose(out_dm.full(), ensemble.full(), atol=1e-12)

    def test_non_z_basis_measurement_feedback(self):
        """Mx measurement followed by classically controlled Z resets to |+>."""
        qc = QubitCircuit(1, num_cbits=1)
        qc.add_measurement(Mx, targets=[0], classical_store=0)
        qc.add_gate(
            gates.Z,
            targets=[0],
            classical_controls=[0],
            classical_control_value=1,
        )

        plus = (basis(2, 0) + basis(2, 1)).unit()
        minus = (basis(2, 0) - basis(2, 1)).unit()
        expected = ket2dm(plus)

        for rho in [ket2dm(basis(2, 0)), ket2dm(minus), identity(2) / 2]:
            out = qc.run(rho)
            np.testing.assert_allclose(out.full(), expected.full(), atol=1e-12)

    def test_density_matrix_post_selection_and_run_statistics(self):
        """Post-selection (measure_results) and run_statistics work on density matrices."""
        qc = QubitCircuit(2, num_cbits=1)
        qc.add_measurement(Mz, targets=[0], classical_store=0)
        qc.add_gate(
            gates.X,
            targets=[1],
            classical_controls=[0],
            classical_control_value=1,
        )

        plus = (basis(2, 0) + basis(2, 1)).unit()
        rho = ket2dm(tensor(plus, basis(2, 0)))

        # Post-select outcome 0 -> |00><00|
        out0 = qc.run(rho, measure_results=[0])
        np.testing.assert_allclose(
            out0.full(), ket2dm(tensor(basis(2, 0), basis(2, 0))).full(), atol=1e-12
        )

        # Post-select outcome 1 -> |11><11| (X applied to q1)
        out1 = qc.run(rho, measure_results=[1])
        np.testing.assert_allclose(
            out1.full(), ket2dm(tensor(basis(2, 1), basis(2, 1))).full(), atol=1e-12
        )

        # Impossible post-selection returns None with probability 0
        sim = CircuitSimulator(qc, mode="density_matrix_simulator")
        impossible = sim.run(
            ket2dm(tensor(basis(2, 1), basis(2, 0))), measure_results=[0]
        )
        assert impossible.get_final_states(0) is None
        assert impossible.get_probabilities(0) == 0.0

        # run_statistics with explicit initial cbits does not mutate or alias cbits
        init_cbits = [1]
        stats = qc.run_statistics(rho, cbits=init_cbits)
        assert init_cbits == [1]
        assert stats.get_cbits() == [[0], [1]]
        np.testing.assert_allclose(stats.get_probabilities(), [0.5, 0.5])
        ensemble = sum(
            p * s for p, s in zip(stats.get_probabilities(), stats.get_final_states())
        )
        np.testing.assert_allclose(qc.run(rho).full(), ensemble.full(), atol=1e-12)

    def test_measurement_without_feedback_unchanged(self):
        """Measurement without subsequent classical feedback yields expected mixed state."""
        qc = QubitCircuit(2, num_cbits=1)
        qc.add_measurement(Mz, targets=[0], classical_store=0)

        out = qc.run(ket2dm(bell_state("00")))
        expected = 0.5 * ket2dm(tensor(basis(2, 0), basis(2, 0))) + 0.5 * ket2dm(
            tensor(basis(2, 1), basis(2, 1))
        )
        np.testing.assert_allclose(out.full(), expected.full(), atol=1e-12)

    def test_error_correction_codes_density_matrix(self):
        """Bit-flip and phase-flip syndrome correction recover mixed-error density matrices."""
        rng = np.random.default_rng(2025)
        psi = rand_ket(2, seed=rng)
        dq, sq = [0, 1, 2], [3, 4]
        init5 = tensor([psi] + [basis(2, 0)] * 4)

        for code, err_gate in [(BitFlipCode(), gates.X), (PhaseFlipCode(), gates.Z)]:
            rho_enc = ket2dm(code.encode_circuit(dq).run(init5))
            rho_noisy = 0.4 * rho_enc
            for q in dq:
                qc_err = QubitCircuit(5)
                qc_err.add_gate(err_gate, targets=[q])
                rho_noisy = rho_noisy + 0.2 * qc_err.run(rho_enc)

            rho_corr = code.syndrome_and_correction_circuit(dq, sq).run(rho_noisy)
            # Verify the encoded data qubits are fully recovered BEFORE decoding
            # (decode_circuit includes a Toffoli majority vote that would otherwise
            # mask a missing classical correction).
            np.testing.assert_allclose(
                rho_corr.ptrace(dq).full(), rho_enc.ptrace(dq).full(), atol=1e-12
            )
            rho_dec = code.decode_circuit(dq).run(rho_corr.ptrace(dq))
            assert qutip.fidelity(rho_dec.ptrace(0), psi) == pytest.approx(
                1.0, abs=1e-7
            )
