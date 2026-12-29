import pytest

# will skip tests in this entire file
# if qiskit is not installed
pytest.importorskip("qiskit")
pytest.importorskip("qiskit_aer")


import numpy as np
import random
from numpy.testing import assert_allclose
from qutip_qip.circuit import QubitCircuit
from qutip_qip.device import (
    LinearSpinChain,
    CircularSpinChain,
    DispersiveCavityQED,
)
from qutip_qip.operations.gates import X, CX, RX, H, QASMU

from qiskit import QuantumCircuit
from qiskit.circuit.library import U3Gate
from qiskit_aer import AerSimulator
from qutip_qip.qiskit import (
    QiskitCircuitSimulator,
    QiskitPulseSimulator,
)
from qutip_qip.qiskit.utils.converter import (
    get_qutip_index,
    convert_qiskit_circuit_to_qutip,
)


class TestConverter:
    """
    Class for testing only the circuit conversion
    from qiskit to qutip.
    """

    def _compare_args(self, req_gate, res_gate):
        """Compare parameters of two gates"""
        res_arg = []
        if res_gate.operation.is_parametric:
            res_arg = res_gate.operation.arg_value

        req_arg = []
        if req_gate.operation.is_parametric:
            req_arg = req_gate.operation.arg_value

        if len(req_arg) != len(res_arg):
            return False

        return np.allclose(req_arg, res_arg)

    def _compare_gate_instructions(
        self, req_gate, res_gate, result_circuit: QubitCircuit
    ):
        """Check whether two gates are equivalent"""
        check_condition = (req_gate.operation.name == res_gate.operation.name) and (
            list(req_gate.qubits)
            == get_qutip_index(list(res_gate.qubits), result_circuit.num_qubits)
        )
        if not check_condition:
            return False

        if req_gate.is_measurement_instruction():
            check_condition = list(
                req_gate.operation.classical_store
            ) == get_qutip_index(
                res_gate.operation.classical_store, result_circuit.num_cbits
            )
        else:
            # TODO correct for float error in arg_value
            res_controls = None
            if res_gate.operation.is_controlled:
                res_controls = get_qutip_index(
                    list(res_gate.controls), result_circuit.num_qubits
                )

            req_controls = None
            if req_gate.operation.is_controlled:
                req_controls = list(req_gate.controls)

            check_condition = (res_controls == req_controls) and self._compare_args(
                req_gate, res_gate
            )

        return check_condition

    def _compare_circuit(
        self, result_circuit: QubitCircuit, required_circuit: QubitCircuit
    ) -> bool:
        """
        Check whether two circuits are equivalent.
        """
        if result_circuit.num_qubits != required_circuit.num_qubits or len(
            result_circuit.instructions
        ) != len(required_circuit.instructions):
            return False

        for i, res_ins in enumerate(result_circuit.instructions):
            req_ins = required_circuit.instructions[i]

            if not self._compare_gate_instructions(req_ins, res_ins, result_circuit):
                return False

        return True

    def test_single_qubit_conversion(self):
        """
        Test to check conversion of a circuit
        containing a single qubit gate.
        """
        qiskit_circuit = QuantumCircuit(1)
        qiskit_circuit.x(0)
        result_circuit = convert_qiskit_circuit_to_qutip(qiskit_circuit)
        required_circuit = QubitCircuit(1)
        required_circuit.add_gate(X, targets=[0])

        assert self._compare_circuit(result_circuit, required_circuit)

    def test_controlled_qubit_conversion(self):
        """
        Test to check conversion of a circuit
        containing a 2 qubit controlled gate.
        """
        qiskit_circuit = QuantumCircuit(2)
        qiskit_circuit.cx(1, 0)
        result_circuit = convert_qiskit_circuit_to_qutip(qiskit_circuit)

        required_circuit = QubitCircuit(2)
        required_circuit.add_gate(CX, targets=[0], controls=[1])

        assert self._compare_circuit(result_circuit, required_circuit)

    def test_rotation_conversion(self):
        """
        Test to check conversion of a circuit
        containing a single qubit rotation gate.
        """
        qiskit_circuit = QuantumCircuit(3)
        qiskit_circuit.rx(np.pi / 3, 0)
        qiskit_circuit.cx(0, 1)
        qiskit_circuit.h(2)
        result_circuit = convert_qiskit_circuit_to_qutip(qiskit_circuit)

        required_circuit = QubitCircuit(3)
        required_circuit.add_gate(RX(np.pi / 3), targets=[0])
        required_circuit.add_gate(CX, targets=[1], controls=[0])
        required_circuit.add_gate(H, targets=[2])

        assert self._compare_circuit(result_circuit, required_circuit)

    def test_multiqubit_circuit_conversion(self):
        """
        Test to check conversion of a circuit
        containing a single qubit rotation gate.
        """
        qiskit_circuit = QuantumCircuit(1)
        qiskit_circuit.rx(np.pi / 3, 0)
        result_circuit = convert_qiskit_circuit_to_qutip(qiskit_circuit)
        required_circuit = QubitCircuit(1)
        required_circuit.add_gate(RX(np.pi / 3), targets=[0])

        assert self._compare_circuit(result_circuit, required_circuit)

    def test_u3_gate_conversion(self):
        """
        Test to check conversion of a circuit
        containing a multi-parameter u3 gate.
        """
        theta, phi, lam = np.pi / 2, np.pi / 3, np.pi / 4
        qiskit_circuit = QuantumCircuit(1)
        qiskit_circuit.append(U3Gate(theta, phi, lam), [0])
        result_circuit = convert_qiskit_circuit_to_qutip(qiskit_circuit)

        required_circuit = QubitCircuit(1)
        required_circuit.add_gate(QASMU((theta, phi, lam)), targets=[0])

        assert self._compare_circuit(result_circuit, required_circuit)


class TestCircuitSimulator:
    """
    Class for testing whether a Circuit simulator gives correct results.
    """

    def _compare_results(self, qiskit_circuit: QuantumCircuit) -> None:
        qutip_backend = QiskitCircuitSimulator()
        qutip_job = qutip_backend.run([qiskit_circuit])
        qutip_result = qutip_job.result()
        qutip_sv = qutip_result.data()["statevector"]

        qiskit_backend = AerSimulator(method="statevector")
        qiskit_circuit.save_state()
        qiskit_job = qiskit_backend.run(qiskit_circuit)
        qiskit_result = qiskit_job.result()
        qiskit_sv = qiskit_result.data()["statevector"]

        assert_allclose(qutip_sv, qiskit_sv)

    def test_circuit_simulator(self):
        """
        Test whether the circuit_simulator matches the
        results of qiskit's statevector simulator.
        """
        # test single qubit operations
        circ1 = QuantumCircuit(2, 2)
        circ1.h(0)
        circ1.h(1)
        self._compare_results(circ1)

        # test controlled operations
        circ2 = QuantumCircuit(2, 2)
        circ2.h(0)
        circ2.cx(0, 1)
        self._compare_results(circ2)

    def test_measurements(self):
        """
        Tests measurements by setting a predefined seed to
        obtain predetermined results.
        """
        random.seed(1)
        predefined_counts = {"0": 233, "11": 267, "1": 270, "10": 254}

        circ = QuantumCircuit(2, 2)
        circ.h(0)
        circ.h(1)
        circ.measure(0, 0)
        circ.measure(1, 1)

        qutip_backend = QiskitCircuitSimulator()
        qutip_job = qutip_backend.run([circ])
        qutip_result = qutip_job.result()

        assert qutip_result.get_counts(circ) == predefined_counts


class TestPulseSimulator:
    """
    Class for testing whether a Pulse simulator gives correct results.
    """

    def _run_pulse_processor(self, processor, circ):
        qutip_backend = QiskitPulseSimulator(processor)
        qutip_job = qutip_backend.run([circ])
        return qutip_job.result()

    def _init_pulse_test(self):
        random.seed(1)

        circ = QuantumCircuit(2, 2)
        circ.h(0)
        circ.h(1)

        predefined_counts = {"0": 233, "11": 267, "1": 254, "10": 270}
        return circ, predefined_counts

    def test_lsc_simulator(self):
        """
        Test whether the pulse backend based on the LinearSpinChain model
        matches predefined correct results.
        """
        circ, predefined_counts = self._init_pulse_test()

        result = self._run_pulse_processor(LinearSpinChain(num_qubits=2), circ)
        assert result.get_counts() == predefined_counts

    def test_csc_simulator(self):
        """
        Test whether the pulse backend based on the CircularSpinChain model
        matches predefined correct results.
        """
        circ, predefined_counts = self._init_pulse_test()

        result = self._run_pulse_processor(CircularSpinChain(num_qubits=2), circ)
        assert result.get_counts() == predefined_counts

    def test_cavityqed_simulator(self):
        """
        Test whether the pulse backend based on the DispersiveCavityQED
        model matches predefined correct results.
        """
        circ, predefined_counts = self._init_pulse_test()

        result = self._run_pulse_processor(
            DispersiveCavityQED(num_qubits=2, num_levels=10), circ
        )
        assert result.get_counts() == predefined_counts
