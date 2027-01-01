import pytest
import qutip
import numpy as np
from qutip_qip.algorithms import BitFlipCode
from qutip_qip.circuit import QubitCircuit
from qutip_qip.operations.gates import X, CX


@pytest.fixture
def code():
    return BitFlipCode()


@pytest.fixture
def data_qubits():
    return [0, 1, 2]


@pytest.fixture
def syndrome_qubits():
    return [3, 4]


def test_encode_circuit_structure(code, data_qubits):
    """
    Verify the gate count and target/control topology of the encoding circuit.
    """
    qc = code.encode_circuit(data_qubits)
    gate_names = [op.operation.name for op in qc.instructions]
    assert gate_names.count("CX") == 2

    assert qc.instructions[0].controls == (data_qubits[0],)
    assert qc.instructions[0].targets == (data_qubits[1],)
    assert qc.instructions[1].controls == (data_qubits[0],)
    assert qc.instructions[1].targets == (data_qubits[2],)


def test_decode_circuit_structure(code, data_qubits):
    """
    Verify the gate count and target/control topology of the decoding circuit.
    """
    qc = code.decode_circuit(data_qubits)
    gate_names = [op.operation.name for op in qc.instructions]
    assert gate_names.count("CX") == 2
    assert gate_names.count("TOFFOLI") == 1

    assert qc.instructions[0].controls == (data_qubits[0],)
    assert qc.instructions[0].targets == (data_qubits[2],)
    assert qc.instructions[1].controls == (data_qubits[0],)
    assert qc.instructions[1].targets == (data_qubits[1],)


@pytest.mark.parametrize("seed", [42, 123, 777, 1337, 9999])
@pytest.mark.parametrize("error_qubit", [None, 0, 1, 2])
def test_bitflip_correction_simulation(
    code, data_qubits, syndrome_qubits, error_qubit, seed
):
    """
    Verify that correction restores the encoded state and decoding recovers the input.

    Each seeded input is tested with no error and with a single X error on
    each of the three data qubits.
    """
    rng = np.random.default_rng(seed)

    # Generate a random initial qubit state
    psi = qutip.rand_ket(2, seed=rng)

    # Full system: 3 data qubits and 2 syndrome ancillas
    state = qutip.tensor([psi] + [qutip.basis(2, 0)] * 4)

    # Encode in the computational basis
    qc_encode = code.encode_circuit(data_qubits)
    state = qc_encode.run(state)

    # Exclude the ancillas because they may retain the measured syndrome.
    reduced_after_encoding = state.ptrace(data_qubits)

    # Inject a single bit-flip error, if specified
    if error_qubit is not None:
        qc_error = QubitCircuit(num_qubits=5)
        qc_error.add_gate(X, targets=[error_qubit])
        state = qc_error.run(state)

    # Syndrome measurement and X correction
    qc_correct = code.syndrome_and_correction_circuit(data_qubits, syndrome_qubits)
    state = qc_correct.run(state)

    # The decoder can recover the logical qubit even if correction is skipped,
    # so check the full data register before decoding.
    reduced_after_correction = state.ptrace(data_qubits)
    correction_fidelity = qutip.fidelity(
        reduced_after_encoding, reduced_after_correction
    )
    assert (
        correction_fidelity > 0.99
    ), f"Fidelity after correction too low: {correction_fidelity:.4f}"

    # Decode to recover the original logical state
    qc_decode = code.decode_circuit(data_qubits)
    state = qc_decode.run(state)

    # Extract the logical state from qubit 0
    final = state.ptrace(0)
    fidelity = qutip.fidelity(psi, final)

    assert fidelity > 0.99, (
        f"Failed on random seed {seed} on error qubit {error_qubit}. "
        f"Fidelity: {fidelity:.4f}"
    )
