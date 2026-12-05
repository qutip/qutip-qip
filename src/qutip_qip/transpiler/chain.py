from qutip_qip.circuit import QubitCircuit
from qutip_qip.operations import gates as std


def to_chain_structure(qc: QubitCircuit, setup="linear"):
    """
    Method to resolve 2 qubit gates with non-adjacent control/s or target/s
    in terms of gates with adjacent interactions for linear/circular spin
    chain system.

    Parameters
    ----------
    qc : :class:`.QubitCircuit`
        The circular spin chain circuit to be resolved

    setup: Boolean
        Linear of Circular spin chain setup

    Returns
    -------
    qc : :class:`.QubitCircuit`
        Returns QubitCircuit of resolved gates for the qubit circuit in the
        desired basis.
    """
    # FIXME This huge block has been here for a long time.
    # It could be moved to the new compiler section and carefully
    # split into smaller pieces.
    N = qc.num_qubits
    qc_t = QubitCircuit(N, num_cbits=qc.num_creg)
    qc_t.add_global_phase(qc.global_phase)
    swap_gates = [
        std.SWAP,
        std.ISWAP,
        std.SQRTISWAP,
        std.SQRTSWAP,
        std.BERKELEY,
        std.SWAPALPHA,
    ]

    for circ_instruction in qc.instructions:
        gate = circ_instruction.op
        qubits = circ_instruction.qreg
        cbits = circ_instruction.creg

        if gate in [std.CX, std.CSIGN, std.CZ]:
            start = min([qubits[0], qubits[1]])
            end = max([qubits[0], qubits[1]])

            if setup == "linear" or (setup == "circular" and (end - start) <= N // 2):
                i = start
                while i < end:
                    if start + end - i - i == 1 and (end - start + 1) % 2 == 0:
                        # Apply required gate if control and target are
                        # adjacent to each other, provided |control-target|
                        # is even.
                        if end == qubits[0]:
                            qc_t.add_gate(gate, targets=[i], controls=[i + 1])
                        else:
                            qc_t.add_gate(gate, targets=[i + 1], controls=[i])

                    elif start + end - i - i == 2 and (end - start + 1) % 2 == 1:
                        # Apply a swap between i and its adjacent gate,
                        # then the required gate if and then another swap
                        # if control and target have one qubit between
                        # them, provided |control-target| is odd.
                        qc_t.add_gate(std.SWAP, targets=[i, i + 1])
                        if end == qubits[0]:
                            qc_t.add_gate(gate, targets=[i + 1], controls=[i + 2])
                        else:
                            qc_t.add_gate(gate, targets=[i + 2], controls=[i + 1])
                        qc_t.add_gate(std.SWAP, targets=[i, i + 1])
                        i += 1

                    else:
                        # Swap the target/s and/or control with their
                        # adjacent qubit to bring them closer.
                        qc_t.add_gate(std.SWAP, targets=[i, i + 1])
                        qc_t.add_gate(
                            std.SWAP,
                            targets=[start + end - i - 1, start + end - i],
                        )
                    i += 1

            elif (end - start) < N - 1:
                """
                If the resolving has to go backwards, the path is first
                mapped to a separate circuit and then copied back to the
                original circuit.
                """

                temp = QubitCircuit(N - end + start + 1)
                i = 0
                while i < (N - end + start):
                    if N + start - end - i - i == 1 and (N - end + start + 1) % 2 == 0:
                        if end == qubits[0]:
                            temp.add_gate(gate, targets=[i], controls=[i + 1])
                        else:
                            temp.add_gate(gate, targets=[i + 1], controls=[i])

                    elif (
                        N + start - end - i - i == 2 and (N - end + start + 1) % 2 == 1
                    ):
                        temp.add_gate(std.SWAP, targets=[i, i + 1])
                        if end == qubits[0]:
                            temp.add_gate(gate, targets=[i + 2], controls=[i + 1])
                        else:
                            temp.add_gate(gate, targets=[i + 1], controls=[i + 2])
                        temp.add_gate(std.SWAP, targets=[i, i + 1])
                        i += 1

                    else:
                        temp.add_gate(std.SWAP, targets=[i, i + 1])
                        temp.add_gate(
                            std.SWAP,
                            targets=[
                                N + start - end - i - 1,
                                N + start - end - i,
                            ],
                        )
                    i += 1

                j = 0

                for circ_instruction in temp.instructions:
                    gate = circ_instruction.op
                    qubits = circ_instruction.qreg

                    if j < N - end - 2:
                        if gate in [std.CX, std.CSIGN, std.CZ]:
                            qc_t.add_gate(
                                gate,
                                targets=end + qubits[1],
                                controls=end + qubits[0],
                            )
                        else:
                            qc_t.add_gate(
                                gate,
                                targets=[
                                    (end + qubits[0]) % N,
                                    (end + qubits[1]) % N,
                                ],
                            )
                    elif j == N - end - 2:
                        if gate in [std.CX, std.CSIGN, std.CZ]:
                            qc_t.add_gate(
                                gate,
                                targets=end + qubits[1],
                                controls=(end + qubits[0]) % N,
                            )
                        else:
                            qc_t.add_gate(
                                gate,
                                targets=[
                                    end + qubits[0],
                                    (end + qubits[1]) % N,
                                ],
                            )
                    else:
                        if gate in [std.CX, std.CSIGN, std.CZ]:
                            qc_t.add_gate(
                                gate,
                                targets=(end + qubits[1]) % N,
                                controls=(end + qubits[0]) % N,
                            )
                        else:
                            qc_t.add_gate(
                                gate,
                                targets=[
                                    (end + qubits[0]) % N,
                                    (end + qubits[1]) % N,
                                ],
                            )
                    j = j + 1

            elif (end - start) == N - 1:
                qc_t.add(gate, qubits)

        elif gate in swap_gates:
            start = min(qubits)
            end = max(qubits)

            if setup == "linear" or (setup == "circular" and (end - start) <= N // 2):
                i = start
                while i < end:
                    if start + end - i - i == 1 and (end - start + 1) % 2 == 0:
                        qc_t.add_gate(gate, targets=[i, i + 1])

                    elif (start + end - i - i) == 2 and (end - start + 1) % 2 == 1:
                        qc_t.add_gate(std.SWAP, targets=[i, i + 1])
                        qc_t.add_gate(gate, targets=[i + 1, i + 2])
                        qc_t.add_gate(std.SWAP, targets=[i, i + 1])
                        i += 1

                    else:
                        qc_t.add_gate(std.SWAP, targets=[i, i + 1])
                        qc_t.add_gate(
                            std.SWAP,
                            targets=[start + end - i - 1, start + end - i],
                        )
                    i += 1

            else:
                temp = QubitCircuit(N - end + start + 1)
                i = 0
                while i < (N - end + start):
                    if N + start - end - i - i == 1 and (N - end + start + 1) % 2 == 0:
                        temp.add_gate(gate, targets=[i, i + 1])

                    elif (
                        N + start - end - i - i == 2 and (N - end + start + 1) % 2 == 1
                    ):
                        temp.add_gate(std.SWAP, targets=[i, i + 1])
                        temp.add_gate(gate, targets=[i + 1, i + 2])
                        temp.add_gate(std.SWAP, targets=[i, i + 1])
                        i += 1

                    else:
                        temp.add_gate(std.SWAP, targets=[i, i + 1])
                        temp.add_gate(
                            std.SWAP,
                            targets=[
                                N + start - end - i - 1,
                                N + start - end - i,
                            ],
                        )
                    i += 1

                j = 0

                for circ_instruction in temp.instructions:
                    gate = circ_instruction.op
                    qubits = circ_instruction.qreg

                    if j < N - end - 2:
                        qc_t.add_gate(
                            gate,
                            targets=[end + qubits[0], end + qubits[1]],
                        )
                    elif j == N - end - 2:
                        qc_t.add_gate(
                            gate,
                            targets=[
                                (end + qubits[0]) % N,
                                (end + qubits[1]) % N,
                            ],
                        )
                    else:
                        qc_t.add_gate(
                            gate,
                            targets=[
                                (end + qubits[0]) % N,
                                (end + qubits[1]) % N,
                            ],
                        )
                    j = j + 1

        else:
            # This gate can be general quantum operations such as measurement.
            qc_t.add(
                gate,
                qubits,
                cbits,
            )

    return qc_t
