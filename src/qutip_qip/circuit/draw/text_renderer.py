"""
Module for rendering a quantum circuit in text format.
"""

from math import ceil

from qutip_qip.circuit import QubitCircuit
from qutip_qip.circuit.draw import BaseRenderer, StyleConfig
from qutip_qip.circuit.draw._control_flow import instructions_with_classical_controls
from qutip_qip.operations import Measurement, Unitary
from qutip_qip.operations import gates as std


class TextRenderer(BaseRenderer):
    """
    A class to render a quantum circuit in text format.
    """

    def __init__(self, qc: QubitCircuit, **style) -> None:
        # user defined style
        style = {} if style is None else style
        style["gate_margin"] = 0
        self.style = StyleConfig(**style)

        super().__init__(self.style)
        self._bloq = qc.to_bloq()
        self._qwires = self._bloq.num_qreg
        self._cwires = self._bloq.num_creg
        self._layer_list = [[] for _ in range(self._qwires + self._cwires)]

        self._render_strs = {
            "top_frame": ["  "] * (self._qwires + self._cwires),
            "mid_frame": ["──"] * self._qwires + ["══"] * self._cwires,
            "bot_frame": ["  "] * (self._qwires + self._cwires),
        }

    def _adjust_layer_pad(self, wire_list: list[int], xskip: int) -> None:
        """
        Adjust the layers by filling the empty spaces with respective characters
        """

        for wire in wire_list:
            self._render_strs["top_frame"][wire] += " " * (
                xskip - len(self._render_strs["top_frame"][wire])
            )
            self._render_strs["bot_frame"][wire] += " " * (
                xskip - len(self._render_strs["bot_frame"][wire])
            )
            if wire < self._qwires:
                self._render_strs["mid_frame"][wire] += "─" * (
                    xskip - len(self._render_strs["mid_frame"][wire])
                )
            else:
                self._render_strs["mid_frame"][wire] += "═" * (
                    xskip - len(self._render_strs["mid_frame"][wire])
                )

    def _add_wire_labels(self) -> None:
        """
        Add wire labels to the circuit
        """

        if self.style.wire_label is None:
            default_labels = [f"q{i}" for i in range(self._qwires)] + [
                f"c{i}" for i in range(self._cwires)
            ]
        else:
            default_labels = (
                self.style.wire_label[self._cwires :]
                + self.style.wire_label[: self._cwires]
            )

        max_label_len = max([len(label) for label in default_labels])
        for i, label in enumerate(default_labels):
            self._render_strs["mid_frame"][i] = (
                f" {label} "
                + " " * (max_label_len - len(label))
                + ":"
                + self._render_strs["mid_frame"][i]
            )

            update_len = len(self._render_strs["mid_frame"][i])
            self._render_strs["top_frame"][i] = " " * update_len
            self._render_strs["bot_frame"][i] = " " * update_len

            self._layer_list[i].append(update_len)

    def _draw_singleq_gate(self, gate_name: str) -> tuple[tuple[str, str, str], int]:
        """
        Draw a single qubit gate

        Parameters
        ----------
        gate : Gate
            The gate to be drawn.

        Returns
        -------
        tuple
            The parts of the gate to be drawn. The parts are the top_frame, mid_frame, and bot_frame.
        int
            The width of the gate.
        """

        lid_seg = "─" * (ceil(self.style.gate_pad) * 2 + len(gate_name))
        pad = " " * ceil(self.style.gate_pad)

        top_frame = f" ┌{lid_seg}┐ "
        mid_frame = f"─┤{pad}{gate_name}{pad}├─"
        bot_frame = f" └{lid_seg}┘ "

        # check for equal part lengths
        assert len(top_frame) == len(mid_frame) == len(bot_frame)

        return (top_frame, mid_frame, bot_frame), len(top_frame)

    def _draw_multiq_gate(
        self,
        gate: Unitary | type[Unitary],
        gate_text: str,
        targets: list[int],
        controls: list[int],
        cbits: list[int],
    ) -> tuple[tuple[str, str, str, str, str], int]:
        """
        Draw a multi qubit gate

        Parameters
        ----------
        gate : Gate
            The gate to be drawn.

        Returns
        -------
        tuple
            The parts of the gate to be drawn.
            i.e. the top_frame, mid_frame, mid_connect, mid_connect_label, and bot_frame.
        int
            The width of the gate.
        """

        lid_seg = "─" * (ceil(self.style.gate_pad) * 2 + len(gate_text))
        pad = " " * ceil(self.style.gate_pad)

        top_frame = f" ┌{lid_seg}┐ "
        bot_frame = f" └{lid_seg}┘ "
        mid_frame = f" │{pad}{' ' * len(gate_text)}{pad}│ "
        mid_connect = f"─┤{pad}{' ' * len(gate_text)}{pad}├─"
        mid_connect_label = f"─┤{pad}{gate_text}{pad}├─"
        mid_index = len(bot_frame) // 2

        sorted_targets = sorted(targets)
        # Adjust top_frame or bottom if there is a control wire
        if gate.is_controlled:
            sorted_controls = sorted(controls)
            top_frame = (
                (top_frame[:mid_index] + "┴" + top_frame[mid_index + 1 :])
                if sorted_controls[-1] > sorted_targets[0]
                else top_frame
            )
            bot_frame = (
                (bot_frame[:mid_index] + "┬" + bot_frame[mid_index + 1 :])
                if sorted_controls[0] < sorted_targets[-1]
                else bot_frame
            )

        # The classical wires are below every qubit, so the bridge to them
        # leaves this box only when no control sits below it.
        if len(cbits) != 0 and min([*targets, *controls]) in targets:
            bot_frame = bot_frame[:mid_index] + "╥" + bot_frame[mid_index + 1 :]

        # check for equal part lengths
        assert (
            len(top_frame)
            == len(mid_frame)
            == len(bot_frame)
            == len(mid_connect)
            == len(mid_connect_label)
        )

        return (
            top_frame,
            mid_frame,
            mid_connect,
            mid_connect_label,
            bot_frame,
        ), len(top_frame)

    def _draw_measurement_gate(self, qubits, cbits) -> tuple[tuple[str, str, str], int]:
        """
        Draw a measurement gate
        """

        parts, width = self._draw_singleq_gate("M")
        top_frame, mid_frame, bot_frame = parts

        # adjust top_frame or bottom according the placement of the classical wire
        mid_index = len(bot_frame) // 2
        if cbits[0] + self._qwires > qubits[0]:
            bot_frame = bot_frame[:mid_index] + "╥" + bot_frame[mid_index + 1 :]
        else:
            top_frame = top_frame[:mid_index] + "╨" + top_frame[mid_index + 1 :]

        return (top_frame, mid_frame, bot_frame), width

    def _update_cbridge(
        self,
        qubits,
        cbits,
        wire_list: list[int],
        width: int,
        is_arrow: bool = True,
        open_cbits: tuple[int, ...] = (),
        comparisons: dict[int, str] | None = None,
    ) -> None:
        """
        Update the render strings for the control bridge

        Parameters
        ----------
        wire_list : list
            The list of control wires the gate is acting on and all the wires in between.

        xskip : float
            The horizontal value for getting to requested layer.

        width : int
            The width of the gate.
        """

        bar_conn = " " * (width // 2) + "║" + " " * (width // 2 - 1)
        mid_bar_conn = "─" * (width // 2) + "║" + "─" * (width // 2 - 1)
        mid_bar_classical_conn = "═" * (width // 2) + "║" + "═" * (width // 2 - 1)
        classical_wire = list(map(lambda x: x + self._qwires, cbits))
        classical_wire.sort()
        comparisons = comparisons or {}

        for wire in wire_list:
            if wire == qubits[0]:
                continue
            if wire in classical_wire:
                cbit = wire - self._qwires
                if is_arrow:
                    mark = "╩"
                elif cbit in open_cbits:
                    mark = "□"
                else:
                    mark = "█"
                classical_conn = "═" * (width // 2) + mark + "═" * (width // 2 - 1)

                # The bridge ends at its lowest mark, and a comparison symbol
                # goes right under its mark.
                below_mark = " " if wire == classical_wire[0] else "║"
                below_mark = comparisons.get(cbit, below_mark)

                self._render_strs["top_frame"][wire] += bar_conn
                self._render_strs["mid_frame"][wire] += classical_conn
                self._render_strs["bot_frame"][wire] += bar_conn.replace(
                    "║", below_mark
                )
            else:
                self._render_strs["top_frame"][wire] += bar_conn
                self._render_strs["bot_frame"][wire] += bar_conn

                # check if the non-store wire is a classical wire or not
                if wire > self._qwires:
                    self._render_strs["mid_frame"][wire] += mid_bar_classical_conn
                else:
                    self._render_strs["mid_frame"][wire] += mid_bar_conn

    def _update_singleq(self, wire_list, parts) -> None:
        """
        Update the render strings for single qubit gates
        """
        top_frame, mid_frame, bot_frame = parts
        for wire in wire_list:
            self._render_strs["top_frame"][wire] += top_frame
            self._render_strs["mid_frame"][wire] += mid_frame
            self._render_strs["bot_frame"][wire] += bot_frame

    def _update_target_multiq(
        self, targets: list[int], wire_list: list[int], parts: list[str]
    ) -> None:
        """
        Update the render strings for part of the multi qubit gate drawn on the target wires.

        Parameters
        ----------
        gate : Gate
            The gate to be drawn.

        wire_list : list
            The list of target wires the gate is acting on and all the wires in between.

        xskip : float
            The horizontal value for getting to requested layer.

        parts : tuple
            The parts of the gate to be drawn.
        """

        top_frame, mid_frame, mid_connect, mid_connect_label, bot_frame = parts

        for i, wire in enumerate(wire_list):
            if len(targets) == 1:
                self._render_strs["top_frame"][wire] += top_frame
                self._render_strs["mid_frame"][wire] += mid_connect_label
                self._render_strs["bot_frame"][wire] += bot_frame
            elif i == 0 and wire in targets:
                self._render_strs["top_frame"][wire] += mid_frame
                self._render_strs["mid_frame"][wire] += mid_connect_label
                self._render_strs["bot_frame"][wire] += bot_frame
            elif i == len(wire_list) - 1 and wire in targets:
                self._render_strs["top_frame"][wire] += top_frame
                self._render_strs["mid_frame"][wire] += mid_connect
                self._render_strs["bot_frame"][wire] += mid_frame
            else:
                self._render_strs["top_frame"][wire] += mid_frame
                self._render_strs["mid_frame"][wire] += mid_frame
                self._render_strs["bot_frame"][wire] += mid_frame

    def _update_qbridge(
        self,
        gate: Unitary | type[Unitary],
        targets: list[int],
        controls: list[int],
        wire_list_control: list[int],
        width: int,
        is_top: bool,
        below_lowest_control: str = " ",
    ) -> None:
        """
        Update the render strings for part of the multi qubit gate drawn on the control wires.

        Parameters
        ----------
        gate : Gate
            The gate to be drawn.

        wire_list_control : list
            The list of control wires the gate is acting on and all the wires in between.

        xskip : float
            The horizontal value for getting to requested layer.

        width : int
            The width of the gate.

        is_top_closer : bool
            If the top of the gate is closer to the first control wires.
        """

        bar_conn = " " * (width // 2) + "│" + " " * (width // 2 - 1)
        mid_bar_conn = "─" * (width // 2) + "│" + "─" * (width // 2 - 1)
        node_conn = "─" * (width // 2) + "█" + "─" * (width // 2 - 1)

        for wire in wire_list_control:
            if wire not in targets:
                if wire in controls:
                    # check if the control wire is the first or last control wire.
                    # used in cases of multiple control wires
                    if wire == wire_list_control[0] or wire == wire_list_control[-1]:
                        self._render_strs["mid_frame"][wire] += node_conn
                        self._render_strs["top_frame"][wire] += (
                            bar_conn if not is_top else " " * len(bar_conn)
                        )
                        self._render_strs["bot_frame"][wire] += (
                            bar_conn
                            if is_top
                            else bar_conn.replace("│", below_lowest_control)
                        )
                    else:
                        self._render_strs["top_frame"][wire] += bar_conn
                        self._render_strs["mid_frame"][wire] += node_conn
                        self._render_strs["bot_frame"][wire] += bar_conn
                else:
                    self._render_strs["top_frame"][wire] += bar_conn
                    self._render_strs["mid_frame"][wire] += mid_bar_conn
                    self._render_strs["bot_frame"][wire] += bar_conn

    def _update_swap_gate(
        self, wire_list: list[int], below_lowest_mark: str = " "
    ) -> None:
        """
        Update the render strings for the SWAP gate
        """

        width = 4 * ceil(self.style.gate_pad) + 1
        cross_conn = "─" * (width // 2) + "╳" + "─" * (width // 2)
        bar_conn = " " * (width // 2) + "│" + " " * (width // 2)
        mid_bar_conn = "─" * (width // 2) + "│" + "─" * (width // 2)

        for wire in wire_list:
            if wire == wire_list[-1]:
                self._render_strs["top_frame"][wire] += " " * len(bar_conn)
                self._render_strs["mid_frame"][wire] += cross_conn
                self._render_strs["bot_frame"][wire] += bar_conn
            elif wire == wire_list[0]:
                self._render_strs["top_frame"][wire] += bar_conn
                self._render_strs["mid_frame"][wire] += cross_conn
                self._render_strs["bot_frame"][wire] += bar_conn.replace(
                    "│", below_lowest_mark
                )
            else:
                self._render_strs["top_frame"][wire] += bar_conn
                self._render_strs["mid_frame"][wire] += mid_bar_conn
                self._render_strs["bot_frame"][wire] += bar_conn

    def layout(self) -> None:
        """
        Layout the circuit
        """
        self._add_wire_labels()
        instructions = instructions_with_classical_controls(self._bloq)

        for op_instruction, filled_controls, open_controls, comparisons in instructions:
            op = op_instruction.op
            qubits = list(op_instruction.qreg)
            cbits = list(op_instruction.creg)

            # generate the parts, width and wire_list for the gates
            if isinstance(op, Measurement):
                wire_list = list(range(qubits[0] + 1)) + list(
                    range(
                        cbits[0] + self._qwires,
                        self._qwires + self._cwires,
                    )
                )
                parts, width = self._draw_measurement_gate(qubits, cbits)

            elif isinstance(op, Unitary):
                cbits = tuple(sorted({*cbits, *filled_controls, *open_controls}))
                gate = op
                gate_text = gate.name
                targets = qubits
                controls = []

                if gate.is_controlled:
                    controls = qubits[: gate.num_ctrl_qreg]
                    targets = qubits[gate.num_ctrl_qreg :]

                # if gate.is_parametric and gate.arg_label is not None:
                #     gate_text = gate.arg_label

                sorted_targets = sorted(targets)
                gate_wires = sorted(targets + controls)
                gate_span = list(range(gate_wires[0], gate_wires[-1] + 1))
                wire_list = gate_span

                bridge_wires = []
                below_gate = " "
                if len(cbits) != 0:
                    bridge_wires = list(range(gate_wires[0])) + list(
                        range(cbits[0] + self._qwires, self._qwires + self._cwires)
                    )
                    below_gate = "║"
                    wire_list = sorted(gate_span + bridge_wires)

                if gate == std.SWAP:
                    width = 4 * ceil(self.style.gate_pad) + 1
                else:
                    parts, width = self._draw_multiq_gate(
                        gate, gate_text, targets, controls, cbits
                    )

            # update the render strings for the operation
            layer = max(len(self._layer_list[i]) for i in wire_list)
            xskip = self._get_xskip(wire_list, layer)
            self._adjust_layer_pad(wire_list, xskip)
            self._manage_layers(width, wire_list, layer, xskip)

            if isinstance(op, Measurement):
                self._update_singleq(qubits, parts)
                self._update_cbridge(qubits, cbits, wire_list, width)

            elif isinstance(op, Unitary):
                if gate == std.SWAP:
                    self._update_swap_gate(gate_span, below_gate)
                else:
                    self._update_target_multiq(
                        targets,
                        list(range(sorted_targets[0], sorted_targets[-1] + 1)),
                        parts,
                    )

                    if gate.is_controlled:
                        sorted_controls = sorted(controls)

                        # check if there is control wire above the gate top
                        is_top = sorted_controls[-1] > sorted_targets[0]
                        is_bot = sorted_controls[0] < sorted_targets[-1]

                        if is_top:
                            self._update_qbridge(
                                gate,
                                targets,
                                controls,
                                list(
                                    range(
                                        sorted_targets[-1],
                                        sorted_controls[-1] + 1,
                                    )
                                ),
                                width,
                                is_top,
                            )

                        if is_bot:
                            self._update_qbridge(
                                gate,
                                targets,
                                controls,
                                list(
                                    range(
                                        sorted_controls[0],
                                        sorted_targets[-1] + 1,
                                    )
                                ),
                                width,
                                not is_bot,
                                below_gate,
                            )

                if len(cbits) != 0:
                    self._update_cbridge(
                        targets,
                        cbits,
                        bridge_wires,
                        width,
                        is_arrow=False,
                        open_cbits=open_controls,
                        comparisons=comparisons,
                    )

        max_layer_len = max(sum(layer) for layer in self._layer_list)
        self._adjust_layer_pad(
            list(range(self._qwires + self._cwires)),
            max_layer_len + self.style.end_wire_ext,
        )
        self.print_circuit()

    def print_circuit(self) -> None:
        """
        Print the circuit
        """

        for i in range(self._qwires - 1, -1, -1):
            print(self._render_strs["top_frame"][i])
            print(self._render_strs["mid_frame"][i])
            print(self._render_strs["bot_frame"][i])

        for i in range(self._qwires + self._cwires - 1, self._qwires - 1, -1):
            print(self._render_strs["top_frame"][i])
            print(self._render_strs["mid_frame"][i])
            print(self._render_strs["bot_frame"][i])

    def save(self, filename: str) -> None:
        """
        Save the circuit to a file

        Parameters
        ----------
        filename : str
            The name of the file to save the circuit to.
        """

        if not filename.endswith(".txt"):
            filename += ".txt"

        with open(filename, "w", encoding="utf-8") as file:
            for i in range(self._qwires - 1, -1, -1):
                file.write(self._render_strs["top_frame"][i] + "\n")
                file.write(self._render_strs["mid_frame"][i] + "\n")
                file.write(self._render_strs["bot_frame"][i] + "\n")

            for i in range(self._qwires + self._cwires - 1, self._qwires - 1, -1):
                file.write(self._render_strs["top_frame"][i] + "\n")
                file.write(self._render_strs["mid_frame"][i] + "\n")
                file.write(self._render_strs["bot_frame"][i] + "\n")
