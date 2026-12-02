import os
import sys
import shutil
import tempfile
import warnings
import subprocess
import collections
from typing import Callable

from qutip_qip.circuit import QubitCircuit
from qutip_qip.circuit.draw._control_flow import instructions_with_classical_controls
from qutip_qip.operations import gates as std

_COMPARISON_MACROS = {"≠": r"\neq", "≥": r"\geq", "≤": r"\leq"}
from qutip_qip.operations import Measurement, Unitary


# As a general note wherever you see {{}} in a python rf string that represents a {}
# , since {} is used for eval in python f strings.
class TeXRenderer:
    """
    Class to render the circuit in latex format.
    """

    # TODO add the documentation

    def __init__(self, qc: QubitCircuit):

        self._bloq = qc.to_bloq()
        self.num_qubits = self._bloq.num_qreg
        self.num_cbits = self._bloq.num_creg
        self.input_states = qc.input_states
        self.reverse_states = qc.reverse_states

        self._latex_template = r"""
        \documentclass[border=3pt]{standalone}
        \usepackage[braket]{qcircuit}
        \begin{document}
        \Qcircuit @C=1cm @R=1cm {
        %s}
        \end{document}
        """

        self._pdflatex = self._find_system_command(["pdflatex"])
        self._pdfcrop = self._find_system_command(["pdfcrop"])

    def _gate_label(self, gate) -> str:
        gate_label = gate.latex_str
        # if gate.is_parametric and gate.arg_label is not None:
        #     return rf"{gate_label}({gate.arg_label})"
        return rf"{gate_label}"

    def latex_code(self) -> str:
        """
        Generate the latex code for the circuit.

        Returns
        -------
        code: str
            The latex code for the circuit.
        """

        rows = []
        col = []
        instructions = instructions_with_classical_controls(self._bloq)

        for op_instruction, filled_controls, open_controls, comparisons in instructions:
            op = op_instruction.op
            qubits = op_instruction.qreg
            cbits = op_instruction.creg

            if isinstance(op, Unitary):
                cbits = tuple(sorted({*cbits, *filled_controls, *open_controls}))
                gate = op
                targets = qubits
                controls = []

                if gate.is_controlled:
                    controls = qubits[: gate.num_ctrl_qreg]
                    targets = qubits[gate.num_ctrl_qreg :]

                col = []
                _swap_processing = False

                for n in range(self.num_qubits + self.num_cbits):
                    if targets and n in targets:
                        if len(targets) > 1:
                            if gate == std.SWAP:
                                if _swap_processing:
                                    col.append(r" \qswap \qw")
                                    continue
                                distance = abs(targets[1] - targets[0])

                                if self.reverse_states:
                                    distance = -distance
                                col.append(rf" \qswap \qwx[{distance}] \qw")
                                _swap_processing = True

                            elif (self.reverse_states and n == max(targets)) or (
                                not self.reverse_states and n == min(targets)
                            ):
                                # Python automatically concatenates adjacent string literals
                                # No new line is added in the process
                                col.append(
                                    rf" \multigate{{{len(targets) - 1}}}"
                                    rf"{{{self._gate_label(gate)}}} "
                                )
                            else:
                                col.append(rf" \ghost{{{self._gate_label(gate)}}} ")

                        elif gate == std.CX:
                            col.append(r" \targ ")
                        elif gate == std.CY:
                            col.append(r" \targ ")
                        elif gate == std.CZ:
                            col.append(r" \targ ")
                        elif gate == std.CS:
                            col.append(r" \targ ")
                        elif gate == std.CT:
                            col.append(r" \targ ")
                        elif gate == std.TOFFOLI:
                            col.append(r" \targ ")
                        else:
                            col.append(rf" \gate{{{self._gate_label(gate)}}} ")

                    elif n in controls:
                        control_tag = (-1 if self.reverse_states else 1) * (
                            targets[0] - n
                        )
                        col.append(rf" \ctrl{{{control_tag}}} ")

                    elif len(cbits) and (n - self.num_qubits) in cbits:
                        control_tag = (-1 if self.reverse_states else 1) * (
                            targets[0] - n
                        )
                        cbit = n - self.num_qubits
                        control = r"\ctrlo" if cbit in open_controls else r"\ctrl"
                        cell = rf" {control}{{{control_tag}}} "

                        if cbit in comparisons:
                            symbol = comparisons[cbit]
                            symbol = _COMPARISON_MACROS.get(symbol, symbol)
                            # Drops the symbol beside the mark, clear of the bridge.
                            cell += (
                                r'\POS ="i","i"+<.7em,-.7em> '
                                rf'*{{\scriptstyle {symbol}}},"i" '
                            )
                        col.append(cell)

                    else:
                        col.append(r" \qw ")

            elif isinstance(op, Measurement):
                col = []

                for n in range(self.num_qubits + self.num_cbits):
                    if n in qubits:
                        col.append(r" \meter")
                    elif (n - self.num_qubits) == cbits[0]:
                        sgn = 1 if self.reverse_states else -1
                        store_tag = sgn * (n - qubits[0])
                        col.append(rf" \qw \cwx[{store_tag}] ")
                    else:
                        col.append(r" \qw ")

            col.append(r" \qw ")
            rows.append(col)

        input_states_quantum = [
            r"\lstick{\ket{" + x + "}}" if x is not None else ""
            for x in self.input_states[: self.num_qubits]
        ]
        input_states_classical = [
            r"\lstick{" + x + "}" if x is not None else ""
            for x in self.input_states[self.num_qubits :]
        ]
        input_states = input_states_quantum + input_states_classical

        code = ""
        n_iter = (
            reversed(range(self.num_qubits + self.num_cbits))
            if self.reverse_states
            else range(self.num_qubits + self.num_cbits)
        )
        for n in n_iter:
            code += rf" & {input_states[n]}"
            for row in rows:
                code += rf" & {row[n]}"
            code += r" & \qw \\ " + "\n"

        return self._latex_template % code

    def raw_img(self, file_type: str = "png", dpi: int = 100) -> bytes:
        return self.image_from_latex(self.latex_code(), file_type, dpi)

    @classmethod
    def _run_command(self, command: str, *args, **kwargs):
        """
        Run a command with stdout explicitly thrown away, raising
        `RuntimeError` with the system error message
        if the command returned a non-zero exit code.
        """
        try:
            return subprocess.run(
                command,
                *args,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                **kwargs,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(e.stderr.decode(sys.stderr.encoding)) from None

    def _force_remove(self, filenames: list[str]) -> None:
        """`rm -f`: try to remove a file, ignoring errors if it doesn't exist."""
        for filename in filenames:
            try:
                os.remove(filename)
            except FileNotFoundError:
                pass

    @classmethod
    def _test_convert_is_imagemagick(self) -> bool:
        """
        Test to see if the `convert` command behaves like we'd expect ImageMagick
        to.  On Windows if ImageMagick is not installed then `convert` may refer to
        a system utility.
        """
        try:
            # TODO Replace with `capture_output`
            # Don't use `capture_output` because we're still supporting Python 3.6
            process = subprocess.run(
                ("convert", "-version"),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            return "imagemagick" in process.stdout.decode("utf-8").lower()
        except FileNotFoundError:
            return False

    @staticmethod
    def _find_system_command(names: list[str]) -> str | None:
        """
        Given a list of possible system commands (as strings), return the first one
        which has a locatable executable form, or `None` if none of them do.  We
        also check some special cases of shadowing (e.g. ImageMagick 6's `convert`
        is also a Windows system utility) to try and catch false-positives.
        """
        for name in names:
            if shutil.which(name) is not None:
                is_valid = _SPECIAL_CASES.get(name, lambda: True)()
                if is_valid:
                    return name
        return None

    def _crop_pdf(self, filename: str) -> None:
        if self._pdfcrop is not None:
            """Crop the pdf file `filename` in place."""
            temporary = ".tmp." + filename
            self._run_command((self._pdfcrop, filename, temporary))
            # Windows does not allow renaming to an existing file (but unix does).
            self._force_remove(filename)
            os.rename(temporary, filename)
        else:
            # Warn, but do not raise - we can recover from a failed crop.
            warnings.warn(
                "Could not locate system 'pdfcrop':"
                " image output may have additional margins."
            )

    @staticmethod
    def _convert_pdf(file_stem: str, dpi: int | None = None) -> bytes:
        """
        'Convert' to pdf: since LaTeX outputs a PDF file, there's nothing to do.
        """
        if dpi is not None:
            warnings.warn("argument dpi is ignored for pdf output.")
        with open(file_stem + ".pdf", "rb") as file:
            return file.read()

    @classmethod
    def _make_converter(self, configuration: dict) -> Callable[[str, int], str | bytes]:
        """
        Create the actual conversion function of signature
            file_stem: str -> 'T,
        where 'T is data in the format to be converted to.
        """
        which = self._find_system_command(configuration.executables)
        if which is None:
            return None
        mode = "rb" if configuration.binary else "r"

        def converter(file_stem: str, dpi: int = 100) -> str:
            """
            Convert a file located in the current directory named `<file_stem>.pdf`
            to an image format with the name `<file_stem>.xxx`, where `xxx` is
            converter-dependent.

            Parameters
            ----------
            file_stem : str
                The basename of the PDF file to be converted.
            dpi : int/float
                Image density in dots per inch. Ignored for SVG.
            """
            in_file = file_stem + ".pdf"
            out_file = file_stem + "." + configuration.file_type

            if "-density" in configuration.arguments:
                arguments = list(configuration.arguments)
                arguments[arguments.index("-density") + 1] = str(dpi)
            else:
                arguments = configuration.arguments

            self._run_command((which, *arguments, in_file, out_file))
            with open(out_file, mode) as file:
                return file.read()

        return converter

    def image_from_latex(
        self, code: str, file_type: str = "png", dpi: int = 100
    ) -> str | bytes:
        """
        Convert the LaTeX `code` into an image format, defined by the
        `file_type`.  Returns a string or bytes object, depending on whether
        the requested type is textual (e.g. svg) or binary (e.g. png).  The
        known file types are in keys in this module's `CONVERTERS` dictionary.

        Parameters
        ----------
        code: str
            LaTeX code representing the circuit to be converted.

        file_type: str ("png")
            The file type that the image should be returned in.


        Returns
        -------
        image: str or bytes
            An encoded version of the image.  Whether the output type is str or
            bytes depends on whether the requested image format is textual or
            binary.
        """
        if self._pdflatex is not None:
            filename = "qcirc"  # Arbitrary and internal.
            # We do all the image conversion in a temporary directory to prevent
            # leftover files if something goes wrong (or we get a
            # KeyboardInterrupt) during conversion.
            previous_dir = os.getcwd()
            with tempfile.TemporaryDirectory() as temporary_dir:
                try:
                    os.chdir(temporary_dir)
                    with open(filename + ".tex", "w") as file:
                        file.write(code)

                    try:
                        self._run_command(
                            (
                                self._pdflatex,
                                "-interaction",
                                "batchmode",
                                filename,
                            )
                        )
                    except RuntimeError as e:
                        message = (
                            "pdflatex failed."
                            " Perhaps you do not have it installed, or you are"
                            " missing the LaTeX package 'qcircuit'."
                        )
                        message += (
                            "The latex code is printed below. "
                            "Please try to compile locally using pdflatex:\n" + code
                        )
                        raise RuntimeError(message) from e

                    self._crop_pdf(filename + ".pdf")
                    if file_type in _MISSING_CONVERTERS:
                        dependency = _MISSING_CONVERTERS[file_type]
                        message = "".join(
                            [
                                "Could not find system ",
                                dependency,
                                ".",
                                " Image conversion to '",
                                file_type,
                                "'",
                                " is not available.",
                            ]
                        )
                        raise RuntimeError(message)

                    if file_type not in CONVERTERS:
                        raise ValueError(
                            "".join(["Unknown output format: '", file_type, "'."])
                        )
                    out = CONVERTERS[file_type](filename, dpi)

                finally:
                    # Leave the temporary directory before it is removed (necessary
                    # on Windows, but it doesn't hurt on POSIX).
                    os.chdir(previous_dir)
            return out

        else:
            raise RuntimeError("Could not find system 'pdflatex'.")


# Record type to hold definitions of possible conversions - this is just for
# reading convenience.
_ConverterConfiguration = collections.namedtuple(
    "_ConverterConfiguration",
    ["file_type", "dependency", "executables", "arguments", "binary"],
)
CONVERTERS = {"pdf": TeXRenderer._convert_pdf}
_MISSING_CONVERTERS = {}
_CONVERTER_CONFIGURATIONS = [
    _ConverterConfiguration(
        "png",
        "ImageMagick",
        ["magick", "convert"],
        arguments=("-density", "100"),
        binary=True,
    ),
    _ConverterConfiguration("svg", "pdf2svg", ["pdf2svg"], arguments=(), binary=False),
]
_SPECIAL_CASES = {
    "convert": TeXRenderer._test_convert_is_imagemagick,
}
for configuration in _CONVERTER_CONFIGURATIONS:
    # Make the converter using a higher-order function, because if we defined a
    # function in the loop, it would be easy to later introduce bugs due to
    # leaky closures over loop variables.
    converter = TeXRenderer._make_converter(configuration)
    if converter:
        CONVERTERS[configuration.file_type] = converter
    else:
        _MISSING_CONVERTERS[configuration.file_type] = configuration.dependency
