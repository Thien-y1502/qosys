"""Deterministic, fail-closed OpenQASM 3 subset frontend lowering into qosys.exec.v1 IR."""

from __future__ import annotations

import ast
import math
import re
from typing import Any

from .contract import CONTRACT_VERSION, ContractError, ExecutionRequestV1

_FORBIDDEN_KEYWORDS = frozenset(
    {
        "for",
        "while",
        "if",
        "else",
        "switch",
        "break",
        "continue",
        "return",
        "reset",
        "barrier",
        "defcalgrammar",
        "defcal",
        "cal",
        "box",
        "delay",
        "let",
        "gate",
        "def",
        "extern",
        "const",
        "input",
        "output",
        "qreg",
        "creg",
    }
)

_HEADER_RE = re.compile(r"^OPENQASM\s+([0-9]+(?:\.[0-9]+)?)$")
_INCLUDE_RE = re.compile(r'^include\s+"([^"]+)"$')
_QUBIT_DECL_RE = re.compile(r"^qubit(?:\s*\[\s*(-?\d+)\s*\])?\s+([A-Za-z_][A-Za-z0-9_]*)$")
_BIT_DECL_RE = re.compile(r"^bit(?:\s*\[\s*(-?\d+)\s*\])?\s+([A-Za-z_][A-Za-z0-9_]*)$")
_ONE_Q_GATE_RE = re.compile(r"^(h|x)\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[\s*(-?\d+)\s*\])?$")
_TWO_Q_GATE_RE = re.compile(
    r"^(cx|cz|swap)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(-?\d+)\s*\]\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(-?\d+)\s*\]$"
)
_PARAM_GATE_RE = re.compile(
    r"^(rx|ry|rz)\s*\((.+)\)\s*([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[\s*(-?\d+)\s*\])?$"
)
_WHOLE_MEASURE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*measure\s+([A-Za-z_][A-Za-z0-9_]*)$")
_BIT_MEASURE_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(-?\d+)\s*\]\s*=\s*measure\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(-?\d+)\s*\]$"
)


def _strip_comments(source: str) -> str:
    out: list[str] = []
    i = 0
    n = len(source)
    in_string = False

    while i < n:
        ch = source[i]
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == "/" and i + 1 < n:
            nxt = source[i + 1]
            if nxt == "/":
                i += 2
                while i < n and source[i] != "\n":
                    i += 1
                out.append(" ")
                continue
            if nxt == "*":
                i += 2
                closed = False
                while i + 1 < n:
                    if source[i] == "*" and source[i + 1] == "/":
                        i += 2
                        closed = True
                        break
                    i += 1
                if not closed:
                    raise ContractError("unterminated block comment in OpenQASM 3 source")
                out.append(" ")
                continue

        out.append(ch)
        i += 1

    if in_string:
        raise ContractError("unterminated string literal in OpenQASM 3 source")
    return "".join(out)


def _split_statements(cleaned: str) -> list[str]:
    statements: list[str] = []
    current: list[str] = []
    in_string = False
    i = 0
    n = len(cleaned)

    while i < n:
        ch = cleaned[i]
        if in_string:
            current.append(ch)
            if ch == "\\" and i + 1 < n:
                current.append(cleaned[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            current.append(ch)
            i += 1
            continue

        if ch in {"{", "}"}:
            raise ContractError("control-flow or block syntax ('{' / '}') is unsupported in OpenQASM 3 subset")

        if ch == ";":
            stmt = " ".join("".join(current).split())
            if stmt:
                statements.append(stmt)
            current.clear()
            i += 1
            continue

        current.append(ch)
        i += 1

    trailing = "".join(current).strip()
    if trailing:
        raise ContractError(f"missing terminating semicolon near {trailing!r}")
    return statements


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float):
            raise ContractError("angle expression constants must be real numbers")
        try:
            val = float(node.value)
        except (OverflowError, ValueError) as exc:
            raise ContractError("angle expression numeric literal out of float range") from exc
        if not math.isfinite(val):
            raise ContractError("angle expression must be finite")
        return val
    if isinstance(node, ast.Name):
        if node.id == "pi":
            return math.pi
        if node.id == "tau":
            return math.tau
        raise ContractError(f"unsupported identifier {node.id!r} in angle expression")
    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand)
        try:
            if isinstance(node.op, ast.UAdd):
                val = +operand
            elif isinstance(node.op, ast.USub):
                val = -operand
            else:
                raise ContractError("unsupported unary operator in angle expression")
        except (OverflowError, ValueError) as exc:
            raise ContractError("angle expression unary arithmetic overflow") from exc
        if not math.isfinite(val):
            raise ContractError("angle expression evaluated to non-finite value")
        return val
    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        try:
            if isinstance(node.op, ast.Add):
                val = left + right
            elif isinstance(node.op, ast.Sub):
                val = left - right
            elif isinstance(node.op, ast.Mult):
                val = left * right
            elif isinstance(node.op, ast.Div):
                if right == 0.0:
                    raise ContractError("division by zero in angle expression")
                val = left / right
            else:
                raise ContractError("unsupported binary operator in angle expression")
        except (OverflowError, ValueError) as exc:
            raise ContractError("angle expression arithmetic overflow") from exc
        if not math.isfinite(val):
            raise ContractError("angle expression evaluated to non-finite value")
        return val
    raise ContractError(f"unsupported AST construct {type(node).__name__} in angle expression")


def _eval_angle_expr(expr: str) -> float:
    text = expr.strip()
    if not text:
        raise ContractError("empty angle expression")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise ContractError(f"invalid angle expression {expr!r}") from exc
    return _eval_ast_node(tree)


def lower_openqasm3(
    source: str,
    *,
    request_id: str = "qasm3-request",
    shots: int = 1024,
    seed: int = 1,
    backend: str = "vqpu.local",
) -> dict[str, Any]:
    if not isinstance(source, str) or not source.strip():
        raise ContractError("OpenQASM 3 source must be a non-empty string")

    cleaned = _strip_comments(source)
    statements = _split_statements(cleaned)
    if not statements:
        raise ContractError("OpenQASM 3 source contains no statements")

    header_match = _HEADER_RE.match(statements[0])
    if header_match is None or header_match.group(1) != "3.0":
        raise ContractError("OpenQASM 3 source must begin with 'OPENQASM 3.0;'")

    q_name: str | None = None
    qubits: int | None = None
    q_is_scalar = False
    c_name: str | None = None
    bits: int | None = None
    c_is_scalar = False
    included_stdgates = False

    program: list[dict[str, Any]] = []
    measurement_started = False
    whole_measured = False
    bit_map: dict[int, int] = {}

    for stmt in statements[1:]:
        lead = re.split(r"[\s(\[=]+", stmt, maxsplit=1)[0].lower()
        if lead in _FORBIDDEN_KEYWORDS:
            raise ContractError(f"unsupported OpenQASM 3 construct: {lead!r}")

        inc_match = _INCLUDE_RE.match(stmt)
        if inc_match is not None:
            if inc_match.group(1) != "stdgates.inc":
                raise ContractError(f"unsupported include {inc_match.group(1)!r}; only 'stdgates.inc' is supported")
            if included_stdgates or q_name is not None or c_name is not None or program:
                raise ContractError("duplicate or misplaced include statement")
            included_stdgates = True
            continue

        q_match = _QUBIT_DECL_RE.match(stmt)
        if q_match is not None:
            if q_name is not None:
                raise ContractError("multiple qubit register declarations are unsupported")
            q_is_scalar = q_match.group(1) is None
            size = 1 if q_is_scalar else int(q_match.group(1))
            if not 1 <= size <= 12:
                raise ContractError("qubit register size must be in 1..12")
            q_name = q_match.group(2)
            qubits = size
            continue

        b_match = _BIT_DECL_RE.match(stmt)
        if b_match is not None:
            if c_name is not None:
                raise ContractError("multiple classical bit register declarations are unsupported")
            c_is_scalar = b_match.group(1) is None
            size = 1 if c_is_scalar else int(b_match.group(1))
            if not 1 <= size <= 12:
                raise ContractError("bit register size must be in 1..12")
            c_name = b_match.group(2)
            bits = size
            continue

        if q_name is None or qubits is None:
            raise ContractError(f"qubit register must be declared before {stmt!r}")

        one_q = _ONE_Q_GATE_RE.match(stmt)
        if one_q is not None:
            if measurement_started:
                raise ContractError("mid-circuit measurement is unsupported; gates cannot follow measurement")
            gate, reg, idx_str = one_q.groups()
            if reg != q_name:
                raise ContractError(f"undeclared qubit register {reg!r}")
            if idx_str is None:
                if not q_is_scalar:
                    raise ContractError(f"qubit register {reg!r} requires explicit index")
                idx = 0
            else:
                if q_is_scalar:
                    raise ContractError(f"scalar qubit {reg!r} cannot be indexed")
                idx = int(idx_str)
            if not 0 <= idx < qubits:
                raise ContractError(f"qubit index {idx} out of bounds for {qubits} qubits")
            program.append({"gate": gate.upper(), "targets": [idx]})
            continue

        two_q = _TWO_Q_GATE_RE.match(stmt)
        if two_q is not None:
            if measurement_started:
                raise ContractError("mid-circuit measurement is unsupported; gates cannot follow measurement")
            gate, r0, i0_str, r1, i1_str = two_q.groups()
            if r0 != q_name or r1 != q_name:
                raise ContractError("undeclared qubit register in two-qubit gate")
            if q_is_scalar:
                raise ContractError("two-qubit gate requires register with at least 2 qubits")
            i0, i1 = int(i0_str), int(i1_str)
            if not (0 <= i0 < qubits and 0 <= i1 < qubits):
                raise ContractError("qubit index out of bounds in two-qubit gate")
            if i0 == i1:
                raise ContractError(f"{gate.upper()} targets must be distinct")
            program.append({"gate": gate.upper(), "targets": [i0, i1]})
            continue

        param_q = _PARAM_GATE_RE.match(stmt)
        if param_q is not None:
            if measurement_started:
                raise ContractError("mid-circuit measurement is unsupported; gates cannot follow measurement")
            gate, expr, reg, idx_str = param_q.groups()
            if reg != q_name:
                raise ContractError(f"undeclared qubit register {reg!r}")
            if idx_str is None:
                if not q_is_scalar:
                    raise ContractError(f"qubit register {reg!r} requires explicit index")
                idx = 0
            else:
                if q_is_scalar:
                    raise ContractError(f"scalar qubit {reg!r} cannot be indexed")
                idx = int(idx_str)
            if not 0 <= idx < qubits:
                raise ContractError(f"qubit index {idx} out of bounds for {qubits} qubits")
            angle = _eval_angle_expr(expr)
            program.append({"gate": gate.upper(), "targets": [idx], "params": [angle]})
            continue

        whole_m = _WHOLE_MEASURE_RE.match(stmt)
        if whole_m is not None:
            creg, qreg = whole_m.groups()
            if c_name is None or bits is None:
                raise ContractError("classical bit register must be declared before measurement")
            if creg != c_name or qreg != q_name:
                raise ContractError("measurement references undeclared register")
            if bits != qubits:
                raise ContractError("bit register size must match qubit register size")
            if measurement_started:
                raise ContractError("duplicate measurement statement")
            measurement_started = True
            whole_measured = True
            continue

        bit_m = _BIT_MEASURE_RE.match(stmt)
        if bit_m is not None:
            creg, c_idx_str, qreg, q_idx_str = bit_m.groups()
            if c_name is None or bits is None:
                raise ContractError("classical bit register must be declared before measurement")
            if creg != c_name or qreg != q_name:
                raise ContractError("measurement references undeclared register")
            if q_is_scalar or c_is_scalar:
                raise ContractError("scalar qubit/bit cannot be indexed in measurement")
            if bits != qubits:
                raise ContractError("bit register size must match qubit register size")
            if whole_measured:
                raise ContractError("duplicate measurement after whole-register measurement")
            c_idx, q_idx = int(c_idx_str), int(q_idx_str)
            if not (0 <= c_idx < bits and 0 <= q_idx < qubits):
                raise ContractError("measurement index out of bounds")
            if c_idx in bit_map:
                raise ContractError(f"duplicate classical bit write for {c_name}[{c_idx}]")
            if q_idx in bit_map.values():
                raise ContractError(f"qubit {q_name}[{q_idx}] measured multiple times")
            measurement_started = True
            bit_map[c_idx] = q_idx
            continue

        raise ContractError(f"unsupported OpenQASM 3 statement: {stmt!r}")

    if qubits is None:
        raise ContractError("OpenQASM 3 circuit must declare a qubit register")
    if c_name is None or bits is None or bits != qubits:
        raise ContractError("OpenQASM 3 circuit must declare a matching bit register and measure all qubits")
    if not measurement_started:
        raise ContractError("unmeasured OpenQASM 3 circuit rejected")

    if whole_measured:
        program.append({"gate": "MEASURE_ALL", "targets": []})
    else:
        if len(bit_map) != qubits:
            raise ContractError("partial classical measurement rejected; all bits 0..n-1 must be measured")
        mapping = [bit_map[i] for i in range(qubits)]
        if mapping == list(range(qubits)):
            program.append({"gate": "MEASURE_ALL", "targets": []})
        else:
            program.append({"gate": "MEASURE_ALL", "targets": [], "measurement_map": mapping})

    ir: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "request_id": request_id,
        "backend": backend,
        "qubits": qubits,
        "shots": shots,
        "seed": seed,
        "requirements": {"physical_qpu": False},
        "program": program,
        "transformations": ["openqasm3.subset.lower_v1"],
    }
    ExecutionRequestV1.from_dict(ir)
    return ir


compile_openqasm3 = lower_openqasm3
parse_openqasm3_to_v1 = lower_openqasm3


# ===========================================================================
# OpenQASM 3.0 / 2.0 Emitters & Open Quantum Verbatim Hardware Lowering
# ===========================================================================

_TARGET_ALIASES: dict[str, str] = {
    "standard": "standard_qasm3",
    "standard_qasm3": "standard_qasm3",
    "openqasm3": "standard_qasm3",
    "qasm3": "standard_qasm3",
    "standard_qasm2": "standard_qasm2",
    "openqasm2": "standard_qasm2",
    "qasm2": "standard_qasm2",
    "rigetti_cepheus": "rigetti_cepheus",
    "cepheus-1-108q": "rigetti_cepheus",
    "rigetti:cepheus-1-108q": "rigetti_cepheus",
    "iqm_emerald": "iqm_emerald",
    "emerald": "iqm_emerald",
    "iqm:emerald": "iqm_emerald",
    "ionq_forte": "ionq_forte",
    "forte_enterprise": "ionq_forte",
    "ionq:forte-1": "ionq_forte",
    "ionq:forte-enterprise": "ionq_forte",
    "ionq_forte_native": "ionq_forte_native",
    "ionq_forte_verbatim": "ionq_forte_native",
    "ionq:forte-1:native": "ionq_forte_native",
    "ionq:forte-enterprise:native": "ionq_forte_native",
}

HARDWARE_TARGET_SPECS: dict[str, dict[str, Any]] = {
    "standard_qasm3": {
        "qasm_version": "3.0",
        "verbatim": False,
        "native_gates": ("h", "x", "rx", "ry", "rz", "cx", "cz", "swap", "measure"),
    },
    "standard_qasm2": {
        "qasm_version": "2.0",
        "verbatim": False,
        "native_gates": ("h", "x", "rx", "ry", "rz", "cx", "cz", "swap", "measure"),
    },
    "rigetti_cepheus": {
        "qasm_version": "3.0",
        "verbatim": True,
        "backend_short_code": "rigetti:cepheus-1-108q",
        "native_gates": ("rx", "rz", "cz", "measure"),
    },
    "iqm_emerald": {
        "qasm_version": "3.0",
        "verbatim": True,
        "backend_short_code": "iqm:emerald",
        "native_gates": ("prx", "cz", "measure"),
    },
    "ionq_forte": {
        "qasm_version": "3.0",
        "verbatim": False,
        "backend_short_code": "ionq:forte-1",
        "native_gates": ("h", "x", "rx", "ry", "rz", "cx", "cz", "swap", "measure"),
    },
    "ionq_forte_native": {
        "qasm_version": "3.0",
        "verbatim": True,
        "backend_short_code": "ionq:forte-1",
        "native_gates": ("gpi", "gpi2", "zz", "measure"),
    },
}


def resolve_hardware_target(target: str) -> str:
    """Resolve a target hardware/format identifier or Open Quantum short_code to canonical target key."""
    if not isinstance(target, str) or not target.strip():
        raise ContractError("target must be a non-empty string")
    key = target.strip().lower()
    if key not in _TARGET_ALIASES:
        raise ContractError(
            f"unsupported OpenQASM emitter target {target!r}; supported targets: {sorted(HARDWARE_TARGET_SPECS)}"
        )
    return _TARGET_ALIASES[key]


def _fmt_angle(angle: float) -> str:
    val = float(angle)
    if not math.isfinite(val):
        raise ContractError("gate angle must be finite")
    if val == 0.0:
        val = 0.0
    return repr(val)


def _normalize_request_for_emit(request: dict[str, Any] | ExecutionRequestV1) -> ExecutionRequestV1:
    if isinstance(request, ExecutionRequestV1):
        return request
    if not isinstance(request, dict):
        raise ContractError("request must be a dict or ExecutionRequestV1")
    return ExecutionRequestV1.from_dict(request, allow_physical_qpu=True)


def _validate_physical_qubits(qubits: int, physical_qubits: list[int] | tuple[int, ...] | None) -> tuple[int, ...]:
    if physical_qubits is None:
        return tuple(range(qubits))
    if not isinstance(physical_qubits, (list, tuple)):
        raise ContractError("physical_qubits must be a list or tuple of non-negative integers")
    if len(physical_qubits) != qubits:
        raise ContractError(
            f"physical_qubits length ({len(physical_qubits)}) must equal logical qubits ({qubits})"
        )
    out: list[int] = []
    for q in physical_qubits:
        if type(q) is not int or q < 0:
            raise ContractError(f"physical_qubits entries must be non-negative integers, got {q!r}")
        out.append(q)
    if len(set(out)) != len(out):
        raise ContractError("physical_qubits entries must be strictly distinct (qubit aliasing rejected)")
    return tuple(out)


def _decompose_rigetti_gate(
    gate: str,
    targets: tuple[int, ...],
    params: tuple[float, ...],
    *,
    discrete_rx: bool = False,
) -> list[dict[str, Any]]:
    """Exact decomposition into Rigetti Cepheus-1-108Q native gates {rx, rz, cz}."""
    half_pi = 0.5 * math.pi
    if gate == "H":
        q = targets[0]
        return [
            {"gate": "rz", "targets": [q], "params": [half_pi]},
            {"gate": "rx", "targets": [q], "params": [half_pi]},
            {"gate": "rz", "targets": [q], "params": [half_pi]},
        ]
    if gate == "X":
        q = targets[0]
        return [{"gate": "rx", "targets": [q], "params": [math.pi]}]
    if gate == "RZ":
        q = targets[0]
        return [{"gate": "rz", "targets": [q], "params": [float(params[0])]}]
    if gate == "RX":
        q = targets[0]
        theta = float(params[0])
        if not discrete_rx:
            return [{"gate": "rx", "targets": [q], "params": [theta]}]
        # Exact calibrated pi/2 pulse decomposition: RZ(-pi/2) RX(pi/2) RZ(pi - theta) RX(pi/2) RZ(-pi/2)
        return [
            {"gate": "rz", "targets": [q], "params": [-half_pi]},
            {"gate": "rx", "targets": [q], "params": [half_pi]},
            {"gate": "rz", "targets": [q], "params": [math.pi - theta]},
            {"gate": "rx", "targets": [q], "params": [half_pi]},
            {"gate": "rz", "targets": [q], "params": [-half_pi]},
        ]
    if gate == "RY":
        q = targets[0]
        theta = float(params[0])
        # RY(theta) = RZ(pi/2) RX(theta) RZ(-pi/2) -> circuit order: RZ(-pi/2), RX(theta), RZ(pi/2)
        mid = _decompose_rigetti_gate("RX", (q,), (theta,), discrete_rx=discrete_rx)
        return (
            [{"gate": "rz", "targets": [q], "params": [-half_pi]}]
            + mid
            + [{"gate": "rz", "targets": [q], "params": [half_pi]}]
        )
    if gate == "CZ":
        return [{"gate": "cz", "targets": [targets[0], targets[1]], "params": []}]
    if gate == "CX":
        c, t = targets
        # Exact identity: CX(c, t) = RY(pi/2)_t CZ(c, t) RY(-pi/2)_t (zero global phase)
        return (
            _decompose_rigetti_gate("RY", (t,), (-half_pi,), discrete_rx=discrete_rx)
            + [{"gate": "cz", "targets": [c, t], "params": []}]
            + _decompose_rigetti_gate("RY", (t,), (half_pi,), discrete_rx=discrete_rx)
        )
    if gate == "SWAP":
        a, b = targets
        return (
            _decompose_rigetti_gate("CX", (a, b), (), discrete_rx=discrete_rx)
            + _decompose_rigetti_gate("CX", (b, a), (), discrete_rx=discrete_rx)
            + _decompose_rigetti_gate("CX", (a, b), (), discrete_rx=discrete_rx)
        )
    raise ContractError(f"unsupported gate for rigetti_cepheus lowering: {gate!r}")


def _decompose_iqm_emerald_gate(
    gate: str,
    targets: tuple[int, ...],
    params: tuple[float, ...],
) -> list[dict[str, Any]]:
    """Exact decomposition into IQM Emerald native gates {prx(theta, phi), cz}."""
    half_pi = 0.5 * math.pi
    if gate == "H":
        q = targets[0]
        # H = i * prx(pi, 0) * prx(pi/2, pi/2) -> circuit order: prx(pi/2, pi/2), prx(pi, 0)
        return [
            {"gate": "prx", "targets": [q], "params": [half_pi, half_pi]},
            {"gate": "prx", "targets": [q], "params": [math.pi, 0.0]},
        ]
    if gate == "X":
        q = targets[0]
        return [{"gate": "prx", "targets": [q], "params": [math.pi, 0.0]}]
    if gate == "RX":
        q = targets[0]
        return [{"gate": "prx", "targets": [q], "params": [float(params[0]), 0.0]}]
    if gate == "RY":
        q = targets[0]
        return [{"gate": "prx", "targets": [q], "params": [float(params[0]), half_pi]}]
    if gate == "RZ":
        q = targets[0]
        lam = float(params[0])
        # Exact 2-pulse identity: prx(pi, lam/2) * prx(pi, 0) = -RZ(lam)
        return [
            {"gate": "prx", "targets": [q], "params": [math.pi, 0.0]},
            {"gate": "prx", "targets": [q], "params": [math.pi, 0.5 * lam]},
        ]
    if gate == "CZ":
        return [{"gate": "cz", "targets": [targets[0], targets[1]], "params": []}]
    if gate == "CX":
        c, t = targets
        # Exact 3-gate identity: CX(c, t) = prx(pi/2, pi/2)_t CZ(c, t) prx(-pi/2, pi/2)_t
        return [
            {"gate": "prx", "targets": [t], "params": [-half_pi, half_pi]},
            {"gate": "cz", "targets": [c, t], "params": []},
            {"gate": "prx", "targets": [t], "params": [half_pi, half_pi]},
        ]
    if gate == "SWAP":
        a, b = targets
        return (
            _decompose_iqm_emerald_gate("CX", (a, b), ())
            + _decompose_iqm_emerald_gate("CX", (b, a), ())
            + _decompose_iqm_emerald_gate("CX", (a, b), ())
        )
    raise ContractError(f"unsupported gate for iqm_emerald lowering: {gate!r}")


def _decompose_ionq_native_gate(
    gate: str,
    targets: tuple[int, ...],
    params: tuple[float, ...],
) -> list[dict[str, Any]]:
    """Exact decomposition into IonQ Forte Enterprise native gates {gpi(phi), gpi2(phi), zz(theta)}."""
    half_pi = 0.5 * math.pi
    if gate == "H":
        q = targets[0]
        # H = gpi(0) * gpi2(pi/2) -> circuit order: gpi2(pi/2), gpi(0)
        return [
            {"gate": "gpi2", "targets": [q], "params": [half_pi]},
            {"gate": "gpi", "targets": [q], "params": [0.0]},
        ]
    if gate == "X":
        q = targets[0]
        return [{"gate": "gpi", "targets": [q], "params": [0.0]}]
    if gate == "RZ":
        q = targets[0]
        lam = float(params[0])
        # RZ(lam) = gpi(lam/2) * gpi(0)
        return [
            {"gate": "gpi", "targets": [q], "params": [0.0]},
            {"gate": "gpi", "targets": [q], "params": [0.5 * lam]},
        ]
    if gate == "RX":
        q = targets[0]
        theta = float(params[0])
        # RX(theta) = gpi2(pi/2) * RZ(theta) * gpi2(-pi/2)
        return (
            [{"gate": "gpi2", "targets": [q], "params": [-half_pi]}]
            + _decompose_ionq_native_gate("RZ", (q,), (theta,))
            + [{"gate": "gpi2", "targets": [q], "params": [half_pi]}]
        )
    if gate == "RY":
        q = targets[0]
        theta = float(params[0])
        # RY(theta) = gpi2(pi) * RZ(theta) * gpi2(0)
        return (
            [{"gate": "gpi2", "targets": [q], "params": [0.0]}]
            + _decompose_ionq_native_gate("RZ", (q,), (theta,))
            + [{"gate": "gpi2", "targets": [q], "params": [math.pi]}]
        )
    if gate == "CZ":
        a, b = targets
        # Exact identity: CZ(a, b) = exp(-i*pi/4) * RZ(-pi/2)_a RZ(-pi/2)_b zz(pi/2)_{a,b}
        return (
            [{"gate": "zz", "targets": [a, b], "params": [half_pi]}]
            + _decompose_ionq_native_gate("RZ", (a,), (-half_pi,))
            + _decompose_ionq_native_gate("RZ", (b,), (-half_pi,))
        )
    if gate == "CX":
        c, t = targets
        # Exact identity: CX(c, t) = gpi2(pi/2)_t CZ(c, t) gpi2(-pi/2)_t
        return (
            [{"gate": "gpi2", "targets": [t], "params": [-half_pi]}]
            + _decompose_ionq_native_gate("CZ", (c, t), ())
            + [{"gate": "gpi2", "targets": [t], "params": [half_pi]}]
        )
    if gate == "SWAP":
        a, b = targets
        return (
            _decompose_ionq_native_gate("CX", (a, b), ())
            + _decompose_ionq_native_gate("CX", (b, a), ())
            + _decompose_ionq_native_gate("CX", (a, b), ())
        )
    raise ContractError(f"unsupported gate for ionq_forte_native lowering: {gate!r}")


def decompose_program_to_native(
    operations: list[dict[str, Any]] | tuple[Any, ...],
    *,
    target: str,
    discrete_rx: bool = False,
) -> list[dict[str, Any]]:
    """Decompose a sequence of qosys.exec.v1 operations into target native gate primitives."""
    resolved = resolve_hardware_target(target)
    native_ops: list[dict[str, Any]] = []
    for raw_op in operations:
        if isinstance(raw_op, dict):
            gate = str(raw_op["gate"]).upper()
            targets = tuple(int(q) for q in raw_op.get("targets", ()))
            params = tuple(float(p) for p in raw_op.get("params", ()))
        else:
            gate = str(raw_op.gate).upper()
            targets = tuple(int(q) for q in raw_op.targets)
            params = tuple(float(p) for p in raw_op.params)
        if gate == "MEASURE_ALL":
            continue
        if resolved in {"standard_qasm3", "standard_qasm2", "ionq_forte"}:
            native_ops.append({"gate": gate.lower(), "targets": list(targets), "params": list(params)})
        elif resolved == "rigetti_cepheus":
            native_ops.extend(_decompose_rigetti_gate(gate, targets, params, discrete_rx=discrete_rx))
        elif resolved == "iqm_emerald":
            native_ops.extend(_decompose_iqm_emerald_gate(gate, targets, params))
        elif resolved == "ionq_forte_native":
            native_ops.extend(_decompose_ionq_native_gate(gate, targets, params))
        else:
            raise ContractError(f"unhandled hardware target {resolved!r}")
    return native_ops


def _format_gate_line(op: dict[str, Any], qubit_labels: list[str] | tuple[str, ...]) -> str:
    gate = op["gate"]
    params = op.get("params", [])
    targets = op["targets"]
    q_args = ", ".join(qubit_labels[idx] for idx in targets)
    if params:
        p_args = ", ".join(_fmt_angle(float(p)) for p in params)
        return f"{gate}({p_args}) {q_args};"
    return f"{gate} {q_args};"


def emit_openqasm2(request: dict[str, Any] | ExecutionRequestV1) -> str:
    """Emit standard OpenQASM 2.0 fallback source from a qosys.exec.v1 request."""
    parsed = _normalize_request_for_emit(request)
    n = parsed.qubits
    q_labels = [f"q[{i}]" for i in range(n)]
    lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{n}];",
        f"creg c[{n}];",
    ]
    native_ops = decompose_program_to_native(parsed.operations, target="standard_qasm2")
    for op in native_ops:
        lines.append(_format_gate_line(op, q_labels))
    if parsed.has_measure_all:
        mapping = parsed.measurement_map if parsed.measurement_map is not None else tuple(range(n))
        for c_idx, q_idx in enumerate(mapping):
            lines.append(f"measure q[{q_idx}] -> c[{c_idx}];")
    return "\n".join(lines) + "\n"


def emit_openqasm3(
    request: dict[str, Any] | ExecutionRequestV1,
    *,
    target: str = "standard_qasm3",
    physical_qubits: list[int] | tuple[int, ...] | None = None,
    verbatim: bool | None = None,
    discrete_rx: bool = False,
    include_stdgates: bool | None = None,
) -> str:
    """Emit canonical OpenQASM 3.0 (or OpenQASM 2.0 fallback) from a qosys.exec.v1 request.

    Supports:
      - standard_qasm3    : standard logical OpenQASM 3.0 (`OPENQASM 3.0; include "stdgates.inc";`)
      - standard_qasm2    : OpenQASM 2.0 fallback (`OPENQASM 2.0; include "qelib1.inc";`)
      - rigetti_cepheus   : physical qubits `$p` + `#pragma braket verbatim` + `box { ... }` (`rx, rz, cz`)
      - iqm_emerald       : physical qubits `$p` + `#pragma braket verbatim` + `box { ... }` (`prx, cz`)
      - ionq_forte        : standard OpenQASM 3.0 (`rx, ry, rz, cx, cz, h, x, swap`)
      - ionq_forte_native : physical qubits `$p` + `#pragma braket verbatim` + `box { ... }` (`gpi, gpi2, zz`)
    """
    resolved = resolve_hardware_target(target)
    if resolved == "standard_qasm2":
        return emit_openqasm2(request)

    parsed = _normalize_request_for_emit(request)
    spec = HARDWARE_TARGET_SPECS[resolved]
    use_verbatim = bool(spec["verbatim"]) if verbatim is None else bool(verbatim)
    use_physical = use_verbatim or (physical_qubits is not None)
    n = parsed.qubits

    native_ops = decompose_program_to_native(parsed.operations, target=resolved, discrete_rx=discrete_rx)

    if use_physical:
        phys_map = _validate_physical_qubits(n, physical_qubits)
        q_labels = [f"${p}" for p in phys_map]
        use_inc = False if include_stdgates is None else bool(include_stdgates)
    else:
        phys_map = tuple(range(n))
        q_labels = [f"q[{i}]" for i in range(n)]
        use_inc = True if include_stdgates is None else bool(include_stdgates)

    lines: list[str] = ["OPENQASM 3.0;"]
    if use_inc:
        lines.append('include "stdgates.inc";')
    if not use_physical:
        lines.append(f"qubit[{n}] q;")
    lines.append(f"bit[{n}] c;")

    if use_verbatim:
        lines.append("#pragma braket verbatim")
        lines.append("box {")
        for op in native_ops:
            lines.append("    " + _format_gate_line(op, q_labels))
        lines.append("}")
    else:
        for op in native_ops:
            lines.append(_format_gate_line(op, q_labels))

    if parsed.has_measure_all:
        mapping = parsed.measurement_map
        if not use_physical and mapping is None:
            lines.append("c = measure q;")
        else:
            eff_map = mapping if mapping is not None else tuple(range(n))
            for c_idx, q_idx in enumerate(eff_map):
                lines.append(f"c[{c_idx}] = measure {q_labels[q_idx]};")

    return "\n".join(lines) + "\n"


def emit_rigetti_cepheus_qasm3(
    request: dict[str, Any] | ExecutionRequestV1,
    *,
    physical_qubits: list[int] | tuple[int, ...] | None = None,
    discrete_rx: bool = False,
) -> str:
    """Emit verbatim OpenQASM 3.0 targeting Rigetti Cepheus-1-108Q (`rx`, `rz`, `cz`, `$q`)."""
    return emit_openqasm3(
        request,
        target="rigetti_cepheus",
        physical_qubits=physical_qubits,
        verbatim=True,
        discrete_rx=discrete_rx,
    )


def emit_iqm_emerald_qasm3(
    request: dict[str, Any] | ExecutionRequestV1,
    *,
    physical_qubits: list[int] | tuple[int, ...] | None = None,
) -> str:
    """Emit verbatim OpenQASM 3.0 targeting IQM Emerald (`prx`, `cz`, `$q`)."""
    return emit_openqasm3(
        request,
        target="iqm_emerald",
        physical_qubits=physical_qubits,
        verbatim=True,
    )


def emit_ionq_forte_qasm3(
    request: dict[str, Any] | ExecutionRequestV1,
    *,
    native: bool = False,
    physical_qubits: list[int] | tuple[int, ...] | None = None,
) -> str:
    """Emit OpenQASM 3.0 targeting IonQ Forte Enterprise (standard gates or native `gpi`/`gpi2`/`zz`)."""
    return emit_openqasm3(
        request,
        target="ionq_forte_native" if native else "ionq_forte",
        physical_qubits=physical_qubits,
        verbatim=native,
    )
