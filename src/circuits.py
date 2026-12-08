"""Circuitos usados no experimento (recorte do Benchpress).

* multi_control_circuit(n): equivalente ao `multi_control_circuit` do Benchpress (Apache-2.0,
  benchpress/qiskit_gym/circuits/circuits.py): X, CX, CCX, ..., C^{n-1}X compostos em sequencia;
  a porta de k controles atua nos qubits 0..k (controles 0..k-1, alvo k).
* multi_control_circuit_aux(n, mode): o mesmo circuito, mas com cada porta C^kX (k >= 3) sintetizada pelo Qiskit com
  QUBITS AUXILIARES (MCXVChain: k-2 auxiliares limpos; MCXRecursive: 1 auxiliar). Extensao deste trabalho.
* qv_qasm_path(N) / qft_qasm_path(N): circuitos Quantum Volume e QFT (N qubits) distribuidos com o Benchpress
  (copiados em data/benchpress_qasm, ver data/benchpress_qasm/LICENSE_benchpress.txt).
"""
import os

from qiskit import QuantumCircuit
from qiskit.circuit.library.standard_gates import XGate

BENCHPRESS_QASM_DIR = os.environ.get(
    "BENCHPRESS_QASM_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "benchpress_qasm"),
)


def multi_control_circuit(num_qubits, variant="bench"):
    """variant='bench': exatamente o circuito do Benchpress.
    variant='hadamard': o mesmo, precedido de uma camada de Hadamard (entrada em superposicao)."""
    out = QuantumCircuit(num_qubits)
    if variant == "hadamard":
        out.h(range(num_qubits))
    gate = XGate()
    out.compose(gate, range(gate.num_qubits), inplace=True)
    for _ in range(num_qubits - 1):
        gate = gate.control()
        out.compose(gate, range(gate.num_qubits), inplace=True)
    return out


def multi_control_circuit_aux(num_qubits, mode, variant="bench"):
    """Circuito multi-controlado do Benchpress com auxiliares. mode: 'vchain' (k-2 auxiliares por porta, ate n-3 no total)
    ou 'recursive' (1 auxiliar). O circuito tem n + (n-3) qubits (vchain) ou n + 1 (recursive); os auxiliares comecam
    e terminam em |0>."""
    from qiskit.circuit.library import MCXRecursive, MCXVChain

    n_anc = max(num_qubits - 3, 0) if mode == "vchain" else (1 if num_qubits >= 6 else 0)
    out = QuantumCircuit(num_qubits + n_anc)
    if variant == "hadamard":
        out.h(range(num_qubits))
    out.x(0)
    for k in range(1, num_qubits):
        if k == 1:
            out.cx(0, 1)
        elif k == 2:
            out.ccx(0, 1, 2)
        else:
            g = MCXVChain(k, dirty_ancillas=False) if mode == "vchain" else MCXRecursive(k)
            extra = g.num_qubits - (k + 1)
            out.append(g, list(range(k + 1)) + [num_qubits + i for i in range(extra)])
    return out


def multi_control_circuit_hls(num_qubits, idle_qubits, variant="bench"):
    """Mesmo circuito do Benchpress, mas cada C^kX e um `MCXGate` (API nao obsoleta) e o circuito tem `idle_qubits`
    qubits extras, nunca tocados pelo programa. No Qiskit >= 2.1 a sintese de alto nivel (HLS) usa esses qubits ociosos
    como auxiliares limpos; em versoes anteriores (ex.: 1.2.0) eles nao sao usados (a contagem de portas nao muda)."""
    from qiskit.circuit.library import MCXGate

    out = QuantumCircuit(num_qubits + idle_qubits)
    if variant == "hadamard":
        out.h(range(num_qubits))
    out.x(0)
    for k in range(1, num_qubits):
        out.append(MCXGate(k), list(range(k + 1)))
    return out


def qv_qasm_path(n):
    return os.path.join(BENCHPRESS_QASM_DIR, "qv", f"qv_N{n:03d}_12345.qasm")


def qft_qasm_path(n):
    return os.path.join(BENCHPRESS_QASM_DIR, "qft", f"qft_N{n:03d}.qasm")


def qasm_num_qubits(path):
    with open(path, encoding="utf-8") as fh:
        return int(fh.read().split("qreg q[")[1].split("]")[0])
