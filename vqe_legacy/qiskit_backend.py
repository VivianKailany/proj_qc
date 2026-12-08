"""Qiskit + Aer (EstimatorV2). Modelo: circuito como objeto + primitive; lotes via broadcasting de parâmetros."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import EstimatorV2
from common import n_params

def build_ansatz(n, layers):
    th = ParameterVector("t", n_params(n, layers))
    qc = QuantumCircuit(n)
    k = 0
    for _ in range(layers):
        for i in range(n):
            qc.ry(th[k], i); k += 1
        for i in range(n - 1):
            qc.cx(i, i + 1)
    for i in range(n):
        qc.ry(th[k], i); k += 1
    return qc

def to_sparse_pauli(terms, n):
    lst = [("".join(p for p, _ in ops), [q for _, q in ops], c) for c, ops in terms]
    return SparsePauliOp.from_sparse_list(lst, num_qubits=n)

class QiskitVQE:
    name = "qiskit"
    def __init__(self, n, terms, layers, device="CPU", threads=None):
        self.qc = build_ansatz(n, layers)
        self.obs = to_sparse_pauli(terms, n)
        bo = {"method": "statevector", "device": device}
        if threads:
            bo["max_parallel_threads"] = threads
        self.est = EstimatorV2(options={"backend_options": bo, "default_precision": 0.0})

    def energy(self, theta):
        return float(self.est.run([(self.qc, self.obs, np.asarray(theta))]).result()[0].data.evs)

    def energies(self, thetas):
        """Lote: um único pub com parâmetros de forma (B, P)."""
        return self.est.run([(self.qc, self.obs, np.asarray(thetas))]).result()[0].data.evs
