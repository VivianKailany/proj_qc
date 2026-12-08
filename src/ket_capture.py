"""Alvo de execução do Ket que apenas CAPTURA o circuito compilado (sem simular).
Usa a API pública de alvos em lote do Ket (BatchExecution): o Libket decompõe as portas de alto nível
(controladas etc.) e entrega ao callback a lista de portas já traduzida para o conjunto nativo."""
from ket.clib.libket.execution import BatchExecution
from ket.gateset import RzSXCZ

class CaptureTarget(BatchExecution):
    def __init__(self, num_qubits=64, native=True):
        super().__init__()
        self.nq, self.native = num_qubits, native
        self.gs = RzSXCZ() if native else None
        self.gates = None
    def connect(self):
        return self.configure(self.nq, native_gate_set=self.gs, decompose=True)
    def sample(self, gates, qubits, shots):
        self.gates = gates
        return [[0] * ((len(qubits) + 63) // 64)], [shots]
    def sample_native(self, gates, qubits, shots):
        self.gates = gates
        return [[0] * ((len(qubits) + 63) // 64)], [shots]
    def exp_value(self, gates, h):
        self.gates = gates; return [0.0] * len(h)
    def exp_value_native(self, gates, h):
        self.gates = gates; return [0.0] * len(h)
