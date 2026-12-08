"""Valida que os três frameworks dão a MESMA energia para o mesmo theta (e comparam com a energia exata)."""
import numpy as np, sys
from common import get_terms, n_params, exact_ground_energy, run_vqe
from qiskit_backend import QiskitVQE
from cudaq_backend import CudaQVQE
from ket_backend import KetVQE

model, n, L = (sys.argv[1] if len(sys.argv) > 1 else "tfim"), int(sys.argv[2]) if len(sys.argv) > 2 else 4, 2
if model == "h2": n = 2
terms = get_terms(model, n)
theta = np.random.default_rng(1).uniform(-1, 1, n_params(n, L))
vals = {}
for cls in (QiskitVQE, CudaQVQE, KetVQE):
    b = cls(n, terms, L, "CPU")
    vals[b.name] = b.energy(theta)
    print(f"{b.name:7s} E(theta) = {vals[b.name]:.10f}")
print("max |diff| =", max(vals.values()) - min(vals.values()))
print("E exata (ground) =", exact_ground_energy(terms, n))
