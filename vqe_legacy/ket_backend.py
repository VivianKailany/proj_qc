"""Ket. Modelo: o código clássico (Python) controla o processo quântico; o runtime executa/simula (live ou batch)."""
import numpy as np
from functools import reduce
from operator import mul, add
from ket import Process, RY, CNOT, X, Y, Z, obs, exp_value

class KetVQE:
    name = "ket"
    def __init__(self, n, terms, layers, device="CPU", threads=None):
        self.n, self.layers, self.terms = n, layers, terms
        self.sim = "dense gpu" if device.upper() == "GPU" else "dense"

    def energy(self, theta):
        n, L = self.n, self.layers
        p = Process(simulator=self.sim, execution="live", num_qubits=n, precision="double")
        q = p.alloc(n)
        k = 0
        for _ in range(L):
            for i in range(n):
                RY(float(theta[k]), q[i]); k += 1
            for i in range(n - 1):
                CNOT(q[i], q[i + 1])
        for i in range(n):
            RY(float(theta[k]), q[i]); k += 1
        P = {"X": X, "Y": Y, "Z": Z}
        with obs():
            parts = []
            const = 0.0
            for c, ops in self.terms:
                if not ops:
                    const += c
                else:
                    parts.append(c * reduce(mul, [P[pa](q[qi]) for pa, qi in ops]))
            H = reduce(add, parts) + const
        return float(exp_value(H).get())

    def energies(self, thetas):
        # Ket: sem broadcasting nativo nesta versão; reconstrói o processo por avaliação (sequencial).
        return np.array([self.energy(t) for t in thetas])
