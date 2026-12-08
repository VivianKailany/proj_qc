"""CUDA-Q. Modelo: kernels compilados + cudaq.observe; paralelismo entre circuitos via observe_async (e multi-QPU)."""
import numpy as np
import cudaq
from common import n_params

@cudaq.kernel
def ansatz(theta: list[float], n: int, layers: int):
    q = cudaq.qvector(n)
    k = 0
    for _ in range(layers):
        for i in range(n):
            ry(theta[k], q[i])
            k += 1
        for i in range(n - 1):
            x.ctrl(q[i], q[i + 1])
    for i in range(n):
        ry(theta[k], q[i])
        k += 1

def to_spin_op(terms):
    S = {"X": cudaq.spin.x, "Y": cudaq.spin.y, "Z": cudaq.spin.z}
    H = None
    for c, ops in terms:
        t = c * cudaq.spin.i(0) if not ops else None
        if ops:
            t = c
            for p, q in ops:
                t = t * S[p](q)
        H = t if H is None else H + t
    return H

class CudaQVQE:
    name = "cudaq"
    def __init__(self, n, terms, layers, device="CPU", threads=None):
        # "nvidia" = 1 GPU; "nvidia" com option "mqpu" = várias GPUs como QPUs virtuais; "qpp-cpu" = CPU
        if device.upper() == "GPU":
            cudaq.set_target("nvidia")
        elif device.lower() == "mqpu":
            cudaq.set_target("nvidia", option="mqpu")
        else:
            cudaq.set_target("qpp-cpu")
        self.n, self.layers = n, layers
        self.H = to_spin_op(terms)
        self.nq = max(1, cudaq.get_target().num_qpus())

    def energy(self, theta):
        return float(cudaq.observe(ansatz, self.H, list(map(float, theta)), self.n, self.layers).expectation())

    def energies(self, thetas):
        futs = [cudaq.observe_async(ansatz, self.H, list(map(float, t)), self.n, self.layers, qpu_id=i % self.nq)
                for i, t in enumerate(thetas)]
        return np.array([f.get().expectation() for f in futs])
