"""Benchmark: roda o VQE em um framework e grava uma linha por repetição em results.csv.
Exemplo: python bench.py --framework qiskit --model tfim --n 12 --layers 2 --opt lbfgs --device CPU --repeats 5
"""
import argparse, csv, os, time, platform
import numpy as np
from common import get_terms, exact_ground_energy, run_vqe

def make(fw):
    if fw == "qiskit":
        from qiskit_backend import QiskitVQE as C
    elif fw == "cudaq":
        from cudaq_backend import CudaQVQE as C
    elif fw == "ket":
        from ket_backend import KetVQE as C
    else:
        raise ValueError(fw)
    return C

ap = argparse.ArgumentParser()
ap.add_argument("--framework", required=True, choices=["qiskit", "cudaq", "ket"])
ap.add_argument("--model", default="tfim", choices=["tfim", "heisenberg", "h2"])
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--opt", default="cobyla", choices=["cobyla", "lbfgs"])
ap.add_argument("--maxiter", type=int, default=200)
ap.add_argument("--device", default="CPU")      # CPU | GPU (| mqpu no cudaq)
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--warmup", type=int, default=1)
ap.add_argument("--out", default="results.csv")
a = ap.parse_args()

n = 2 if a.model == "h2" else a.n
terms = get_terms(a.model, n)
e_exact = exact_ground_energy(terms, n) if n <= 18 else float("nan")
Cls = make(a.framework)

t = time.perf_counter()
b = Cls(n, terms, a.layers, a.device)
init_s = time.perf_counter() - t

for _ in range(a.warmup):                     # aquecimento (JIT/compilação, alocação de GPU)
    run_vqe(b, n, a.layers, a.opt, maxiter=20, seed=99)

new = not os.path.exists(a.out)
with open(a.out, "a", newline="") as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(["framework", "model", "n", "layers", "opt", "device", "rep", "init_s", "total_s",
                    "quantum_eval_s", "energy_calls", "grad_calls", "nit", "energy", "e_exact", "abs_err",
                    "cpu_count", "host"])
    for r in range(a.repeats):
        res = run_vqe(b, n, a.layers, a.opt, a.maxiter, seed=r)
        w.writerow([a.framework, a.model, n, a.layers, a.opt, a.device, r, f"{init_s:.4f}",
                    f"{res['total_s']:.4f}", f"{res['quantum_eval_s']:.4f}", res["energy_calls"],
                    res["grad_calls"], res["nit"], f"{res['energy']:.8f}", f"{e_exact:.8f}",
                    f"{abs(res['energy'] - e_exact):.3e}", os.cpu_count(), platform.node()])
        print(f"[{a.framework}] rep {r}: {res['total_s']:.2f}s  E={res['energy']:.6f}  (exata {e_exact:.6f})")
