"""Definições comuns a todos os frameworks: Hamiltoniano, ansatz, energia exata, otimização e cronometragem.

Convenção de termos: lista de (coeficiente, ((pauli, qubit), ...)); termo vazio = identidade.
Ansatz (idêntico nos três frameworks): L camadas de [RY em todos os qubits + cadeia de CNOT],
seguidas de uma camada final de RY. Número de parâmetros = n * (L + 1).
"""
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize

# ----------------------------------------------------------------- Hamiltonianos
def tfim_terms(n, J=1.0, h=1.0):
    """Ising de campo transverso (cadeia aberta): -J ΣZZ - h ΣX. Tem 2n-1 termos."""
    t = [(-J, (("Z", i), ("Z", i + 1))) for i in range(n - 1)]
    t += [(-h, (("X", i),)) for i in range(n)]
    return t

def heisenberg_terms(n, J=1.0):
    """Heisenberg XXX (cadeia aberta): J Σ (XX + YY + ZZ). Tem 3(n-1) termos."""
    t = []
    for i in range(n - 1):
        for p in "XYZ":
            t.append((J, ((p, i), (p, i + 1))))
    return t

def h2_terms():
    """H2 (2 qubits, 0.735 Å, redução de paridade). Valores usuais de tutoriais do Qiskit:
    CONFIRA contra a sua própria geração (PySCF/OpenFermion) antes de publicar."""
    return [
        (-1.052373245772859, ()),
        (0.39793742484318045, (("Z", 0),)),
        (-0.39793742484318045, (("Z", 1),)),
        (-0.01128010425623538, (("Z", 0), ("Z", 1))),
        (0.18093119978423156, (("X", 0), ("X", 1))),
    ]

def get_terms(model, n):
    if model == "tfim":
        return tfim_terms(n)
    if model == "heisenberg":
        return heisenberg_terms(n)
    if model == "h2":
        return h2_terms()
    raise ValueError(model)

# ----------------------------------------------------------------- energia exata
_P = {
    "I": sp.identity(2, format="csr", dtype=complex),
    "X": sp.csr_matrix([[0, 1], [1, 0]], dtype=complex),
    "Y": sp.csr_matrix([[0, -1j], [1j, 0]], dtype=complex),
    "Z": sp.csr_matrix([[1, 0], [0, -1]], dtype=complex),
}

def exact_ground_energy(terms, n):
    """Diagonalização esparsa (qubit 0 = fator mais à esquerda). Viável até ~20 qubits."""
    dim = 2 ** n
    H = sp.csr_matrix((dim, dim), dtype=complex)
    for c, ops in terms:
        d = dict((q, p) for p, q in ops)
        m = sp.identity(1, format="csr", dtype=complex)
        for q in range(n):
            m = sp.kron(m, _P[d.get(q, "I")], format="csr")
        H = H + c * m
    if dim <= 64:
        return float(np.linalg.eigvalsh(H.toarray())[0])
    return float(spla.eigsh(H, k=1, which="SA")[0][0])

# ----------------------------------------------------------------- ansatz
def n_params(n, layers):
    return n * (layers + 1)

# ----------------------------------------------------------------- otimização
def parameter_shift_grad(backend, theta):
    """Gradiente por parameter-shift (exato para portas RY). Usa backend.energies(batch):
    é aqui que o paralelismo ENTRE circuitos aparece (lote, assíncrono, multi-GPU...)."""
    P = len(theta)
    batch = np.tile(theta, (2 * P, 1))
    for k in range(P):
        batch[2 * k, k] += np.pi / 2
        batch[2 * k + 1, k] -= np.pi / 2
    e = np.asarray(backend.energies(batch))
    return 0.5 * (e[0::2] - e[1::2])

def run_vqe(backend, n, layers, optimizer="cobyla", maxiter=200, seed=0):
    """Executa um VQE completo e devolve tempos e contagens. O tempo inclui tudo após o __init__."""
    rng = np.random.default_rng(seed)
    theta0 = rng.uniform(-0.1, 0.1, n_params(n, layers))
    counters = {"energy_calls": 0, "grad_calls": 0}
    t_energy = [0.0]

    def f(x):
        t = time.perf_counter()
        v = backend.energy(x)
        t_energy[0] += time.perf_counter() - t
        counters["energy_calls"] += 1
        return v

    def g(x):
        t = time.perf_counter()
        v = parameter_shift_grad(backend, x)
        t_energy[0] += time.perf_counter() - t
        counters["grad_calls"] += 1
        return v

    t0 = time.perf_counter()
    if optimizer == "cobyla":
        res = minimize(f, theta0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.5})
    elif optimizer == "lbfgs":
        res = minimize(f, theta0, jac=g, method="L-BFGS-B", options={"maxiter": maxiter})
    else:
        raise ValueError(optimizer)
    total = time.perf_counter() - t0
    return {
        "energy": float(res.fun), "theta": res.x.tolist(), "nit": int(getattr(res, "nit", res.nfev)),
        "total_s": total, "quantum_eval_s": t_energy[0], **counters,
    }
