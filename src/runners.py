"""Execucao e metricas: Qiskit (estagio de traducao, como no Benchpress) e Ket (alvo de captura).

Metricas (as mesmas do Benchpress): numero de portas de 2 qubits (CZ), profundidade de 2 qubits
(`depth_2q`, so conta as portas de 2 qubits) e tempo. Adicionalmente: total de portas e profundidade total.
Nada aqui simula hardware: ha apenas compilacao/decomposicao e (nos testes de equivalencia) simulacao de
vetor de estado em CPU.
"""
import json
import time

import numpy as np

# ----------------------------------------------------------------------------- utilitarios de metricas


def depth_of(ops, only_2q=False):
    """Profundidade de uma lista de operacoes [(nome, qubits)].
    only_2q=True: considera apenas as portas de 2 qubits (equivale ao `depth(filter_function=cz)` do Qiskit)."""
    level = {}
    best = 0
    for _name, qubits in ops:
        if only_2q and len(qubits) < 2:
            continue
        d = 1 + max((level.get(q, 0) for q in qubits), default=0)
        for q in qubits:
            level[q] = d
        best = max(best, d)
    return best


def ops_metrics(ops):
    """ops: [(nome, qubits)] ja no conjunto nativo {rz, sx, sxdg, x, cz, ...}."""
    cz = sum(1 for n, q in ops if len(q) == 2)
    return {
        "gates_total": len(ops),
        "cz_count": cz,
        "depth_total": depth_of(ops),
        "depth_2q": depth_of(ops, only_2q=True),
    }


# ----------------------------------------------------------------------------- Qiskit


def qiskit_circuit_metrics(circ):
    ops = circ.count_ops()
    return {
        "gates_total": int(sum(ops.values())),
        "cz_count": int(ops.get("cz", 0)),
        "depth_total": int(circ.depth()),
        "depth_2q": int(circ.depth(filter_function=lambda x: x.operation.name == "cz")),
    }


def run_qiskit_translation(circ, basis_gates, repeats=5):
    """Mede o estagio de TRADUCAO do pass manager de nivel 1, igual ao teste de manipulacao do Benchpress
    (generate_preset_pass_manager(1, basis_gates=...).translation). Retorna (lista de tempos, circuito, metricas)."""
    from qiskit.passmanager import PropertySet
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    translate = generate_preset_pass_manager(1, basis_gates=list(basis_gates)).translation
    times = []
    out = None
    for _ in range(repeats + 1):  # 1 aquecimento
        translate.property_set = PropertySet()
        t0 = time.perf_counter()
        out = translate.run(circ)
        times.append(time.perf_counter() - t0)
    return times[1:], out, qiskit_circuit_metrics(out)


# ----------------------------------------------------------------------------- Ket


def ket_run(program, n_logical, num_qubits, native, repeats=3):
    """Executa `program(q)` (que emite portas no registrador q) em um alvo de captura do Ket.

    num_qubits: qubits disponiveis ao compilador (n_logical + auxiliares permitidos).
    native=False: Libket decompõe em U/CNOT e entrega a lista decomposta (tempo = Libket + JSON).
    native=True : alem disso traduz para o conjunto nativo {rz, sx, sxdg, cz} via callbacks Python.
    Retorna lista de dicts {t_build, t_compile} e as portas capturadas da ultima repeticao."""
    from ket import Process, sample

    from ket_capture import CaptureTarget

    rows = []
    gates = None
    for rep in range(repeats + 1):  # 1 aquecimento
        cap = CaptureTarget(num_qubits=num_qubits, native=native)
        t0 = time.perf_counter()
        p = Process(execution_target=cap)
        q = p.alloc(n_logical)
        program(q)
        t1 = time.perf_counter()
        sample(q).get()  # dispara decomposicao/compilacao e a entrega ao alvo
        t2 = time.perf_counter()
        gates = cap.gates
        if rep > 0:
            rows.append({"t_build": t1 - t0, "t_compile": t2 - t1})
    return rows, gates


def ket_native_ops(gates):
    """Lista [(nome, qubits)] do circuito nativo capturado (native=True)."""
    return [(g[0], list(g[2])) for g in gates]


def ket_decomp_metrics(gates):
    """Metricas do circuito decomposto em U/CNOT (native=False): portas de 2 qubits e profundidade de 2 qubits.
    Portas de 1 qubit: U gerados pela decomposicao + portas nao controladas."""
    ops2 = []
    n1 = 0
    touched = set()
    for g in gates:
        touched.add(g["target"])
        touched.update(g["control"])
        dec = g["decomposed"]
        if dec is None:
            if g["control"]:
                raise ValueError(f"porta controlada sem decomposicao: {g}")
            n1 += 1
            continue
        for item in dec:
            if "CNOT" in item:
                c, t = item["CNOT"]
                ops2.append(("cnot", [c, t]))
                touched.update((c, t))
            else:
                n1 += 1
    return {
        "cz_count": len(ops2),
        "depth_2q": depth_of(ops2, only_2q=True),
        "gates_1q": n1,
        "qubits_used": len(touched),
    }


def used_qubits(ops):
    return len({q for _n, qs in ops for q in qs})


def native_ops_to_qiskit(ops_with_params, num_qubits):
    """Converte o circuito nativo do Ket (lista [nome, [params], [qubits]]) em QuantumCircuit do Qiskit."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(num_qubits)
    for name, params, qubits in ops_with_params:
        if name == "rz":
            qc.rz(params[0], qubits[0])
        elif name == "sx":
            qc.sx(qubits[0])
        elif name == "sxdg":
            qc.sxdg(qubits[0])
        elif name == "x":
            qc.x(qubits[0])
        elif name == "cz":
            qc.cz(qubits[0], qubits[1])
        else:
            raise NotImplementedError(f"porta nativa nao mapeada: {name}")
    return qc


# ----------------------------------------------------------------------------- equivalencia


def state_fidelity_from_zero(circ_a, circ_b):
    """|<a|b>|^2 entre os estados finais de dois circuitos aplicados a |0...0> (fase global ignorada).
    Se um tem mais qubits (auxiliares), o outro e estendido com qubits ociosos."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    n = max(circ_a.num_qubits, circ_b.num_qubits)

    def pad(c):
        if c.num_qubits == n:
            return c
        out = QuantumCircuit(n)
        out.compose(c, range(c.num_qubits), inplace=True)
        return out

    sa = Statevector(pad(circ_a))
    sb = Statevector(pad(circ_b))
    return float(abs(np.vdot(sa.data, sb.data)) ** 2)


def environment_info():
    import platform
    import sys
    from importlib.metadata import PackageNotFoundError, version

    def v(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    cpu = None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    import os

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": cpu or platform.processor(),
        "cpu_count": os.cpu_count(),
        "qiskit": v("qiskit"),
        "ket-lang": v("ket-lang"),
        "numpy": v("numpy"),
        "scipy": v("scipy"),
    }


if __name__ == "__main__":
    print(json.dumps(environment_info(), indent=2))
