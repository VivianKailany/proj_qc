#!/usr/bin/env python3
"""Script UNICO de experimentos: recorte do Benchpress (Qiskit) + extensao com Ket, so em simulador/CPU.

Experimentos
  mc : decomposicao de portas multi-controladas (teste `test_multi_control_decompose` do Benchpress),
       n = 4..16 qubits, variantes 'bench' (original) e 'hadamard' (entrada em superposicao).
  mcaux : o mesmo circuito multi-controlado no Qiskit com portas MCX sintetizadas COM qubits auxiliares
       (MCXVChain e MCXRecursive) -- extensao deste trabalho.
  qv : troca de base de circuitos Quantum Volume (`test_QV100_basis_change`), N = 10..100 qubits.
  qft: troca de base de circuitos QFT do Benchpress, N = 10..100 qubits (extensao: o Benchpress usa esses arquivos
       nos testes de transpilacao para dispositivo, nao nos de manipulacao).
Metricas: tempo de compilacao, portas de 2 qubits, profundidade de 2 qubits, total de portas, profundidade,
          qubits usados (auxiliares) e equivalencia dos estados finais (vetor de estado a partir de |0..0>).

Uso:
  python run_experiments.py                 # completo (alguns minutos)
  python run_experiments.py --quick         # teste rapido (menos de 1 minuto)
  python run_experiments.py --frameworks qiskit --tag qiskit-1.2.0   # so Qiskit (ex.: venv com Qiskit 1.2.0)
Saidas em results/: raw_<tag>.csv, equivalence_<tag>.csv, environment_<tag>.json
"""
import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

from circuits import (  # noqa: E402
    multi_control_circuit,
    multi_control_circuit_aux,
    qasm_num_qubits,
    qft_qasm_path,
    qv_qasm_path,
)
from runners import (  # noqa: E402
    environment_info,
    ket_decomp_metrics,
    ket_native_ops,
    ket_run,
    native_ops_to_qiskit,
    ops_metrics,
    run_qiskit_translation,
    state_fidelity_from_zero,
    used_qubits,
)

BASIS_BP = ["rx", "ry", "rz", "cz"]      # base do teste multi_control_decompose (Benchpress)
BASIS_SX = ["sx", "x", "rz", "cz"]       # base do teste QV_basis_change (Benchpress); alinhada ao nativo do Ket

RAW_FIELDS = ["experiment", "variant", "n", "sdk", "sdk_version", "config", "rep", "t_build_s", "t_compile_s",
              "gates_total", "cz_count", "depth_total", "depth_2q", "gates_1q", "qubits_used", "qubits_available"]
EQ_FIELDS = ["experiment", "variant", "n", "subject", "fidelity", "qubits_used"]


def ket_mc_program(n, variant):
    def program(q):
        from ket import H, X, ctrl

        if variant == "hadamard":
            for i in range(n):
                H(q[i])
        X(q[0])
        for j in range(1, n):
            ctrl(q[:j], X)(q[j])

    return program


def ket_qasm_program(path, prefix=()):
    def program(q):
        from ket import X, qasm

        for i in prefix:       # prepara um estado de entrada nao trivial (usado so na equivalencia da QFT)
            X(q[i])
        qasm(q, path=path)

    return program


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="versao reduzida para testar o ambiente")
    ap.add_argument("--frameworks", default="qiskit,ket", help="qiskit,ket (padrao) ou apenas um deles")
    ap.add_argument("--repeats", type=int, default=None, help="repeticoes de tempo (padrao 7; 2 no --quick)")
    ap.add_argument("--tag", default="main", help="rotulo dos arquivos de saida")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--skip-equivalence", action="store_true")
    ap.add_argument("--parts", default="mc,mcaux,qv,qft,equiv,equiv_new",
                    help="etapas: mc,mcaux,qv,qft,equiv,equiv_new (padrao: todas)")
    ap.add_argument("--append", action="store_true", help="acrescenta aos CSV existentes (para rodar em etapas)")
    args = ap.parse_args()

    fw = set(args.frameworks.split(","))
    parts = set(args.parts.split(","))
    repeats = args.repeats or (2 if args.quick else 7)
    ket_native_repeats = max(1, min(repeats, 3))
    mc_ns = [4, 8, 12, 16] if args.quick else list(range(4, 17))
    qv_ns = [10, 20] if args.quick else [10, 20, 40, 60, 80, 100]
    eq_mc_ns = [3, 4, 6] if args.quick else [3, 4, 5, 6, 7, 8]
    eq_qv_ns = [4, 8] if args.quick else [4, 8, 12, 16]
    qft_ns = [10, 20] if args.quick else [10, 20, 40, 60, 80, 100]
    eq_qft_ns = [4, 8] if args.quick else [4, 8, 12, 16]
    eq_aux_ns = [4, 5, 6] if args.quick else [4, 5, 6, 7, 8]
    os.makedirs(args.out, exist_ok=True)

    env = environment_info()
    env.update({"frameworks": sorted(fw), "repeats": repeats, "quick": args.quick, "tag": args.tag,
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    with open(os.path.join(args.out, f"environment_{args.tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(env, fh, indent=2)

    def open_csv(name, fields):
        path = os.path.join(args.out, name)
        fresh = not (args.append and os.path.exists(path) and os.path.getsize(path) > 0)
        fh = open(path, "w" if fresh else "a", newline="", encoding="utf-8")
        w = csv.DictWriter(fh, fieldnames=fields)
        if fresh:
            w.writeheader()
        return fh, w

    raw_fh, raw = open_csv(f"raw_{args.tag}.csv", RAW_FIELDS)
    eq_fh, eq = open_csv(f"equivalence_{args.tag}.csv", EQ_FIELDS)

    def emit(**kw):
        row = {k: kw.get(k, "") for k in RAW_FIELDS}
        raw.writerow(row)
        raw_fh.flush()

    def emit_eq(**kw):
        eq.writerow({k: kw.get(k, "") for k in EQ_FIELDS})
        eq_fh.flush()

    qv_ver, ket_ver = env["qiskit"], env["ket-lang"]

    # ------------------------------------------------------------------ Qiskit
    if "qiskit" in fw:
        from qiskit import QuantumCircuit

        for variant in ("bench", "hadamard") if "mc" in parts else ():
            for n in mc_ns:
                circ = multi_control_circuit(n, variant)
                for cfg, basis in (("translate_rx_ry_rz_cz", BASIS_BP), ("translate_sx_x_rz_cz", BASIS_SX)):
                    times, _out, m = run_qiskit_translation(circ, basis, repeats)
                    for rep, t in enumerate(times):
                        emit(experiment="mc", variant=variant, n=n, sdk="qiskit", sdk_version=qv_ver, config=cfg,
                             rep=rep, t_build_s="", t_compile_s=t, qubits_used=n, qubits_available=n, **m)
                print(f"[qiskit] mc {variant} n={n} ok", flush=True)
        for n in qv_ns if "qv" in parts else ():
            path = qv_qasm_path(n)
            t0 = time.perf_counter()
            circ = QuantumCircuit.from_qasm_file(path)
            t_load = time.perf_counter() - t0
            times, _out, m = run_qiskit_translation(circ, BASIS_SX, repeats if n < 60 else 3)
            for rep, t in enumerate(times):
                emit(experiment="qv", variant="-", n=n, sdk="qiskit", sdk_version=qv_ver,
                     config="translate_sx_x_rz_cz", rep=rep, t_build_s=t_load, t_compile_s=t,
                     qubits_used=n, qubits_available=n, **m)
            print(f"[qiskit] qv N={n} ok", flush=True)

        for variant in ("bench", "hadamard") if "mcaux" in parts else ():
            for n in mc_ns:
                for mode in ("vchain", "recursive"):
                    circ = multi_control_circuit_aux(n, mode, variant)
                    times, _out, m = run_qiskit_translation(circ, BASIS_BP, repeats)
                    for rep, t in enumerate(times):
                        emit(experiment="mc", variant=variant, n=n, sdk="qiskit", sdk_version=qv_ver,
                             config=f"translate_rx_ry_rz_cz+mcx_{mode}", rep=rep, t_build_s="", t_compile_s=t,
                             qubits_used=circ.num_qubits, qubits_available=circ.num_qubits, **m)
                print(f"[qiskit] mcaux {variant} n={n} ok", flush=True)
        for n in qft_ns if "qft" in parts else ():
            path = qft_qasm_path(n)
            t0 = time.perf_counter()
            circ = QuantumCircuit.from_qasm_file(path)
            t_load = time.perf_counter() - t0
            times, _out, m = run_qiskit_translation(circ, BASIS_SX, repeats if n < 60 else 3)
            for rep, t in enumerate(times):
                emit(experiment="qft", variant="-", n=n, sdk="qiskit", sdk_version=qv_ver,
                     config="translate_sx_x_rz_cz", rep=rep, t_build_s=t_load, t_compile_s=t,
                     qubits_used=n, qubits_available=n, **m)
            print(f"[qiskit] qft N={n} ok", flush=True)

    # ------------------------------------------------------------------ Ket
    if "ket" in fw:
        for variant in ("bench", "hadamard") if "mc" in parts else ():
            for n in mc_ns:
                prog = ket_mc_program(n, variant)
                for nq_label, nq in (("nq=n", n), ("nq=2n", 2 * n)):
                    rows, gates = ket_run(prog, n, nq, native=False, repeats=repeats)
                    m = ket_decomp_metrics(gates)
                    for rep, r in enumerate(rows):
                        emit(experiment="mc", variant=variant, n=n, sdk="ket", sdk_version=ket_ver,
                             config=f"decomp_{nq_label}", rep=rep, t_build_s=r["t_build"],
                             t_compile_s=r["t_compile"], qubits_available=nq, **m)
                    rows, gates = ket_run(prog, n, nq, native=True, repeats=ket_native_repeats)
                    ops = ket_native_ops(gates)
                    m = ops_metrics(ops)
                    for rep, r in enumerate(rows):
                        emit(experiment="mc", variant=variant, n=n, sdk="ket", sdk_version=ket_ver,
                             config=f"native_{nq_label}", rep=rep, t_build_s=r["t_build"],
                             t_compile_s=r["t_compile"], qubits_used=max(n, used_qubits(ops)),
                             qubits_available=nq, **m)
                print(f"[ket] mc {variant} n={n} ok", flush=True)
        for n in qv_ns if "qv" in parts else ():
            prog = ket_qasm_program(qv_qasm_path(n))
            rows, gates = ket_run(prog, n, n, native=False, repeats=repeats if n < 100 else 3)
            m = ket_decomp_metrics(gates)
            for rep, r in enumerate(rows):
                emit(experiment="qv", variant="-", n=n, sdk="ket", sdk_version=ket_ver, config="decomp_nq=n",
                     rep=rep, t_build_s=r["t_build"], t_compile_s=r["t_compile"], qubits_available=n, **m)
            rows, gates = ket_run(prog, n, n, native=True, repeats=ket_native_repeats if n < 100 else 1)
            ops = ket_native_ops(gates)
            m = ops_metrics(ops)
            for rep, r in enumerate(rows):
                emit(experiment="qv", variant="-", n=n, sdk="ket", sdk_version=ket_ver, config="native_nq=n",
                     rep=rep, t_build_s=r["t_build"], t_compile_s=r["t_compile"],
                     qubits_used=max(n, used_qubits(ops)), qubits_available=n, **m)
            print(f"[ket] qv N={n} ok", flush=True)

        for n in qft_ns if "qft" in parts else ():
            prog = ket_qasm_program(qft_qasm_path(n))
            rows, gates = ket_run(prog, n, n, native=False, repeats=repeats if n < 100 else 3)
            m = ket_decomp_metrics(gates)
            for rep, r in enumerate(rows):
                emit(experiment="qft", variant="-", n=n, sdk="ket", sdk_version=ket_ver, config="decomp_nq=n",
                     rep=rep, t_build_s=r["t_build"], t_compile_s=r["t_compile"], qubits_available=n, **m)
            rows, gates = ket_run(prog, n, n, native=True, repeats=ket_native_repeats if n < 100 else 1)
            ops = ket_native_ops(gates)
            m = ops_metrics(ops)
            for rep, r in enumerate(rows):
                emit(experiment="qft", variant="-", n=n, sdk="ket", sdk_version=ket_ver, config="native_nq=n",
                     rep=rep, t_build_s=r["t_build"], t_compile_s=r["t_compile"],
                     qubits_used=max(n, used_qubits(ops)), qubits_available=n, **m)
            print(f"[ket] qft N={n} ok", flush=True)

    # ------------------------------------------------------------------ Equivalencia (vetor de estado, CPU)
    if not args.skip_equivalence and "equiv" in parts:
        from qiskit import QuantumCircuit

        for variant in ("bench", "hadamard"):
            for n in eq_mc_ns:
                ref = multi_control_circuit(n, variant)
                if "qiskit" in fw:
                    for cfg, basis in (("qiskit_rx_ry_rz_cz", BASIS_BP), ("qiskit_sx_x_rz_cz", BASIS_SX)):
                        _t, out, _m = run_qiskit_translation(ref, basis, 1)
                        emit_eq(experiment="mc", variant=variant, n=n, subject=cfg,
                                fidelity=state_fidelity_from_zero(ref, out), qubits_used=n)
                if "ket" in fw:
                    for nq_label, nq in (("nq=n", n), ("nq=2n", 2 * n)):
                        _rows, gates = ket_run(ket_mc_program(n, variant), n, nq, native=True, repeats=0)
                        k = max(n, used_qubits(ket_native_ops(gates)))
                        kc = native_ops_to_qiskit(gates, k)
                        emit_eq(experiment="mc", variant=variant, n=n, subject=f"ket_native_{nq_label}",
                                fidelity=state_fidelity_from_zero(ref, kc), qubits_used=k)
                print(f"[equiv] mc {variant} n={n} ok", flush=True)
        for n in eq_qv_ns:
            path = qv_qasm_path(n)
            ref = QuantumCircuit.from_qasm_file(path)
            if "qiskit" in fw:
                _t, out, _m = run_qiskit_translation(ref, BASIS_SX, 1)
                emit_eq(experiment="qv", variant="-", n=n, subject="qiskit_sx_x_rz_cz",
                        fidelity=state_fidelity_from_zero(ref, out), qubits_used=n)
            if "ket" in fw:
                _rows, gates = ket_run(ket_qasm_program(path), qasm_num_qubits(path), n, native=True, repeats=0)
                k = max(n, used_qubits(ket_native_ops(gates)))
                kc = native_ops_to_qiskit(gates, k)
                emit_eq(experiment="qv", variant="-", n=n, subject="ket_native_nq=n",
                        fidelity=state_fidelity_from_zero(ref, kc), qubits_used=k)
            print(f"[equiv] qv N={n} ok", flush=True)

    if not args.skip_equivalence and "equiv_new" in parts:
        from qiskit import QuantumCircuit

        for variant in ("bench", "hadamard"):
            for n in eq_aux_ns:
                ref = multi_control_circuit(n, variant)
                if "qiskit" in fw:
                    for mode in ("vchain", "recursive"):
                        _t, out, _m = run_qiskit_translation(multi_control_circuit_aux(n, mode, variant), BASIS_BP, 1)
                        emit_eq(experiment="mc", variant=variant, n=n, subject=f"qiskit_aux_{mode}",
                                fidelity=state_fidelity_from_zero(ref, out), qubits_used=out.num_qubits)
                print(f"[equiv] mcaux {variant} n={n} ok", flush=True)
        for n in eq_qft_ns:
            path = qft_qasm_path(n)
            prefix = [i for i in range(n) if i % 3 == 1]   # entrada nao trivial: X em alguns qubits
            ref = QuantumCircuit(n)
            ref.x(prefix)
            ref.compose(QuantumCircuit.from_qasm_file(path), inplace=True)
            if "qiskit" in fw:
                _t, out, _m = run_qiskit_translation(ref, BASIS_SX, 1)
                emit_eq(experiment="qft", variant="-", n=n, subject="qiskit_sx_x_rz_cz",
                        fidelity=state_fidelity_from_zero(ref, out), qubits_used=n)
            if "ket" in fw:
                _rows, gates = ket_run(ket_qasm_program(path, prefix), n, n, native=True, repeats=0)
                k = max(n, used_qubits(ket_native_ops(gates)))
                emit_eq(experiment="qft", variant="-", n=n, subject="ket_native_nq=n",
                        fidelity=state_fidelity_from_zero(ref, native_ops_to_qiskit(gates, k)), qubits_used=k)
            print(f"[equiv] qft N={n} ok", flush=True)

    raw_fh.close()
    eq_fh.close()
    print(f"\nConcluido. Resultados em {args.out}/ (tag={args.tag})")


if __name__ == "__main__":
    main()
