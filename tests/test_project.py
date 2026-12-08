"""Testes automatizados.

Executar:  python -m pytest tests -q
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

from circuits import (  # noqa: E402
    multi_control_circuit,
    multi_control_circuit_aux,
    qasm_num_qubits,
    qft_qasm_path,
    qv_qasm_path,
)
from runners import (  # noqa: E402
    depth_of,
    ket_decomp_metrics,
    ket_native_ops,
    ket_run,
    native_ops_to_qiskit,
    ops_metrics,
    qiskit_circuit_metrics,
    run_qiskit_translation,
    state_fidelity_from_zero,
)
from run_experiments import BASIS_BP, BASIS_SX, ket_mc_program, ket_qasm_program  # noqa: E402


def test_multi_control_circuit_structure():
    c = multi_control_circuit(5)
    names = [i.operation.name for i in c.data]
    assert len(names) == 5                      # X, CX, CCX, C3X, C4X
    assert [len(i.qubits) for i in c.data] == [1, 2, 3, 4, 5]
    assert multi_control_circuit(5, "hadamard").count_ops()["h"] == 5


def test_depth_of_matches_qiskit_filtered_depth():
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(4)
    qc.h(0); qc.cz(0, 1); qc.sx(1); qc.cz(1, 2); qc.cz(2, 3); qc.rz(0.3, 3); qc.cz(0, 3)
    ops = [(i.operation.name, [qc.find_bit(q).index for q in i.qubits]) for i in qc.data]
    assert depth_of(ops) == qc.depth()
    assert depth_of(ops, only_2q=True) == qc.depth(filter_function=lambda x: x.operation.name == "cz")


def test_qiskit_translation_bases_and_equivalence():
    c = multi_control_circuit(5, "hadamard")
    for basis in (BASIS_BP, BASIS_SX):
        _t, out, m = run_qiskit_translation(c, basis, 1)
        assert set(out.count_ops()) <= set(basis)
        assert m["cz_count"] == out.count_ops()["cz"]
        assert state_fidelity_from_zero(c, out) == pytest.approx(1.0, abs=1e-9)


def test_benchpress_reference_value_depends_on_qiskit_version():
    """O artigo reporta 7349 CZ (Qiskit 1.2.0)."""
    import qiskit

    _t, _o, m = run_qiskit_translation(multi_control_circuit(16), BASIS_BP, 1)
    if qiskit.__version__ == "1.2.0":
        assert m["cz_count"] == 7349
    else:
        assert 0 < m["cz_count"] <= 7349


def test_ket_native_matches_original_multicontrol():
    n = 5
    for variant in ("bench", "hadamard"):
        _r, gates = ket_run(ket_mc_program(n, variant), n, 2 * n, native=True, repeats=0)
        k = max(n, 1 + max(q for _g in gates for q in _g[2]))
        kc = native_ops_to_qiskit(gates, k)
        assert state_fidelity_from_zero(multi_control_circuit(n, variant), kc) == pytest.approx(1.0, abs=1e-9)


def test_ket_decomp_and_native_agree_on_two_qubit_counts():
    n = 6
    prog = ket_mc_program(n, "bench")
    _r, g_dec = ket_run(prog, n, n, native=False, repeats=0)
    _r, g_nat = ket_run(prog, n, n, native=True, repeats=0)
    md = ket_decomp_metrics(g_dec)
    mn = ops_metrics(ket_native_ops(g_nat))
    assert md["cz_count"] == mn["cz_count"]
    assert md["depth_2q"] == mn["depth_2q"]


def test_ket_with_auxiliary_qubits_uses_fewer_cnots():
    n = 10
    prog = ket_mc_program(n, "bench")
    _r, g0 = ket_run(prog, n, n, native=False, repeats=0)
    _r, g1 = ket_run(prog, n, 2 * n, native=False, repeats=0)
    assert ket_decomp_metrics(g1)["cz_count"] < ket_decomp_metrics(g0)["cz_count"]


def test_qv_small_equivalence_and_equal_two_qubit_counts():
    from qiskit import QuantumCircuit

    path = qv_qasm_path(8)
    ref = QuantumCircuit.from_qasm_file(path)
    _t, out, mq = run_qiskit_translation(ref, BASIS_SX, 1)
    assert state_fidelity_from_zero(ref, out) == pytest.approx(1.0, abs=1e-9)
    _r, gates = ket_run(ket_qasm_program(path), qasm_num_qubits(path), 8, native=True, repeats=0)
    kc = native_ops_to_qiskit(gates, 8)
    assert state_fidelity_from_zero(ref, kc) == pytest.approx(1.0, abs=1e-9)
    assert ops_metrics(ket_native_ops(gates))["cz_count"] == mq["cz_count"] == qiskit_circuit_metrics(ref)["gates_total"] - \
        sum(v for k, v in ref.count_ops().items() if k != "cx")


def test_make_plots_runs_on_quick_results(tmp_path):
    """Gera resultados rapidos em diretorio temporario e roda a analise (figuras e tabelas)."""
    import subprocess

    res, fig, tex = tmp_path / "res", tmp_path / "fig", tmp_path / "t.tex"
    subprocess.run([sys.executable, os.path.join(ROOT, "run_experiments.py"), "--quick", "--tag", "t", "--out", str(res),
                    "--repeats", "1"], check=True, capture_output=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "make_plots.py"), "--results", str(res), "--figures", str(fig),
                    "--tex", str(tex)], check=True, capture_output=True)
    assert (fig / "fig_mc_cz.pdf").exists() and tex.exists()


def test_ket_known_zero_observation():
    """Observacao exploratoria citada no artigo (Secao de limitacoes): uma Toffoli aplicada a qubits recem-alocados
    (todos em |0>) gera circuito vazio no alvo de captura do Ket, enquanto o circuito do Benchpress (que comeca com X)
    nao e eliminado. O teste documenta o comportamento da versao 0.10.5; pode precisar de ajuste em versoes futuras."""
    from ket import X, ctrl

    def toffoli_on_zero(q):
        ctrl(q[:2], X)(q[2])

    _r, g = ket_run(toffoli_on_zero, 3, 3, native=True, repeats=0)
    assert not g  # circuito nativo vazio
    _r, g = ket_run(ket_mc_program(3, "bench"), 3, 3, native=True, repeats=0)
    assert g  # o circuito do Benchpress nao e eliminado


def test_qiskit_mcx_with_auxiliaries_is_equivalent_and_cheaper():
    """MCX com auxiliares (v-chain e recursivo) equivale ao circuito original e o v-chain usa menos CZ que a sintese sem auxiliares."""
    for variant in ("bench", "hadamard"):
        ref = multi_control_circuit(7, variant)
        for mode in ("vchain", "recursive"):
            _t, out, _m = run_qiskit_translation(multi_control_circuit_aux(7, mode, variant), BASIS_BP, 1)
            assert state_fidelity_from_zero(ref, out) == pytest.approx(1.0, abs=1e-9)
    _t, _o, m_no = run_qiskit_translation(multi_control_circuit(12), BASIS_BP, 1)
    _t, _o, m_v = run_qiskit_translation(multi_control_circuit_aux(12, "vchain"), BASIS_BP, 1)
    assert m_v["cz_count"] < m_no["cz_count"]


def test_qft_small_equivalence_with_nontrivial_input():
    from qiskit import QuantumCircuit

    n = 8
    path = qft_qasm_path(n)
    prefix = [i for i in range(n) if i % 3 == 1]
    ref = QuantumCircuit(n)
    ref.x(prefix)
    ref.compose(QuantumCircuit.from_qasm_file(path), inplace=True)
    _t, out, mq = run_qiskit_translation(ref, BASIS_SX, 1)
    assert state_fidelity_from_zero(ref, out) == pytest.approx(1.0, abs=1e-9)
    _r, gates = ket_run(ket_qasm_program(path, prefix), n, n, native=True, repeats=0)
    assert state_fidelity_from_zero(ref, native_ops_to_qiskit(gates, n)) == pytest.approx(1.0, abs=1e-9)
    assert ops_metrics(ket_native_ops(gates))["cz_count"] == mq["cz_count"]


def test_ket_drops_negligible_rotation_and_cnot_pair():
    """Observacao controlada citada no artigo (QFT): RZ(1e-12) entre dois CNOT iguais e removido junto com os CNOT;
    RZ(1e-9) nao. O Qiskit (traducao) nao faz isso. Documenta o comportamento do Ket 0.10.5."""
    from ket import CNOT, RZ, H

    def counts(angle):
        def prog(q):
            H(q[0]); CNOT(q[0], q[1]); RZ(angle, q[1]); CNOT(q[0], q[1])
        _r, g = ket_run(prog, 2, 2, native=False, repeats=0)
        return ket_decomp_metrics(g)["cz_count"]

    assert counts(0.1) == 2
    assert counts(1e-9) == 2
    assert counts(1e-12) == 0
