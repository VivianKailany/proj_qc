"""Testes v2: auxiliares, equivalencia, processamento de dados, integracao, regressao.

Executar:  python -m pytest tests -q        (CPU, sem GPU/cluster/credenciais)
"""
import hashlib
import json
import os
import subprocess
import sys
import warnings

import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import qiskit  # noqa: E402

import analyze_v2 as an  # noqa: E402
from circuits import (  # noqa: E402
    multi_control_circuit,
    multi_control_circuit_aux,
    multi_control_circuit_hls,
    qasm_num_qubits,
    qft_qasm_path,
    qv_qasm_path,
)
from run_experiments import ket_mc_program  # noqa: E402
from runners import (  # noqa: E402
    depth_of,
    ket_decomp_metrics,
    ket_native_ops,
    ket_run,
    native_ops_to_qiskit,
    ops_metrics,
    run_qiskit_translation,
    state_fidelity_from_zero,
    used_qubits,
)

BP = ["rx", "ry", "rz", "cz"]
QV = tuple(int(x) for x in qiskit.__version__.split(".")[:2])
modern = pytest.mark.skipif(QV < (2, 1), reason="MCXGate + HLS com auxiliares requer Qiskit >= 2.1")


def aux_touched(out, n):
    return len({out.find_bit(q).index for i in out.data for q in i.qubits if out.find_bit(q).index >= n})


# ----------------------------------------------------------------------------- unitarios: circuitos
def test_circuit_widths_and_controls():
    n = 9
    assert multi_control_circuit(n).num_qubits == n
    assert [len(i.qubits) for i in multi_control_circuit(n).data] == list(range(1, n + 1))   # 0..n-1 controles
    assert multi_control_circuit_hls(n, 4).num_qubits == n + 4
    assert multi_control_circuit_aux(n, "vchain").num_qubits == n + (n - 3)
    assert multi_control_circuit_aux(n, "recursive").num_qubits == n + 1
    # o alvo de cada porta e o qubit k e os controles sao 0..k-1
    for k, inst in enumerate(multi_control_circuit_hls(n, 2).data):
        idx = [multi_control_circuit_hls(n, 2).find_bit(q).index for q in inst.qubits]
        assert idx == list(range(k + 1))


def test_qasm_files_and_sizes():
    assert qasm_num_qubits(qv_qasm_path(8)) == 8
    assert qasm_num_qubits(qft_qasm_path(8)) == 8
    for n in (10, 100):
        text = open(qv_qasm_path(n), encoding="utf-8").read()
        assert text.count("\ncx ") == int(1.5 * n * n)         # 1,5 N^2 portas de 2 qubits


def test_gate_counting_and_depth_helpers():
    ops = [("rz", [0]), ("cz", [0, 1]), ("sx", [1]), ("cz", [1, 2]), ("cz", [0, 2])]
    m = ops_metrics(ops)
    assert (m["gates_total"], m["cz_count"], m["depth_2q"]) == (5, 3, 3)
    assert depth_of(ops) == 5


def test_ket_decomp_metrics_on_synthetic_gates():
    gates = [{"gate": "PauliX", "target": 2, "control": [0], "decomposed": [{"CNOT": [0, 2]}]},
             {"gate": "Hadamard", "target": 1, "control": [], "decomposed": None},
             {"gate": "PauliX", "target": 5, "control": [0, 1], "decomposed": [{"CNOT": [3, 5]}, {"U": [0, 5]}, {"CNOT": [0, 3]}]}]
    m = ket_decomp_metrics(gates)
    assert m["cz_count"] == 3 and m["qubits_used"] == 5 and m["gates_1q"] == 2
    with pytest.raises(ValueError):
        ket_decomp_metrics([{"gate": "PauliX", "target": 1, "control": [0], "decomposed": None}])


# ----------------------------------------------------------------------------- auxiliares REALMENTE usados
@modern
def test_qiskit_hls_uses_auxiliaries_actually_in_output_circuit():
    n = 12
    _t, out0, m0 = run_qiskit_translation(multi_control_circuit_hls(n, 0), BP, 1)
    _t, out1, m1 = run_qiskit_translation(multi_control_circuit_hls(n, 1), BP, 1)
    _t, out8, m8 = run_qiskit_translation(multi_control_circuit_hls(n, 8), BP, 1)
    assert aux_touched(out0, n) == 0 and aux_touched(out1, n) == 1 and 1 <= aux_touched(out8, n) <= 8
    assert m1["cz_count"] < m0["cz_count"] and m8["cz_count"] <= m1["cz_count"]


def test_qiskit_legacy_vchain_uses_auxiliaries():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _t, out, m = run_qiskit_translation(multi_control_circuit_aux(10, "vchain"), BP, 1)
    assert aux_touched(out, 10) >= 1
    _t, _o, m0 = run_qiskit_translation(multi_control_circuit(10), BP, 1)
    assert m["cz_count"] < m0["cz_count"]


def test_ket_capacity_is_used_up_to_a_limit():
    n = 12
    prog = ket_mc_program(n, "bench")
    used = {}
    for m_cap in (0, 1, 4, n):
        _r, g = ket_run(prog, n, n + m_cap, native=True, repeats=0)
        used[m_cap] = max(n, used_qubits(ket_native_ops(g))) - n
    assert used[0] == 0 and used[1] == 1 and used[4] == 4
    assert used[n] == n - 3           # a maior porta (n-1 controles) usa no maximo n-3 auxiliares


# ----------------------------------------------------------------------------- equivalencia (vetor de estado, fase global ignorada)
@pytest.mark.parametrize("variant", ["bench", "hadamard"])
def test_equivalence_all_configurations_small_n(variant):
    n = 6
    ref = multi_control_circuit(n, variant)
    circuits = {"noaux": multi_control_circuit(n, variant), "legacy_v": multi_control_circuit_aux(n, "vchain", variant),
                "legacy_r": multi_control_circuit_aux(n, "recursive", variant),
                "hls1": multi_control_circuit_hls(n, 1, variant), "hls3": multi_control_circuit_hls(n, 3, variant)}
    outs = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, c in circuits.items():
            _t, outs[name], _m = run_qiskit_translation(c, BP, 1)
            # fidelidade 1 com o original estendido por qubits ociosos => auxiliares devolvidos a |0>
            assert state_fidelity_from_zero(ref, outs[name]) == pytest.approx(1.0, abs=1e-9)
    for m_cap in (0, n):
        _r, g = ket_run(ket_mc_program(n, variant), n, n + m_cap, native=True, repeats=0)
        kc = native_ops_to_qiskit(g, max(n, used_qubits(ket_native_ops(g))))
        assert state_fidelity_from_zero(ref, kc) == pytest.approx(1.0, abs=1e-9)
        assert state_fidelity_from_zero(outs["noaux"], kc) == pytest.approx(1.0, abs=1e-9)   # Qiskit x Ket direto


def test_equivalence_detects_a_wrong_circuit():
    ref = multi_control_circuit(5, "hadamard")
    wrong = multi_control_circuit(5, "hadamard")
    wrong.z(2)
    assert state_fidelity_from_zero(ref, wrong) < 0.999


# ----------------------------------------------------------------------------- processamento de dados e regressao
def fake_raw(**over):
    base = dict(run_id="r1", family="mc", variant="bench", n_logical=4, tool="ket", tool_version="0.10.5",
                config_id="ket_aux", mode="decomp", aux_reserved=4, rep=0, t_build_s=0.001, t_compile_s=0.002,
                cz_count=0, cnot_count=19, gates_2q=19, gates_total=None, depth_total=None, depth_2q=14,
                aux_used=1, qubits_total=5, status="ok", error="", note="")
    base.update(over)
    return base


def test_validate_raw_detects_duplicates_failures_and_mixed_versions():
    ok = pd.DataFrame([fake_raw(rep=0), fake_raw(rep=1)])
    assert an.validate_raw(ok)["falhas"] == 0
    with pytest.raises(an.DataIntegrityError):                       # duplicata
        an.validate_raw(pd.DataFrame([fake_raw(rep=0), fake_raw(rep=0)]))
    with pytest.raises(an.DataIntegrityError):                       # mistura de versoes na mesma execucao
        an.validate_raw(pd.DataFrame([fake_raw(rep=0), fake_raw(rep=1, config_id="ket_noaux", tool_version="0.9.0")]))
    with pytest.raises(an.DataIntegrityError):                       # contagem varia entre repeticoes
        an.validate_raw(pd.DataFrame([fake_raw(rep=0), fake_raw(rep=1, gates_2q=20)]))
    failed = pd.DataFrame([fake_raw(rep=0), fake_raw(config_id="ket_noaux", status="failed", error="X", gates_2q=None)])
    rep = an.validate_raw(failed)
    assert rep["falhas"] == 1
    S = an.summarize(failed.assign(role="new"))
    assert "ket_noaux" not in set(S.config_id)                       # falha nunca vira resultado valido


def test_summary_missing_series_raises_instead_of_silently_dropping():
    """REGRESSAO da Figura 4: serie esperada ausente deve gerar erro, nunca um grafico sem a serie."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [fake_raw(n_logical=n, config_id="ket_noaux", aux_reserved=0, aux_used=0, rep=0) for n in (4, 8)]
    S = an.attach_keys(an.summarize(pd.DataFrame(rows).assign(role="new")), "1.2.0")
    fig, ax = plt.subplots()
    an.plot_lines(ax, S, ["k_noaux"], "gates_2q", {"old": "1.2.0", "new": "2.6.3", "ket": "0.10.5"})
    with pytest.raises(an.MissingSeriesError):
        an.plot_lines(ax, S, ["k_noaux", "k_aux"], "gates_2q", {"old": "1.2.0", "new": "2.6.3", "ket": "0.10.5"})
    plt.close(fig)


def test_historical_results_were_not_overwritten():
    sums = os.path.join(ROOT, "results", "historico_v1", "SHA256SUMS")
    assert os.path.exists(sums)
    for line in open(sums, encoding="utf-8"):
        digest, name = line.split()
        path = os.path.join(ROOT, "results", "historico_v1", name)
        assert hashlib.sha256(open(path, "rb").read()).hexdigest() == digest, f"{name} foi alterado"


def test_v2_runs_match_their_metadata_hashes_and_have_no_failures():
    man = json.load(open(os.path.join(ROOT, "results", "v2", "manifest.json"), encoding="utf-8"))
    for rid in (man["qiskit_old_run"], man["main_run"]):
        d = os.path.join(ROOT, "results", "v2", rid)
        meta = json.load(open(os.path.join(d, "metadata.json"), encoding="utf-8"))
        for name, digest in meta["sha256"].items():
            assert hashlib.sha256(open(os.path.join(d, name), "rb").read()).hexdigest() == digest, f"{rid}/{name}"
        raw = pd.read_csv(os.path.join(d, "raw.csv"))
        assert (raw.status == "ok").all()
        assert not raw.duplicated(an.KEYCOLS).any()


def test_published_figure_D_contains_the_ket_with_aux_series_matching_the_csv():
    """A Figura D (Qiskit recente x Ket com auxiliares) deve conter a serie Ket com aux. com os valores do CSV."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    man, raw, eq, metas, cv, cvmeta = an.load_runs(os.path.join(ROOT, "results", "v2", "manifest.json"))
    S = an.attach_keys(an.summarize(raw), metas["old"]["environment"]["qiskit"])
    vers = {"old": metas["old"]["environment"]["qiskit"], "new": metas["new"]["environment"]["qiskit"],
            "ket": metas["new"]["environment"]["ket-lang"]}
    fig, ax = plt.subplots()
    an.plot_lines(ax, S, ["q_new_aux", "q_new_aux1", "k_aux"], "gates_2q", vers)
    labels = [ln.get_label() for ln in ax.get_lines()]
    assert any("Ket" in lab and "com aux" in lab for lab in labels)
    line = [ln for ln in ax.get_lines() if "Ket" in ln.get_label()][0]
    expect = S[(S.key == "k_aux") & (S.family == "mc") & (S.variant == "bench") & (S["mode"] == "decomp")].sort_values("n_logical")
    assert list(line.get_ydata()) == list(expect.gates_2q)
    plt.close(fig)


# ----------------------------------------------------------------------------- integracao (pipeline rapido, executado de verdade)
@pytest.fixture(scope="module")
def quick_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("v2")
    cmd = [sys.executable, os.path.join(ROOT, "run_matrix.py"), "--quick", "--label", "pytest", "--out", str(out),
           "--repeats", "1"]
    subprocess.run(cmd, check=True, capture_output=True)
    d = [os.path.join(out, x) for x in os.listdir(out)][0]
    return d


def test_integration_quick_run_records_everything(quick_run):
    meta = json.load(open(os.path.join(quick_run, "metadata.json"), encoding="utf-8"))
    for name, digest in meta["sha256"].items():
        assert hashlib.sha256(open(os.path.join(quick_run, name), "rb").read()).hexdigest() == digest
    raw = pd.read_csv(os.path.join(quick_run, "raw.csv"))
    assert (raw.status == "ok").all() and meta["n_falhas_nesta_invocacao"] == 0
    for col in ("aux_reserved", "aux_used", "qubits_total", "gates_2q", "depth_2q", "os", "python", "tool_version"):
        assert col in raw.columns and not raw[col].isna().all()
    ket_aux = raw[(raw.config_id == "ket_aux") & (raw.family == "mc") & (raw.n_logical == 16)]
    assert len(ket_aux) and (ket_aux.aux_used > 0).all()            # Ket com auxiliares executou e usou auxiliares
    eq = pd.read_csv(os.path.join(quick_run, "equivalence.csv"))
    assert (eq.fidelity > 1 - 1e-9).all() and "t_sim_s" in eq.columns
    assert raw.t_sim_s.isna().all()                                  # simulacao nunca misturada ao tempo de compilacao


def test_integration_reproduce_from_metadata(quick_run, tmp_path):
    meta = os.path.join(quick_run, "metadata.json")
    subprocess.run([sys.executable, os.path.join(ROOT, "run_matrix.py"), "--from-metadata", meta, "--out", str(tmp_path)],
                   check=True, capture_output=True)
    d2 = os.path.join(tmp_path, os.listdir(tmp_path)[0])
    a = pd.read_csv(os.path.join(quick_run, "raw.csv"))
    b = pd.read_csv(os.path.join(d2, "raw.csv"))
    cols = ["family", "variant", "n_logical", "tool", "config_id", "mode", "aux_reserved"]
    ka = a.groupby(cols)[["gates_2q", "depth_2q"]].first()
    kb = b.groupby(cols)[["gates_2q", "depth_2q"]].first()
    pd.testing.assert_frame_equal(ka, kb)                            # contagens identicas na repeticao


# ----------------------------------------------------------------------------- qualidade
def test_all_modules_compile_and_import():
    import compileall
    for d in ("src", "."):
        pass
    assert compileall.compile_dir(os.path.join(ROOT, "src"), quiet=1)
    for f in ("run_matrix.py", "analyze_v2.py", "tables_v2.py", "cross_version_equivalence.py", "run_experiments.py"):
        compile(open(os.path.join(ROOT, f), encoding="utf-8").read(), f, "exec")


def test_requirements_pin_the_tested_versions():
    txt = open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8").read()
    assert "qiskit==2.6.3" in txt and "ket-lang==0.10.5" in txt
