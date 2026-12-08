"""Tabelas LaTeX do artigo (v2), geradas a partir dos dados processados. Chamado por analyze_v2.py."""
import math
import os
import re


from fmt import esc, fmt_iqr, sci, th

HERE = os.path.dirname(os.path.abspath(__file__))

LABELS = {
    "q_old_noaux": "Qiskit {old}, sem aux.", "q_old_aux": "Qiskit {old}, V-chain (legado)",
    "q_new_noaux": "Qiskit {new}, sem aux.", "q_new_aux": "Qiskit {new}, MCXGate+HLS ($n-3$ reserv.)",
    "q_new_aux1": "Qiskit {new}, MCXGate+HLS (1 aux.)", "q_new_aux_legacy": "Qiskit {new}, V-chain (obsoleto)",
    "k_noaux": "Ket {ket}, sem aux.", "k_aux": "Ket {ket}, com aux. (cap. $2n$)",
}


def count_tiny_rz(path, tol=1e-9):
    n_tiny = 0
    allowed = re.compile(r"^[-+0-9.eE*/ ()pi]+$")
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\s*rz\((.*)\)\s", line)
        if m and allowed.match(m.group(1)) and abs(eval(m.group(1), {"__builtins__": {}}, {"pi": math.pi})) < tol:
            n_tiny += 1
    return n_tiny


def wrap(caption, label, body, cols):
    return "\n".join([r"\begin{table}[t]", r"\caption{" + caption + "}", r"\label{" + label + "}", r"\centering",
                      r"\footnotesize", r"\resizebox{\columnwidth}{!}{\begin{tabular}{" + cols + "}", r"\hline", body,
                      r"\hline", r"\end{tabular}}", r"\end{table}"])


def pt(S, key, n=16, family="mc", variant="bench", mode=None):
    d = S[(S.key == key) & (S.family == family) & (S.n_logical == n)]
    if variant and family == "mc":
        d = d[d.variant == variant]
    d = d[d["mode"] == mode] if mode else d[d["mode"].isin(["translate", "decomp"])]
    if d.empty:
        raise RuntimeError(f"sem dados: {key} {family} n={n}")
    return d.iloc[0]


def write(S, SW, eq, cv, K, metas, versions, path):
    vers = {"old": versions["old"], "new": versions["new"], "ket": versions["ket"]}
    out = ["% Gerado por analyze_v2.py/tables_v2.py a partir de results/v2 (NAO editar a mao).\n"]

    # 1) matriz principal em n=16
    rows = []
    for k in ["q_old_noaux", "q_old_aux", "q_new_noaux", "q_new_aux", "q_new_aux1", "q_new_aux_legacy", "k_noaux", "k_aux"]:
        p = pt(S, k)
        rows.append(f"{LABELS[k].format(**vers)} & {int(p.aux_reserved)} / {int(p.aux_used)} & {int(p.qubits_total)} & "
                    f"{th(p.gates_2q)} & {th(p.depth_2q)} & {fmt_iqr(p.t_compile_median, p.t_compile_q1, p.t_compile_q3)} \\\\")
    out.append(wrap(r"Circuito multi-controlado com $n=16$ qubits lógicos (variante original). Aux.: qubits auxiliares "
                    r"reservados / efetivamente usados no circuito compilado. Tempo: mediana [IQR] de compilação. "
                    r"Ket: modo de decomposição (portas CNOT).", "tab:matriz", "\n".join(
                        ["Configuração & Aux. & Qubits & Portas 2Q & Prof. 2Q & Tempo \\\\", r"\hline"] + rows), "lrrrrr"))

    # 2) comparacoes A--F
    def cmp_row(tag, a, b):
        pa, pb = pt(S, a), pt(S, b)
        return (f"{tag} & {LABELS[a].format(**vers)} \\emph{{vs.}} {LABELS[b].format(**vers)} & "
                f"{pa.gates_2q / pb.gates_2q:.2f} & {pa.depth_2q / pb.depth_2q:.2f} & "
                f"{pa.t_compile_median / pb.t_compile_median:.2f} & {int(pa.qubits_total - pb.qubits_total):+d} \\\\").replace(".", ",")
    pairs = [("A", "q_new_noaux", "q_old_noaux"), ("B", "q_new_aux", "q_old_aux"), ("B'", "q_new_aux_legacy", "q_old_aux"),
             ("C", "k_noaux", "q_new_noaux"), ("D", "k_aux", "q_new_aux"), ("D'", "k_aux", "q_new_aux1"),
             ("E1", "q_old_aux", "q_old_noaux"), ("E2", "q_new_aux", "q_new_noaux"), ("F", "k_aux", "k_noaux")]
    out.append(wrap(r"Razões entre configurações ($n=16$; numerador \emph{vs.} denominador): portas de 2 qubits, "
                    r"profundidade de 2 qubits, tempo de compilação, e diferença de qubits totais. Razão menor que 1 favorece "
                    r"o numerador. Os tempos não medem o mesmo trabalho em Qiskit e Ket.", "tab:comp",
                    "\n".join(["Cmp. & Configurações & Portas & Prof. & Tempo & $\\Delta$qubits \\\\", r"\hline"] +
                              [cmp_row(*x) for x in pairs]), "llrrrr"))

    # 3) QV e QFT, N=100
    rows = []
    for k in ["q_old_noaux", "q_new_noaux", "k_noaux", "k_aux"]:
        cells = [LABELS[k].format(**vers)]
        for fam in ("qv", "qft"):
            p = pt(S, k, 100, fam)
            cells += [th(p.gates_2q), th(p.depth_2q), fmt_iqr(p.t_compile_median, p.t_compile_q1, p.t_compile_q3),
                      str(int(p.aux_used))]
        rows.append(" & ".join(cells) + r" \\")
    out.append(wrap(r"Troca de base com $N=100$ qubits (QV e QFT do Benchpress). Aux.: qubits além dos lógicos usados. "
                    r"O Ket com capacidade $2N$ não usa auxiliares nesses circuitos.", "tab:fam100",
                    "\n".join([r" & \multicolumn{4}{c}{QV} & \multicolumn{4}{c}{QFT} \\",
                               "Configuração & Portas & Prof. & Tempo & Aux. & Portas & Prof. & Tempo & Aux. \\\\", r"\hline"] + rows),
                    "lrrrrrrrr"))

    # 4) divergencia na QFT
    rows = []
    for N, d in K["qft_divergence"].items():
        pth = os.path.join(HERE, "data", "benchpress_qasm", "qft", f"qft_N{int(N):03d}.qasm")
        rows.append(f"{N} & {th(d['qiskit'])} & {th(d['ket'])} & {th(count_tiny_rz(pth))} \\\\")
    out.append(wrap(r"QFT: portas de 2 qubits após a compilação (Qiskit \VNew{} e Ket) e número de rotações $R_z$ com "
                    r"$|\theta|<10^{-9}$ rad no circuito de entrada.", "tab:qftcz",
                    "\n".join(["$N$ & Qiskit & Ket & Rotações desprezíveis \\\\", r"\hline"] + rows), "rrrr"))

    # 5) equivalencia
    e = eq.copy()
    e["grupo"] = e.family.map({"mc": "mult.-controlada", "qv": "QV", "qft": "QFT"})
    g = e.groupby(["grupo", "subject"]).agg(casos=("fidelity", "count"), nmax=("n_logical", "max"),
                                            minf=("fidelity", "min")).reset_index()
    rows = [f"{r.grupo} & {esc(r.subject)} & {int(r.casos)} & {int(r.nmax)} & {sci(max(1 - r.minf, 0.0))} \\\\"
            for r in g.itertuples()]
    rows.append(f"Entre versões do Qiskit & {esc('cross_versao')} & {len(cv)} & 8 & {sci(max(1 - cv.fidelity.min(), 0.0))} \\\\")
    out.append(wrap(r"Equivalência dos estados finais a partir de $|0\ldots0\rangle$: maior desvio $1-F$, com "
                    r"$F=|\langle a|b\rangle|^2$. As linhas \texttt{cross\_*} comparam diretamente o circuito compilado pelo "
                    r"Qiskit com o do Ket.", "tab:equiv", "\n".join(
                        ["Circuito & Compilado por & Casos & $n_{\\max}$ & Maior $1-F$ \\\\", r"\hline"] + rows), "llrrr"))

    # 6) execucoes
    rows = []
    for role in ("old", "new"):
        m = metas[role]
        env = m["environment"]
        tools = f"Qiskit {env['qiskit']}" + (f", Ket {env['ket-lang']}" if "ket" in m["args"]["tools"] else "")
        rows.append(f"{esc(m['run_id'][:16])} & {tools} & {m['args']['repeats'] or 7} & {m['n_linhas_raw']} \\\\")
    env = metas["new"]["environment"]
    out.append(wrap(r"Execuções utilizadas (identificador, ferramentas, repetições de tempo e linhas de dados brutos). "
                    f"Ambiente: {esc(env['cpu'])} ({env['cpu_count']} núcleo(s) lógico(s)), Python {env['python']}, "
                    f"{esc(env['os'])}.", "tab:runs", "\n".join(["Execução & Ferramentas & Rep. & Linhas \\\\", r"\hline"] + rows),
                    "llrr"))
    open(path, "w", encoding="utf-8").write("\n\n".join(out) + "\n")
