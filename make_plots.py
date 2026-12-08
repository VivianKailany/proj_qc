#!/usr/bin/env python3
"""Script UNICO de analise: le results/raw_*.csv e results/equivalence_*.csv e gera
  figures/*.pdf|png, results/summary.csv e artigo/tabelas.tex (tabelas incluidas pelo artigo).

Uso: python make_plots.py [--results results] [--figures figures] [--tex artigo/tabelas.tex]
Nenhum numero e escrito a mao: tudo vem dos CSV produzidos por run_experiments.py.
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

STYLE = {  # (rotulo, cor, marcador, tracejado)
    "qiskit-new": ("Qiskit {v} (tradução)", "tab:blue", "o", "-"),
    "qiskit-old": ("Qiskit {v} (tradução)", "tab:cyan", "s", "--"),
    "ket-n": ("Ket {v} (sem auxiliares)", "tab:red", "^", "-"),
    "ket-2n": ("Ket {v} (com auxiliares)", "tab:orange", "v", "-"),
    "qiskit-aux-v": ("Qiskit {v} + MCX v-chain (auxiliares)", "tab:green", "D", "-."),
    "qiskit-aux-r": ("Qiskit {v} + MCX recursivo (1 aux.)", "tab:purple", "P", ":"),
}


def load(results):
    raws, eqs, envs = [], [], {}
    for p in sorted(glob.glob(os.path.join(results, "raw_*.csv"))):
        tag = os.path.basename(p)[4:-4]
        df = pd.read_csv(p)
        df["tag"] = tag
        raws.append(df)
    for p in sorted(glob.glob(os.path.join(results, "equivalence_*.csv"))):
        tag = os.path.basename(p)[12:-4]
        df = pd.read_csv(p)
        df["tag"] = tag
        eqs.append(df)
    for p in sorted(glob.glob(os.path.join(results, "environment_*.json"))):
        tag = os.path.basename(p)[12:-5]
        envs[tag] = json.load(open(p, encoding="utf-8"))
    return pd.concat(raws, ignore_index=True), (pd.concat(eqs, ignore_index=True) if eqs else None), envs


def summarize(raw):
    def q(p):
        return lambda s: np.nanpercentile(s, p)

    g = raw.groupby(["tag", "experiment", "variant", "n", "sdk", "sdk_version", "config"], dropna=False)
    s = g.agg(t_compile_median=("t_compile_s", "median"), t_compile_q1=("t_compile_s", q(25)),
              t_compile_q3=("t_compile_s", q(75)), t_build_median=("t_build_s", "median"),
              reps=("rep", "count"), cz_count=("cz_count", "first"), depth_2q=("depth_2q", "first"),
              gates_total=("gates_total", "first"), depth_total=("depth_total", "first"),
              qubits_used=("qubits_used", "first"), qubits_available=("qubits_available", "first")).reset_index()
    return s


def series(s, experiment, variant, sdk, config, tag=None):
    d = s[(s.experiment == experiment) & (s.sdk == sdk) & (s.config == config)]
    if variant is not None:
        d = d[d.variant == variant]
    if tag is not None:
        d = d[d.tag == tag]
    return d.sort_values("n")


def lines_for(s, experiment, variant):
    """Retorna [(chave de estilo, versao, dataframe)] das series disponiveis."""
    out = []
    for tag in sorted(s.tag.unique()):
        qk = series(s, experiment, variant, "qiskit", "translate_rx_ry_rz_cz" if experiment == "mc"
                    else "translate_sx_x_rz_cz", tag)
        if len(qk):
            ver = qk.sdk_version.iloc[0]
            major = int(str(ver).split(".")[0])
            minor = int(str(ver).split(".")[1])
            out.append(("qiskit-old" if (major, minor) < (2, 0) else "qiskit-new", ver, qk))
        if experiment == "mc" and len(qk) and int(str(qk.sdk_version.iloc[0]).split(".")[0]) >= 2:
            for key, cfg in (("qiskit-aux-v", "translate_rx_ry_rz_cz+mcx_vchain"),
                             ("qiskit-aux-r", "translate_rx_ry_rz_cz+mcx_recursive")):
                qa = series(s, experiment, variant, "qiskit", cfg, tag)
                if len(qa):
                    out.append((key, qa.sdk_version.iloc[0], qa))
        kn = series(s, experiment, variant, "ket", "decomp_nq=n", tag)
        if len(kn):
            out.append(("ket-n", kn.sdk_version.iloc[0], kn))
        if experiment == "mc":
            k2 = series(s, experiment, variant, "ket", "decomp_nq=2n", tag)
            if len(k2):
                out.append(("ket-2n", k2.sdk_version.iloc[0], k2))
    return out


def plot_metric(s, experiment, variant, col, ylabel, title, fname, figdir, logy=False, xlabel="Número de qubits",
                with_iqr=False):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for key, ver, d in lines_for(s, experiment, variant):
        label, color, marker, ls = STYLE[key]
        ax.plot(d.n, d[col], marker=marker, ls=ls, color=color, label=label.format(v=ver), ms=4, lw=1.4)
        if with_iqr:
            ax.fill_between(d.n, d.t_compile_q1, d.t_compile_q3, color=color, alpha=0.15, lw=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(figdir, f"{fname}.{ext}"), dpi=200)
    plt.close(fig)


def sci(x):
    """Notacao cientifica em LaTeX: 6,9$\\times10^{-14}$ (0 se exatamente zero)."""
    if x == 0:
        return "0"
    m, e = f"{x:.1e}".split("e")
    return f"{m.replace('.', ',')}$\\times10^{{{int(e)}}}$"


def esc(t):
    return str(t).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")


def th(x):
    """Inteiro com separador de milhar de LaTeX (\\,)."""
    return f"{int(x):,}".replace(",", "\\,")


def fmt_time(med, q1, q3):
    """'7,68 ms [7,61--7,86]': mediana com unidade e IQR na mesma unidade da mediana."""
    if med >= 1:
        k, u = 1.0, "s"
    elif med >= 1e-3:
        k, u = 1e3, "ms"
    else:
        k, u = 1e6, "$\\mu$s"
    f = lambda v: f"{v * k:.3g}" if v * k < 100 else f"{v * k:.0f}"
    return f"{f(med)}\\,{u} [{f(q1)}--{f(q3)}]".replace(".", ",")


def count_tiny_rz(path, tol=1e-9):
    """Conta portas rz do arquivo QASM com |angulo| < tol (parser restrito: so numeros, pi, + - * /)."""
    import math
    import re

    n_tiny = n_rz = 0
    allowed = re.compile(r"^[-+0-9.eE*/ ()pi]+$")
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            m = re.match(r"\s*rz\((.*)\)\s", line)
            if not m or not allowed.match(m.group(1)):
                continue
            n_rz += 1
            if abs(eval(m.group(1), {"__builtins__": {}}, {"pi": math.pi})) < tol:
                n_tiny += 1
    return n_rz, n_tiny


def qft_divergence_table(s):
    d = s[(s.experiment == "qft") & (s.tag == "main")]
    rows = []
    for n in sorted(d.n.unique()):
        q = d[(d.n == n) & (d.config == "translate_sx_x_rz_cz")]
        k = d[(d.n == n) & (d.config == "decomp_nq=n")]
        if not len(q) or not len(k):
            continue
        path = os.path.join(HERE, "data", "benchpress_qasm", "qft", f"qft_N{int(n):03d}.qasm")
        tiny = count_tiny_rz(path)[1] if os.path.exists(path) else "--"
        rows.append(f"{int(n)} & {th(q.cz_count.iloc[0])} & {th(k.cz_count.iloc[0])} & {th(tiny) if tiny != '--' else tiny} \\\\")
    lines = [r"\begin{table}[t]", r"\caption{QFT: portas CZ após a compilação e número de rotações $R_z$ com "
             r"$|\theta|<10^{-9}$ rad no circuito de entrada.}", r"\label{tab:qftcz}", r"\centering", r"\footnotesize",
             r"\begin{tabular}{rrrr}", r"\hline", r"$N$ & Qiskit 2.6.2 & Ket 0.10.5 & Rotações desprezíveis \\", r"\hline"]
    return "\n".join(lines + rows + [r"\hline", r"\end{tabular}", r"\end{table}"])


def write_tables(s, eq, envs, texpath):
    rows = []

    def row(cells):
        rows.append(" & ".join(str(c) for c in cells) + r" \\")

    out = []
    # --- Tabela 1: comparacao em n=16 (multi-controlada), variante bench
    def tab_cmp(experiment, variant, n, caption, label, ket_cfgs, qiskit_cfg):
        lines = [r"\begin{table}[t]", r"\caption{" + caption + r"}", r"\label{" + label + r"}", r"\centering",
                 r"\footnotesize", r"\begin{tabular}{llrrrrr}", r"\hline",
                 r"Ferramenta & Configuração & Tempo mediano [IQR] & Portas 2Q & Prof.\ 2Q & Total de portas & Qubits \\",
                 r"\hline"]
        d = s[(s.experiment == experiment) & (s.n == n)]
        if variant is not None:
            d = d[d.variant == variant]
        for tag in sorted(d.tag.unique()):
            dd = d[d.tag == tag]
            for cfg in [qiskit_cfg] + ket_cfgs:
                r = dd[dd.config == cfg]
                if not len(r):
                    continue
                r = r.iloc[0]
                tot = "--" if pd.isna(r.gates_total) else th(r.gates_total)
                qb = "--" if pd.isna(r.qubits_used) else int(r.qubits_used)
                name = f"{'Qiskit' if r.sdk == 'qiskit' else 'Ket'} {r.sdk_version}"
                cfg_pt = (cfg.replace("+mcx_vchain", " + MCX v-chain").replace("+mcx_recursive", " + MCX recursivo")
                          .replace("translate_", "tradução ").replace("_", ", ").replace("decomp, nq=n", "decomposição, sem aux.")
                          .replace("decomp, nq=2n", "decomposição, com aux.")
                          .replace("native, nq=n", "nativo, sem aux.").replace("native, nq=2n", "nativo, com aux."))
                lines.append(f"{name} & {cfg_pt} & {fmt_time(r.t_compile_median, r.t_compile_q1, r.t_compile_q3)} & "
                             f"{th(r.cz_count)} & {th(r.depth_2q)} & {tot} & {qb} \\\\")
        lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
        return "\n".join(lines)

    out.append(tab_cmp("mc", "bench", 16,
                       r"Decomposição de portas multi-controladas (circuito do Benchpress, $n=16$ qubits; variante original). "
                       r"Tempo: mediana e intervalo interquartil.", "tab:mc16",
                       ["translate_rx_ry_rz_cz+mcx_vchain", "translate_rx_ry_rz_cz+mcx_recursive", "decomp_nq=n", "decomp_nq=2n",
                        "native_nq=n", "native_nq=2n"], "translate_rx_ry_rz_cz"))
    out.append(tab_cmp("qv", None, 100,
                       r"Troca de base do circuito Quantum Volume com 100 qubits (Benchpress). "
                       r"Tempo: mediana e intervalo interquartil.", "tab:qv100",
                       ["decomp_nq=n", "native_nq=n"], "translate_sx_x_rz_cz"))

    out.append(tab_cmp("qft", None, 100,
                       r"Troca de base do circuito QFT com 100 qubits (arquivo do Benchpress). "
                       r"Tempo: mediana e intervalo interquartil.", "tab:qft100",
                       ["decomp_nq=n", "native_nq=n"], "translate_sx_x_rz_cz"))
    out.append(qft_divergence_table(s))

    # --- Tabela: reproducao (CZ vs paper). Valor do artigo: 7349 (Qiskit 1.2.0, texto do artigo, secao A).
    lines = [r"\begin{table}[t]", r"\caption{Reprodução do teste de decomposição multi-controlada ($n=16$): "
             r"portas CZ após a tradução para a base $\{R_x,R_y,R_z,CZ\}$.}", r"\label{tab:repro}", r"\centering",
             r"\footnotesize", r"\begin{tabular}{lrl}", r"\hline", r"Fonte & Portas CZ & Observação \\", r"\hline",
             r"Nation et al.~\cite{nation2025} (Qiskit 1.2.0) & 7\,349 & valor publicado \\"]
    bp = os.path.join(HERE, "results", "historico_v1", "benchpress_original_qiskit-1.2.0.json")
    if os.path.exists(bp):
        d = json.load(open(bp, encoding="utf-8"))
        for b in d["benchmarks"]:
            if b["name"] == "test_multi_control_decompose":
                lines.append(f"Benchpress 1.0 original, Qiskit {d['qiskit_info']['qiskit']} (este trabalho) & "
                             f"{th(b['extra_info']['gate_count_2q'])} & execução do teste original \\\\")
    for tag in sorted(s.tag.unique()):
        r = s[(s.tag == tag) & (s.experiment == "mc") & (s.variant == "bench") & (s.n == 16) &
              (s.config == "translate_rx_ry_rz_cz")]
        if len(r):
            r = r.iloc[0]
            lines.append(f"Script próprio, Qiskit {r.sdk_version} (este trabalho) & {th(r.cz_count)} & "
                         f"reimplementação do teste \\\\")
    bp2 = os.path.join(HERE, "results", "historico_v1", "benchpress_original_qiskit-latest.json")
    if os.path.exists(bp2):
        d = json.load(open(bp2, encoding="utf-8"))
        for b in d["benchmarks"]:
            if b["name"] == "test_multi_control_decompose":
                lines.append(f"Benchpress (HEAD), Qiskit {d['qiskit_info']['qiskit']} (este trabalho) & "
                             f"{th(b['extra_info']['gate_count_2q'])} & execução do teste original \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    out.append("\n".join(lines))


    # --- Tabela: harness ORIGINAL do Benchpress (pytest-benchmark) nas duas versoes do Qiskit
    runs = []
    for label, fn in (("1.0 / Qiskit 1.2.0", "benchpress_original_qiskit-1.2.0.json"),
                      ("HEAD / Qiskit {v}", "benchpress_original_qiskit-latest.json")):
        path = os.path.join(HERE, "results", fn)
        if os.path.exists(path):
            d = json.load(open(path, encoding="utf-8"))
            runs.append((label.format(v=d["qiskit_info"]["qiskit"]), {b["name"]: b for b in d["benchmarks"]}))
    if runs:
        names = ["test_multi_control_decompose", "test_QV100_basis_change", "test_random_clifford_decompose",
                 "test_DTC100_twirling"]
        lines = [r"\begin{table}[t]", r"\caption{Testes de manipulação do Benchpress executados com o harness original "
                 r"(\texttt{pytest-benchmark}): tempo mediano e portas CZ de saída.}", r"\label{tab:bporig}", r"\centering",
                 r"\footnotesize", r"\begin{tabular}{l" + "rr" * len(runs) + "}", r"\hline",
                 "Teste & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{r[0]}}}" for r in runs) + r" \\",
                 " & " + " & ".join("Tempo & CZ" for _ in runs) + r" \\", r"\hline"]
        for nme in names:
            cells = [nme.replace("test_", "").replace("_", r"\_")]
            for _lab, bd in runs:
                b = bd.get(nme)
                if b is None:
                    cells += ["--", "--"]
                    continue
                st = b["stats"]
                cz = b["extra_info"].get("gate_count_2q")
                cells += [fmt_time(st["median"], st["median"], st["median"]).split(" [")[0],
                          "--" if cz is None else th(cz)]
            lines.append(" & ".join(cells) + r" \\")
        lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
        out.append("\n".join(lines))

    # --- Tabela: equivalencia
    if eq is not None and len(eq):
        g = eq.groupby(["experiment", "variant", "subject"]).agg(minf=("fidelity", "min"), cases=("n", "count"),
                                                                  nmax=("n", "max")).reset_index()
        lines = [r"\begin{table}[t]", r"\caption{Equivalência dos estados finais (a partir de $|0\ldots0\rangle$): "
                 r"maior desvio $1-F$, com $F=|\langle a|b\rangle|^2$, entre o circuito original e o circuito compilado.}",
                 r"\label{tab:equiv}", r"\centering", r"\footnotesize", r"\begin{tabular}{lllrrr}", r"\hline",
                 r"Experimento & Variante & Circuito compilado por & Casos & $n_{\max}$ & Maior $1-F$ \\", r"\hline"]
        for _, r in g.iterrows():
            nm = (r.subject.replace("qiskit_aux_vchain", "Qiskit + MCX v-chain").replace("qiskit_aux_recursive", "Qiskit + MCX recursivo")
                  .replace("qiskit_", "Qiskit ").replace("ket_native_", "Ket nativo ").replace("_", ", ")
                  .replace("nq=n", "sem aux.").replace("nq=2n", "com aux."))
            lines.append(f"{'mult.-controlada' if r.experiment == 'mc' else r.experiment.upper()} & {r.variant} & {nm} & "
                         f"{int(r.cases)} & {int(r.nmax)} & {sci(max(1.0 - r.minf, 0.0))} \\\\")
        lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
        out.append("\n".join(lines))

    # --- Tabela: ambiente
    lines = [r"\begin{table}[t]", r"\caption{Ambiente de execução.}", r"\label{tab:env}", r"\centering", r"\footnotesize",
             r"\begin{tabular}{ll}", r"\hline"]
    any_env = next(iter(envs.values()))
    lines.append(f"CPU & {esc(any_env['cpu'])} ({any_env['cpu_count']} núcleo(s) lógico(s)) \\\\")
    lines.append(f"Sistema & {esc(any_env['platform'])} \\\\")
    lines.append(f"Python & {any_env['python']} \\\\")
    for tag, e in envs.items():
        pk = [f"Qiskit {e['qiskit']}"] + ([f"Ket {e['ket-lang']}"] if e.get("ket-lang") and "ket" in e["frameworks"] else [])
        lines.append(f"Execução ``{tag}'' & {', '.join(pk)}; NumPy {e['numpy']}; {e['repeats']} repetições \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    out.append("\n".join(lines))
    with open(texpath, "w", encoding="utf-8") as fh:
        fh.write("% Gerado por make_plots.py a partir de results/*.csv. NAO editar a mao.\n\n")
        body = "\n\n".join(out)
        body = body.replace(r"\begin{tabular}", r"\resizebox{\columnwidth}{!}{\begin{tabular}").replace(
            r"\end{tabular}", r"\end{tabular}}")
        fh.write(body + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(HERE, "results", "historico_v1"))
    ap.add_argument("--figures", default=os.path.join(HERE, "figures"))
    ap.add_argument("--tex", default=os.path.join(HERE, "artigo", "tabelas.tex"))
    a = ap.parse_args()
    os.makedirs(a.figures, exist_ok=True)
    os.makedirs(os.path.dirname(a.tex), exist_ok=True)

    raw, eq, envs = load(a.results)
    s = summarize(raw)
    s.to_csv(os.path.join(a.results, "summary.csv"), index=False)

    plot_metric(s, "mc", "bench", "cz_count", "Portas de 2 qubits (CZ)", "Decomposição multi-controlada: portas CZ",
                "fig_mc_cz", a.figures, logy=True)
    plot_metric(s, "mc", "bench", "depth_2q", "Profundidade de 2 qubits", "Decomposição multi-controlada: profundidade 2Q",
                "fig_mc_depth2q", a.figures, logy=True)
    plot_metric(s, "mc", "bench", "t_compile_median", "Tempo de compilação (s)",
                "Decomposição multi-controlada: tempo", "fig_mc_time", a.figures, logy=True, with_iqr=True)
    plot_metric(s, "qv", None, "t_compile_median", "Tempo de compilação (s)", "Quantum Volume: tempo",
                "fig_qv_time", a.figures, logy=True, with_iqr=True)
    plot_metric(s, "qft", None, "cz_count", "Portas de 2 qubits (CZ)", "QFT: portas CZ após a compilação",
                "fig_qft_cz", a.figures, logy=False)
    plot_metric(s, "qft", None, "t_compile_median", "Tempo de compilação (s)", "QFT: tempo",
                "fig_qft_time", a.figures, logy=True, with_iqr=True)
    write_tables(s, eq, envs, a.tex)
    print("Figuras em", a.figures, "| tabelas em", a.tex, "| resumo em", os.path.join(a.results, "summary.csv"))


if __name__ == "__main__":
    main()
