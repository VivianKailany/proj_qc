#!/usr/bin/env python3
"""Analise v2: le as execucoes listadas em results/v2/manifest.json e gera
  results/v2/processed/{summary.csv, summary_sweep.csv, equivalence_all.csv, key_numbers.json, validation.json}
  figures/v2/fig_{A..H}.{png,pdf}
  

Principios: (1) nenhuma serie e descartada em silencio -- se uma serie esperada de uma figura nao tiver dados, a
analise FALHA (MissingSeriesError); (2) execucoes com status != ok nunca entram nas estatisticas; (3) todo numero do
artigo e dos slides vem de key_numbers.json.
"""
import argparse
import glob
import hashlib
import json
import os

import matplotlib
import matplotlib.ticker  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
import sys  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "src"))
sys.path.insert(0, HERE)
from fmt import fmt_t, th  # noqa: E402

KEYCOLS = ["run_id", "family", "variant", "n_logical", "tool", "tool_version", "config_id", "mode", "aux_reserved", "rep"]


class MissingSeriesError(RuntimeError):
    """Serie esperada de uma figura sem dados: nunca descartar em silencio."""


class DataIntegrityError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- configuracoes principais
# chave -> (rotulo, cor, marcador, estilo, preenchido)
STYLE = {
    "q_old_noaux": ("Qiskit {old} sem aux.", "#17becf", "s", "--", False),
    "q_old_aux": ("Qiskit {old} com aux. (V-chain, legado)", "#17becf", "s", "-", True),
    "q_new_noaux": ("Qiskit {new} sem aux.", "#1f77b4", "o", "--", False),
    "q_new_aux": ("Qiskit {new} com aux. (MCXGate+HLS, n-3 reservados)", "#2ca02c", "D", "-", True),
    "q_new_aux1": ("Qiskit {new} com 1 aux. (MCXGate+HLS)", "#98df8a", "P", "-.", True),
    "q_new_aux_legacy": ("Qiskit {new} com aux. (V-chain, obsoleto)", "#9467bd", "X", ":", True),
    "k_noaux": ("Ket {ket} sem aux.", "#d62728", "^", "--", False),
    "k_aux": ("Ket {ket} com aux. (capacidade 2n)", "#ff7f0e", "v", "-", True),
}
MAIN_SIX = ["q_old_noaux", "q_old_aux", "q_new_noaux", "q_new_aux", "k_noaux", "k_aux"]


def cfg_key(tool, version, config_id, old_version):
    if tool == "ket":
        return {"ket_noaux": "k_noaux", "ket_aux": "k_aux"}.get(config_id)
    old = version == old_version
    m = {"qiskit_noaux": "noaux", "qiskit_aux_legacy_vchain": "aux_legacy", "qiskit_aux_hls_nm3": "aux",
         "qiskit_aux_hls_cap1": "aux1", "qiskit_aux_legacy_recursive": "aux1_legacy"}.get(config_id)
    if m is None:
        return None
    if old:
        return {"noaux": "q_old_noaux", "aux_legacy": "q_old_aux", "aux": "q_old_hls_unused",
                "aux1": "q_old_hls1_unused", "aux1_legacy": "q_old_aux1_legacy"}[m]
    return {"noaux": "q_new_noaux", "aux_legacy": "q_new_aux_legacy", "aux": "q_new_aux", "aux1": "q_new_aux1",
            "aux1_legacy": "q_new_aux1_legacy"}[m]


# ----------------------------------------------------------------------------- carga e validacao
def load_runs(manifest_path):
    man = json.load(open(manifest_path, encoding="utf-8"))
    base = os.path.dirname(manifest_path)
    frames, eqs, metas = [], [], {}
    for role, rid in (("old", man["qiskit_old_run"]), ("new", man["main_run"])):
        d = os.path.join(base, rid)
        meta = json.load(open(os.path.join(d, "metadata.json"), encoding="utf-8"))
        # integridade: o hash registrado deve bater com o arquivo
        for name in ("raw.csv", "equivalence.csv"):
            h = hashlib.sha256(open(os.path.join(d, name), "rb").read()).hexdigest()
            if h != meta["sha256"][name]:
                raise DataIntegrityError(f"{rid}/{name}: SHA-256 difere do registrado em metadata.json")
        df = pd.read_csv(os.path.join(d, "raw.csv"))
        df["role"] = role
        frames.append(df)
        e = pd.read_csv(os.path.join(d, "equivalence.csv"))
        e["role"] = role
        eqs.append(e)
        metas[role] = meta
    raw = pd.concat(frames, ignore_index=True)
    eq = pd.concat(eqs, ignore_index=True)
    cvd = os.path.join(base, man["cross_version_run"])
    cv = pd.read_csv(os.path.join(cvd, "equivalence.csv"))
    cvmeta = json.load(open(os.path.join(cvd, "metadata.json"), encoding="utf-8"))
    return man, raw, eq, metas, cv, cvmeta


def validate_raw(raw):
    """Verificacoes de regressao: duplicatas, falhas tratadas como validas, mistura de versoes, configs ausentes."""
    report = {}
    failed = raw[raw.status != "ok"]
    report["linhas"] = int(len(raw))
    report["falhas"] = int(len(failed))
    ok = raw[raw.status == "ok"]
    dup = ok.duplicated(KEYCOLS, keep=False)
    if dup.any():
        raise DataIntegrityError(f"{int(dup.sum())} linhas duplicadas (chave {KEYCOLS})")
    mixed = ok.groupby("run_id").tool_version.apply(lambda s: s.groupby(ok.loc[s.index, "tool"]).nunique().max())
    if (mixed > 1).any():
        raise DataIntegrityError("mais de uma versao da mesma ferramenta em uma execucao")
    for col in ("gates_2q", "depth_2q"):
        if ok[col].isna().any():
            raise DataIntegrityError(f"valores ausentes em {col} para linhas com status ok")
    # as contagens sao deterministicas: devem ser iguais entre repeticoes
    g = ok.groupby([c for c in KEYCOLS if c != "rep"])
    var = g[["gates_2q", "depth_2q"]].nunique()
    if (var > 1).any().any():
        raise DataIntegrityError("contagens de portas diferem entre repeticoes da mesma configuracao")
    report["duplicatas"] = 0
    report["falhas_detalhe"] = failed[["run_id", "family", "n_logical", "config_id", "error"]].to_dict("records")
    return report


def summarize(raw):
    ok = raw[raw.status == "ok"].copy()
    keys = [c for c in KEYCOLS if c != "rep"] + ["role"]
    q = lambda p: (lambda s: float(np.nanpercentile(s, p)))  # noqa: E731
    s = ok.groupby(keys, dropna=False).agg(
        t_compile_median=("t_compile_s", "median"), t_compile_q1=("t_compile_s", q(25)),
        t_compile_q3=("t_compile_s", q(75)), t_build_median=("t_build_s", "median"), reps=("rep", "count"),
        cz_count=("cz_count", "first"), cnot_count=("cnot_count", "first"), gates_2q=("gates_2q", "first"),
        gates_total=("gates_total", "first"), depth_total=("depth_total", "first"), depth_2q=("depth_2q", "first"),
        aux_used=("aux_used", "first"), qubits_total=("qubits_total", "first"), note=("note", "first")).reset_index()
    return s


def attach_keys(S, old_version):
    S = S.copy()
    S["key"] = [cfg_key(t, v, c, old_version) for t, v, c in zip(S.tool, S.tool_version, S.config_id)]
    return S


def series(S, key, family="mc", variant="bench", mode=None):
    d = S[(S.key == key) & (S.family == family)]
    if variant is not None:
        d = d[d.variant == variant]
    if mode is None:   # Ket: modo de decomposicao; Qiskit: traducao
        d = d[d["mode"].isin(["translate", "decomp"])]
    else:
        d = d[d["mode"] == mode]
    return d.sort_values("n_logical")


# ----------------------------------------------------------------------------- figuras
def fmt_label(key, vers):
    return STYLE[key][0].format(**vers)


def plot_lines(ax, S, keys, metric, vers, family="mc", variant="bench", logy=True, iqr=False):
    for key in keys:
        d = series(S, key, family, variant)
        if d.empty:
            raise MissingSeriesError(f"serie '{key}' sem dados para {family}/{variant}/{metric}")
        lab, color, marker, ls, filled = STYLE[key]
        ax.plot(d.n_logical, d[metric], marker=marker, ls=ls, color=color, ms=3.5, lw=1.2,
                mfc=color if filled else "white", label=fmt_label(key, vers))
        if iqr and metric == "t_compile_median":
            ax.fill_between(d.n_logical, d.t_compile_q1, d.t_compile_q3, color=color, alpha=0.15, lw=0)
    ax.set_xlabel("Qubits lógicos (n)")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.grid(alpha=0.3)
    if logy:
        ax.set_yscale("log")


def save(fig, figdir, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(figdir, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


PANELS = [("gates_2q", "Portas de 2 qubits"), ("depth_2q", "Profundidade de 2 qubits"),
          ("t_compile_median", "Tempo de compilação (s)")]


def fig_triple(S, keys, title, name, figdir, vers):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    for ax, (metric, ylabel) in zip(axes, PANELS):
        plot_lines(ax, S, keys, metric, vers, iqr=True)
        ax.set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.17))
    fig.suptitle(title, fontsize=9, y=1.02)
    fig.tight_layout()
    save(fig, figdir, name)


def fig_single(S, keys, metric, ylabel, title, name, figdir, vers):
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    plot_lines(ax, S, keys, metric, vers)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=8)
    ax.legend(fontsize=5.8, loc="upper left")
    fig.tight_layout()
    save(fig, figdir, name)


def point(S, key, n=16, family="mc", variant="bench", mode=None):
    d = series(S, key, family, variant, mode)
    d = d[d.n_logical == n]
    if d.empty:
        raise MissingSeriesError(f"sem ponto {key} n={n} {family}/{variant}")
    return d.iloc[0]


def fig_G(S, vers, figdir, n=16):
    keys = MAIN_SIX + ["q_new_aux1", "q_new_aux_legacy"]
    rows = []
    for k in keys:
        mode = "native" if k.startswith("k_") else None
        p = point(S, k, n, mode=mode)
        rows.append((k, int(p.qubits_total) - int(p.aux_used), int(p.aux_used), int(p.aux_reserved)))
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color="#9db4d0", label="Qubits lógicos")
    ax.barh(y, [r[2] for r in rows], left=[r[1] for r in rows], color="#e8873a", label="Auxiliares usados")
    for yi, r in zip(y, rows):
        ax.plot([r[1] + r[3]], [yi], marker="|", color="k", ms=9)
        ax.text(r[1] + r[2] + 0.4, yi, f"{r[2]} usados / {r[3]} reservados", va="center", fontsize=5.5)
    ax.set_yticks(y)
    ax.set_yticklabels([fmt_label(r[0], vers).split(" (")[0] if r[0] not in ("q_new_aux", "q_new_aux1", "q_old_aux")
                        else fmt_label(r[0], vers) for r in rows], fontsize=5.5)
    ax.set_xlabel(f"Qubits totais (n = {n}); traço: capacidade reservada", fontsize=7)
    ax.set_xlim(0, 52)
    ax.set_title("Qubits lógicos, auxiliares usados e reservados", fontsize=8)
    ax.legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    save(fig, figdir, "fig_G")


def sweep_curve(SW, tool, version, n=16):
    d = SW[(SW.tool == tool) & (SW.tool_version == version) & (SW.n_logical == n)].sort_values("aux_reserved")
    return d


def fig_H(S, SW, vers, figdir, versions, n=16):
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    base = {}
    for tool, v, label in (("ket", versions["ket"], "ket"), ("qiskit", versions["new"], "q_new"),
                           ("qiskit", versions["old"], "q_old")):
        d = sweep_curve(SW, tool, v, n)
        if d.empty:
            raise MissingSeriesError(f"varredura de capacidade ausente: {tool} {v} n={n}")
        b = d[d.aux_reserved == 0].gates_2q.iloc[0]
        base[label] = b
        color = {"ket": "#ff7f0e", "q_new": "#2ca02c", "q_old": "#17becf"}[label]
        name = {"ket": f"Ket {versions['ket']} (varredura)", "q_new": f"Qiskit {versions['new']} MCXGate+HLS (varredura)",
                "q_old": f"Qiskit {versions['old']} MCXGate+ociosos (varredura)"}[label]
        ax.plot(d.aux_used, 100 * (1 - d.gates_2q / b), marker="o", ms=3, lw=1.1, color=color, label=name)
    for key, mk in (("q_old_aux", "s"), ("q_new_aux_legacy", "X")):
        p = point(S, key, n)
        b = base["q_old" if key.startswith("q_old") else "q_new"]
        ax.plot([p.aux_used], [100 * (1 - p.gates_2q / b)], marker=mk, ms=7, ls="", color=STYLE[key][1], mec="k",
                label=fmt_label(key, versions_fmt(versions)))
    ax.set_xlabel("Qubits auxiliares efetivamente usados", fontsize=7)
    ax.set_ylabel("Redução de portas de 2 qubits (%)\nrelativa à mesma ferramenta sem aux.", fontsize=7)
    ax.set_title(f"Compromisso portas × qubits (n = {n})", fontsize=8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=5.3, loc="lower right")
    fig.tight_layout()
    save(fig, figdir, "fig_H")


def versions_fmt(v):
    return {"old": v["old"], "new": v["new"], "ket": v["ket"]}


# ----------------------------------------------------------------------------- numeros-chave e tabelas
def key_numbers(S, SW, eq, cv, cvmeta, versions, metas):
    K = {"versions": versions, "runs": {r: metas[r]["run_id"] for r in metas}}
    n = 16
    for k in STYLE:
        for fam_mode in (None,):
            try:
                p = point(S, k, n)
            except MissingSeriesError:
                continue
            K[k] = {"gates_2q": int(p.gates_2q), "depth_2q": int(p.depth_2q), "t_compile_s": float(p.t_compile_median),
                    "t_q1": float(p.t_compile_q1), "t_q3": float(p.t_compile_q3), "aux_reserved": int(p.aux_reserved),
                    "aux_used": int(p.aux_used), "qubits_total": int(p.qubits_total),
                    "gates_total": None if pd.isna(p.gates_total) else int(p.gates_total),
                    "depth_total": None if pd.isna(p.depth_total) else int(p.depth_total), "reps": int(p.reps)}
    for k in ("k_noaux", "k_aux"):   # totais so no modo nativo
        p = point(S, k, n, mode="native")
        K[k]["native"] = {"gates_total": int(p.gates_total), "depth_total": int(p.depth_total),
                          "t_compile_s": float(p.t_compile_median), "qubits_total": int(p.qubits_total)}
    # varredura
    sw = {}
    for tool, v, lab in (("ket", versions["ket"], "ket"), ("qiskit", versions["new"], "q_new"),
                         ("qiskit", versions["old"], "q_old")):
        d = sweep_curve(SW, tool, v, n)
        mincz = int(d.gates_2q.min())
        mind = int(d.depth_2q.min())
        sw[lab] = {"cz_min": mincz, "aux_reserved_para_cz_min": int(d[d.gates_2q == mincz].aux_reserved.min()),
                   "depth_min": mind, "aux_reserved_para_depth_min": int(d[d.depth_2q == mind].aux_reserved.min()),
                   "aux_usados_max": int(d.aux_used.max()), "cz_sem_aux": int(d[d.aux_reserved == 0].gates_2q.iloc[0]),
                   "cz_m6": int(d[d.aux_reserved == 6].gates_2q.iloc[0]), "cz_m8": int(d[d.aux_reserved == 8].gates_2q.iloc[0]),
                   "dp_m6": int(d[d.aux_reserved == 6].depth_2q.iloc[0]), "dp_m8": int(d[d.aux_reserved == 8].depth_2q.iloc[0]),
                   "cz_com_1_aux": int(d[d.aux_reserved == 1].gates_2q.iloc[0]),
                   "depth_com_1_aux": int(d[d.aux_reserved == 1].depth_2q.iloc[0])}
    K["sweep_n16"] = sw
    # familias QV/QFT
    for fam in ("qv", "qft"):
        for N in (100,):
            for k in ("q_old_noaux", "q_new_noaux", "k_noaux", "k_aux"):
                d = S[(S.key == k) & (S.family == fam) & (S.n_logical == N)]
                if d.empty:
                    raise MissingSeriesError(f"{fam} N={N} sem serie {k}")
                dd = d[d["mode"].isin(["translate", "decomp"])].iloc[0]
                rec = {"gates_2q": int(dd.gates_2q), "depth_2q": int(dd.depth_2q), "t_compile_s": float(dd.t_compile_median),
                       "aux_used": int(dd.aux_used)}
                nat = d[d["mode"] == "native"]
                if len(nat):
                    rec["native"] = {"gates_total": int(nat.iloc[0].gates_total), "depth_total": int(nat.iloc[0].depth_total),
                                     "t_compile_s": float(nat.iloc[0].t_compile_median), "aux_used": int(nat.iloc[0].aux_used)}
                K[f"{fam}100_{k}"] = rec
    qs = S[(S.key == "q_new_noaux") & (S.family == "qft")].set_index("n_logical").gates_2q
    ks = S[(S.key == "k_noaux") & (S.family == "qft") & (S["mode"] == "decomp")].set_index("n_logical").gates_2q
    K["qft_divergence"] = {int(N): {"qiskit": int(qs[N]), "ket": int(ks[N])} for N in sorted(qs.index)}
    # equivalencia
    allq = pd.concat([eq[["subject", "fidelity"]], cv.rename(columns={"config_novo": "subject"})[["subject", "fidelity"]]])
    K["equiv"] = {"n_comparacoes_execucoes": int(len(eq)), "n_cross_versao": int(len(cv)),
                  "n_total": int(len(eq) + len(cv)), "menor_fidelidade": float(allq.fidelity.min()),
                  "maior_desvio": float(1 - allq.fidelity.min())}
    return K


def macros(K):
    v = K["versions"]
    out = ["% Gerado por analyze_v2.py a partir de results/v2 (NAO editar).",
           f"\\newcommand{{\\VOld}}{{{v['old']}}}", f"\\newcommand{{\\VNew}}{{{v['new']}}}",
           f"\\newcommand{{\\VKet}}{{{v['ket']}}}"]
    names = {"q_old_noaux": "QoldNo", "q_old_aux": "QoldAux", "q_new_noaux": "QnewNo", "q_new_aux": "QnewAux",
             "q_new_aux1": "QnewOne", "q_new_aux_legacy": "QnewLeg", "k_noaux": "KetNo", "k_aux": "KetAux"}
    for k, nm in names.items():
        d = K[k]
        out += [f"\\newcommand{{\\{nm}CZ}}{{{th(d['gates_2q'])}}}", f"\\newcommand{{\\{nm}DP}}{{{th(d['depth_2q'])}}}",
                f"\\newcommand{{\\{nm}T}}{{{fmt_t(d['t_compile_s'])}}}", f"\\newcommand{{\\{nm}Q}}{{{d['qubits_total']}}}",
                f"\\newcommand{{\\{nm}Used}}{{{d['aux_used']}}}", f"\\newcommand{{\\{nm}Res}}{{{d['aux_reserved']}}}"]
    out += [f"\\newcommand{{\\KetNoNatT}}{{{fmt_t(K['k_noaux']['native']['t_compile_s'])}}}",
            f"\\newcommand{{\\KetAuxNatT}}{{{fmt_t(K['k_aux']['native']['t_compile_s'])}}}"]
    sw = K["sweep_n16"]
    out += [f"\\newcommand{{\\SweepKetMinCZ}}{{{th(sw['ket']['cz_min'])}}}",
            f"\\newcommand{{\\SweepKetAuxMinCZ}}{{{sw['ket']['aux_reserved_para_cz_min']}}}",
            f"\\newcommand{{\\SweepKetMinDP}}{{{th(sw['ket']['depth_min'])}}}",
            f"\\newcommand{{\\SweepKetAuxMinDP}}{{{sw['ket']['aux_reserved_para_depth_min']}}}",
            f"\\newcommand{{\\SweepKetOneCZ}}{{{th(sw['ket']['cz_com_1_aux'])}}}",
            f"\\newcommand{{\\SweepKetOneDP}}{{{th(sw['ket']['depth_com_1_aux'])}}}",
            f"\\newcommand{{\\SweepQnewMinCZ}}{{{th(sw['q_new']['cz_min'])}}}",
            f"\\newcommand{{\\SweepQnewAuxMinCZ}}{{{sw['q_new']['aux_reserved_para_cz_min']}}}",
            f"\\newcommand{{\\SweepQnewMinDP}}{{{th(sw['q_new']['depth_min'])}}}",
            f"\\newcommand{{\\SweepQnewAuxMinDP}}{{{sw['q_new']['aux_reserved_para_depth_min']}}}",
            f"\\newcommand{{\\SweepQnewMaxUsed}}{{{sw['q_new']['aux_usados_max']}}}",
            f"\\newcommand{{\\SweepQoldMinCZ}}{{{th(sw['q_old']['cz_min'])}}}",
            f"\\newcommand{{\\SweepQoldMaxUsed}}{{{sw['q_old']['aux_usados_max']}}}"]
    for fam, tag in (("qv", "QV"), ("qft", "QFT")):
        for k, nm in (("q_old_noaux", "Qold"), ("q_new_noaux", "Qnew"), ("k_noaux", "KetNo"), ("k_aux", "KetAux")):
            d = K[f"{fam}100_{k}"]
            out += [f"\\newcommand{{\\{tag}{nm}CZ}}{{{th(d['gates_2q'])}}}", f"\\newcommand{{\\{tag}{nm}DP}}{{{th(d['depth_2q'])}}}",
                    f"\\newcommand{{\\{tag}{nm}T}}{{{fmt_t(d['t_compile_s'])}}}", f"\\newcommand{{\\{tag}{nm}Used}}{{{d['aux_used']}}}"]
        out.append(f"\\newcommand{{\\{tag}KetNatT}}{{{fmt_t(K[f'{fam}100_k_noaux']['native']['t_compile_s'])}}}")
    out += [f"\\newcommand{{\\SweepKetSixCZ}}{{{th(K['sweep_n16']['ket']['cz_m6'])}}}",
            f"\\newcommand{{\\SweepKetSixDP}}{{{th(K['sweep_n16']['ket']['dp_m6'])}}}",
            f"\\newcommand{{\\SweepKetEightCZ}}{{{th(K['sweep_n16']['ket']['cz_m8'])}}}",
            f"\\newcommand{{\\SweepKetEightDP}}{{{th(K['sweep_n16']['ket']['dp_m8'])}}}"]
    pc = lambda x: f"{x:.1f}".replace(".", ",")  # noqa: E731
    rt = lambda x: f"{x:.2f}".replace(".", ",")  # noqa: E731
    g = lambda k, f: K[k][f]  # noqa: E731
    out += [
        f"\\newcommand{{\\RedACZ}}{{{pc(100 * (1 - g('q_new_noaux', 'gates_2q') / g('q_old_noaux', 'gates_2q')))}}}",
        f"\\newcommand{{\\RedADP}}{{{pc(100 * (1 - g('q_new_noaux', 'depth_2q') / g('q_old_noaux', 'depth_2q')))}}}",
        f"\\newcommand{{\\SpeedA}}{{{g('q_old_noaux', 't_compile_s') / g('q_new_noaux', 't_compile_s'):.0f}}}",
        f"\\newcommand{{\\RedEold}}{{{pc(100 * (1 - g('q_old_aux', 'gates_2q') / g('q_old_noaux', 'gates_2q')))}}}",
        f"\\newcommand{{\\RedEnew}}{{{pc(100 * (1 - g('q_new_aux', 'gates_2q') / g('q_new_noaux', 'gates_2q')))}}}",
        f"\\newcommand{{\\RedFKet}}{{{pc(100 * (1 - g('k_aux', 'gates_2q') / g('k_noaux', 'gates_2q')))}}}",
        f"\\newcommand{{\\RedFKetDP}}{{{pc(100 * (1 - g('k_aux', 'depth_2q') / g('k_noaux', 'depth_2q')))}}}",
        f"\\newcommand{{\\RatioC}}{{{rt(g('k_noaux', 'gates_2q') / g('q_new_noaux', 'gates_2q'))}}}",
        f"\\newcommand{{\\RatioCDP}}{{{rt(g('k_noaux', 'depth_2q') / g('q_new_noaux', 'depth_2q'))}}}",
        f"\\newcommand{{\\RatioDDP}}{{{rt(g('k_aux', 'depth_2q') / g('q_new_aux', 'depth_2q'))}}}",
        f"\\newcommand{{\\RatioDDPone}}{{{rt(g('k_aux', 'depth_2q') / g('q_new_aux1', 'depth_2q'))}}}",
        f"\\newcommand{{\\KetOldRatio}}{{{pc(100 * g('k_noaux', 'gates_2q') / g('q_old_noaux', 'gates_2q'))}}}",
        f"\\newcommand{{\\RedKetOneAux}}{{{pc(100 * (1 - K['sweep_n16']['ket']['cz_com_1_aux'] / K['sweep_n16']['ket']['cz_sem_aux']))}}}",
        f"\\newcommand{{\\RedQnewOneAux}}{{{pc(100 * (1 - K['sweep_n16']['q_new']['cz_com_1_aux'] / K['sweep_n16']['q_new']['cz_sem_aux']))}}}",
    ]
    e = K["equiv"]
    out += [f"\\newcommand{{\\EqTotal}}{{{e['n_total']}}}", f"\\newcommand{{\\EqRuns}}{{{e['n_comparacoes_execucoes']}}}",
            f"\\newcommand{{\\EqCross}}{{{e['n_cross_versao']}}}",
            "\\newcommand{\\EqMaxDev}{" + f"{e['maior_desvio']:.1e}".replace("e-", "\\times10^{-").replace(".", ",") + "}}"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=os.path.join(HERE, "results", "v2", "manifest.json"))
    ap.add_argument("--figures", default=os.path.join(HERE, "figures", "v2"))
    ap.add_argument("--tex", default=os.path.join(HERE, "artigo", "tabelas_v2.tex"))
    ap.add_argument("--macros", default=os.path.join(HERE, "artigo", "numeros.tex"))
    ap.add_argument("--processed", default=os.path.join(HERE, "results", "v2", "processed"))
    a = ap.parse_args()
    os.makedirs(a.figures, exist_ok=True)
    os.makedirs(a.processed, exist_ok=True)
    man, raw, eq, metas, cv, cvmeta = load_runs(a.manifest)
    report = validate_raw(raw)
    old_v = metas["old"]["environment"]["qiskit"]
    new_v = metas["new"]["environment"]["qiskit"]
    ket_v = metas["new"]["environment"]["ket-lang"]
    versions = {"old": old_v, "new": new_v, "ket": ket_v}
    S = attach_keys(summarize(raw), old_v)
    SW = S[S.family == "mc_sweep"]
    S.to_csv(os.path.join(a.processed, "summary.csv"), index=False)
    SW.to_csv(os.path.join(a.processed, "summary_sweep.csv"), index=False)
    eq_all = pd.concat([eq, cv.assign(subject="cross_versao:" + cv.config_antigo + "->" + cv.config_novo)], ignore_index=True)
    eq_all.to_csv(os.path.join(a.processed, "equivalence_all.csv"), index=False)
    if (eq.status != "ok").any():
        raise DataIntegrityError("equivalencia com falha registrada")
    vers = versions_fmt(versions)
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5})
    figdir = a.figures
    fig_triple(S, ["q_old_noaux", "q_new_noaux"], "A — Evolução do Qiskit sem auxiliares", "fig_A", figdir, vers)
    fig_triple(S, ["q_old_aux", "q_new_aux", "q_new_aux_legacy"], "B — Evolução do Qiskit com auxiliares", "fig_B", figdir, vers)
    fig_triple(S, ["q_new_noaux", "k_noaux"], "C — Qiskit recente × Ket, sem auxiliares", "fig_C", figdir, vers)
    fig_triple(S, ["q_new_aux", "q_new_aux1", "k_aux"], "D — Qiskit recente × Ket, com auxiliares", "fig_D", figdir, vers)
    fig_single(S, MAIN_SIX, "gates_2q", "Portas de 2 qubits", "E — Portas de 2 qubits, seis configurações", "fig_E", figdir, vers)
    fig_single(S, MAIN_SIX, "depth_2q", "Profundidade de 2 qubits", "F — Profundidade de 2 qubits, seis configurações",
               "fig_F", figdir, vers)
    fig_G(S, vers, figdir)
    fig_H(S, SW, vers, figdir, versions)
    K = key_numbers(S, SW, eq, cv, cvmeta, versions, metas)
    json.dump(K, open(os.path.join(a.processed, "key_numbers.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    open(a.macros, "w", encoding="utf-8").write(macros(K))
    report["figuras"] = sorted(os.path.basename(p) for p in glob.glob(os.path.join(figdir, "fig_*.png")))
    json.dump(report, open(os.path.join(a.processed, "validation.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    import tables_v2
    tables_v2.write(S, SW, eq, cv, K, metas, versions, a.tex)
    print("OK: figuras em", figdir, "| numeros em", a.macros, "| tabelas em", a.tex)


if __name__ == "__main__":
    main()
