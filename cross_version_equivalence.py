#!/usr/bin/env python3
"""Equivalencia ENTRE versoes do Qiskit: compara, por vetor de estado a partir de |0..0>, os circuitos compilados
guardados (QPY) por duas execucoes de run_matrix.py (ex.: Qiskit 1.2.0 e Qiskit 2.6.3).
Uso: python cross_version_equivalence.py <run_dir_antigo> <run_dir_novo>   (rodar no ambiente MAIS NOVO,
que le QPY das duas versoes). Gera results/v2/<id>_cross-version-equivalence/{equivalence.csv,metadata.json,run.log}."""
import csv
import datetime
import glob
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from qiskit import qpy  # noqa: E402
from runners import state_fidelity_from_zero  # noqa: E402
from importlib.metadata import version  # noqa: E402


def load(run_dir):
    out = {}
    for p in glob.glob(os.path.join(run_dir, "compiled", "*.qpy")):
        m = re.match(r"(.+)_n(\d+)\.qpy$", os.path.basename(p))
        with open(p, "rb") as fh:
            out[(m.group(1), int(m.group(2)))] = qpy.load(fh)[0]
    return out


def main(old_dir, new_dir):
    old, new = load(old_dir), load(new_dir)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outdir = os.path.join(HERE, "results", "v2", f"{stamp}_cross-version-equivalence")
    os.makedirs(outdir)
    rows = []
    for (cfg_o, n), c_o in sorted(old.items()):
        for (cfg_n, n2), c_n in sorted(new.items()):
            if n2 != n:
                continue
            rows.append({"n_logical": n, "config_antigo": cfg_o, "config_novo": cfg_n,
                         "fidelity": state_fidelity_from_zero(c_o, c_n),
                         "qubits_antigo": c_o.num_qubits, "qubits_novo": c_n.num_qubits})
    path = os.path.join(outdir, "equivalence.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {"schema": "2.0", "tipo": "equivalencia-entre-versoes", "old_run": os.path.basename(old_dir.rstrip("/")),
            "new_run": os.path.basename(new_dir.rstrip("/")), "qiskit_leitor": version("qiskit"),
            "variante": "hadamard (entrada em superposicao), n in {4,6,8}", "n_comparacoes": len(rows),
            "menor_fidelidade": min(r["fidelity"] for r in rows),
            "sha256": {"equivalence.csv": hashlib.sha256(open(path, "rb").read()).hexdigest()},
            "criado_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "command": " ".join(sys.argv)}
    json.dump(meta, open(os.path.join(outdir, "metadata.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    open(os.path.join(outdir, "run.log"), "w", encoding="utf-8").write(
        f"{len(rows)} comparacoes; menor fidelidade {meta['menor_fidelidade']}\n")
    print(outdir, len(rows), meta["menor_fidelidade"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
