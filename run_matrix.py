#!/usr/bin/env python3
"""Executor v2 da matriz experimental Qiskit x Ket.

Pergunta: como a versao do SDK e a disponibilidade de qubits auxiliares influenciam a eficiencia da compilacao
de circuitos multi-controlados?

Cada execucao cria  results/v2/<run_id>/  com:
  raw.csv           uma linha por (familia, variante, n, configuracao, repeticao)  -- inclui falhas (status=failed)
  equivalence.csv   fidelidades (vetor de estado a partir de |0..0>) e tempo de simulacao, separado do de compilacao
  metadata.json     versoes, SO, Python, argumentos, sementes, comando, hashes SHA-256 dos arquivos, datas
  run.log           log completo
  compiled/*.qpy    circuitos Qiskit compilados pequenos (para a equivalencia entre versoes)
Nada e sobrescrito: cada execucao tem run_id proprio. `--from-metadata` repete uma execucao.

Partes (--parts): mc (= mcb + mch), sweep, qv, qft, equiv   (padrao: todas)
Ferramentas (--tools): qiskit, ket           (o ambiente precisa ter o pacote instalado)

Exemplos:
  python run_matrix.py --quick --label teste
  python run_matrix.py --tools qiskit,ket --label qiskit-2.6.3_ket-0.10.5
  python run_matrix.py --tools qiskit --repeats 3 --label qiskit-1.2.0     # em um venv com qiskit==1.2.0
  python run_matrix.py --from-metadata results/v2/<run_id>/metadata.json
"""
import argparse
import csv
import datetime
import hashlib
import json
import logging
import os
import platform
import sys
import time
import traceback
import warnings
from importlib.metadata import PackageNotFoundError, version

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
sys.path.insert(0, HERE)

from circuits import (  # noqa: E402
    multi_control_circuit,
    multi_control_circuit_aux,
    multi_control_circuit_hls,
    qft_qasm_path,
    qv_qasm_path,
)
from runners import (  # noqa: E402
    ket_decomp_metrics,
    ket_native_ops,
    ket_run,
    native_ops_to_qiskit,
    ops_metrics,
    run_qiskit_translation,
    state_fidelity_from_zero,
    used_qubits,
)

SCHEMA = "2.0"
BASIS_BP = ["rx", "ry", "rz", "cz"]   # base do teste multi_control_decompose (Benchpress)
BASIS_SX = ["sx", "x", "rz", "cz"]    # base do teste QV_basis_change (Benchpress)

RAW_FIELDS = ["run_id", "family", "variant", "n_logical", "tool", "tool_version", "config_id", "mode",
              "aux_reserved", "aux_used", "qubits_total", "rep", "t_build_s", "t_compile_s", "t_sim_s",
              "cz_count", "cnot_count", "gates_2q", "gates_total", "depth_total", "depth_2q",
              "status", "error", "note", "seed", "os", "python"]
EQ_FIELDS = ["run_id", "family", "variant", "n_logical", "subject", "fidelity", "aux_reserved", "aux_used",
             "qubits_total", "t_sim_s", "status", "error"]


def ver(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


class Run:
    def __init__(self, args):
        self.args = args
        self.resume = bool(args.resume)
        if self.resume:   # continua a MESMA execucao (cada chamada tem limite de tempo em alguns ambientes)
            self.dir = os.path.abspath(args.resume)
            self.run_id = os.path.basename(self.dir)
            os.makedirs(os.path.join(self.dir, "compiled"), exist_ok=True)
        else:
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self.run_id = f"{stamp}_{args.label}"
            self.dir = os.path.join(args.out, self.run_id)
            os.makedirs(os.path.join(self.dir, "compiled"), exist_ok=False)
        self.log = logging.getLogger(self.run_id)
        self.log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for h in (logging.FileHandler(os.path.join(self.dir, "run.log"), encoding="utf-8"), logging.StreamHandler()):
            h.setFormatter(fmt)
            self.log.addHandler(h)
        mode = "a" if self.resume else "w"
        self.raw_fh = open(os.path.join(self.dir, "raw.csv"), mode, newline="", encoding="utf-8")
        self.raw = csv.DictWriter(self.raw_fh, fieldnames=RAW_FIELDS)
        self.eq_fh = open(os.path.join(self.dir, "equivalence.csv"), mode, newline="", encoding="utf-8")
        self.eq = csv.DictWriter(self.eq_fh, fieldnames=EQ_FIELDS)
        if not self.resume:
            self.raw.writeheader()
            self.eq.writeheader()
        self.started = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.os, self.py = platform.platform(), platform.python_version()
        self.n_rows = self.n_failed = 0
        self.warn_seen = set()

    def emit(self, **kw):
        row = {k: kw.get(k, "") for k in RAW_FIELDS}
        row.update(run_id=self.run_id, os=self.os, python=self.py)
        row.setdefault("status", "ok")
        if not row["status"]:
            row["status"] = "ok"
        if row["status"] != "ok":
            self.n_failed += 1
        self.raw.writerow(row)
        self.raw_fh.flush()
        self.n_rows += 1

    def emit_eq(self, **kw):
        row = {k: kw.get(k, "") for k in EQ_FIELDS}
        row["run_id"] = self.run_id
        row["status"] = row["status"] or "ok"
        self.eq.writerow(row)
        self.eq_fh.flush()

    def close(self, env, matrix):
        self.raw_fh.close()
        self.eq_fh.close()
        for h in self.log.handlers:
            h.flush()
        files = {}
        for name in ("raw.csv", "equivalence.csv", "run.log"):
            with open(os.path.join(self.dir, name), "rb") as fh:
                files[name] = hashlib.sha256(fh.read()).hexdigest()
        mpath = os.path.join(self.dir, "metadata.json")
        prev = json.load(open(mpath, encoding="utf-8")) if (self.resume and os.path.exists(mpath)) else {}
        invocations = prev.get("invocacoes", []) + [{"command": " ".join(sys.argv), "parts": self.args.parts,
                                                     "started_utc": self.started}]
        total_rows = sum(1 for _ in open(os.path.join(self.dir, "raw.csv"), encoding="utf-8")) - 1
        meta = {
            "schema": SCHEMA, "run_id": self.run_id, "label": prev.get("label", self.args.label),
            "started_utc": prev.get("started_utc", self.started),
            "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "command": " ".join(sys.argv), "invocacoes": invocations, "args": {**prev.get("args", {}), **vars(self.args)},
            "environment": env,
            "seeds": {"circuitos": "deterministicos (sem aleatoriedade); QV: arquivos do Benchpress com semente 12345 "
                                   "no nome; QFT: arquivos fixos", "otimizador": "nao se aplica"},
            "definicoes": {
                "cz_count": "portas CZ no circuito de saida (traducao do Qiskit; modo nativo do Ket)",
                "cnot_count": "portas CNOT na saida do modo de decomposicao do Ket (0 nos demais modos)",
                "gates_2q": "cz_count + cnot_count (use esta para comparar ferramentas)",
                "t_compile_s": "Qiskit: estagio de traducao (sem construir o circuito); Ket: Libket decompõe + entrega ao alvo "
                               "de captura (modo native inclui callbacks Python). Nao inclui simulacao.",
                "t_sim_s": "so em equivalence.csv: tempo da simulacao de vetor de estado (nao e compilacao)",
                "aux_reserved": "qubits adicionais DISPONIVEIS ao compilador (Qiskit: qubits extras no circuito; Ket: capacidade)",
                "aux_used": "qubits alem dos logicos que aparecem em alguma porta do circuito compilado",
            },
            "matriz": sorted(set(prev.get("matriz", []) + matrix)), "n_linhas_raw": total_rows,
            "n_falhas_nesta_invocacao": self.n_failed, "sha256": files,
            "reproduzir": f"python run_matrix.py --from-metadata results/v2/{self.run_id}/metadata.json",
        }
        with open(os.path.join(self.dir, "metadata.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, ensure_ascii=False)


def environment():
    cpu = None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        cpu = platform.processor()
    return {"python": platform.python_version(), "os": platform.platform(), "cpu": cpu, "cpu_count": os.cpu_count(),
            "qiskit": ver("qiskit"), "ket-lang": ver("ket-lang"), "numpy": ver("numpy"), "scipy": ver("scipy")}


# ----------------------------------------------------------------------------- configuracoes
def qiskit_mc_configs(n, variant):
    """[(config_id, aux_reserved, construtor)] -- cada construtor devolve o circuito de ENTRADA do compilador."""
    m3 = max(n - 3, 0)
    return [
        ("qiskit_noaux", 0, lambda: multi_control_circuit(n, variant)),
        ("qiskit_aux_legacy_vchain", m3, lambda: multi_control_circuit_aux(n, "vchain", variant)),
        ("qiskit_aux_legacy_recursive", 1 if n >= 6 else 0, lambda: multi_control_circuit_aux(n, "recursive", variant)),
        ("qiskit_aux_hls_nm3", m3, lambda: multi_control_circuit_hls(n, m3, variant)),
        ("qiskit_aux_hls_cap1", 1, lambda: multi_control_circuit_hls(n, 1, variant)),
    ]


def build(builder):
    """Executa o construtor capturando avisos de obsolescencia (registrados na coluna `note`)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        circ = builder()
    notes = sorted({f"{x.category.__name__}: {str(x.message)[:150]}" for x in w
                    if issubclass(x.category, DeprecationWarning)})
    return circ, ("; ".join(notes) if notes else "")


def qiskit_aux_used(out, n):
    return len({out.find_bit(q).index for inst in out.data for q in inst.qubits if out.find_bit(q).index >= n})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tools", default="qiskit,ket")
    ap.add_argument("--parts", default="mc,sweep,qv,qft,equiv")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "v2"))
    ap.add_argument("--from-metadata", default=None)
    ap.add_argument("--resume", default=None, help="diretorio de uma execucao existente a continuar (acrescenta linhas)")
    args = ap.parse_args()
    if args.from_metadata:
        with open(args.from_metadata, encoding="utf-8") as fh:
            old = json.load(fh)["args"]
        old.pop("from_metadata", None)
        old.pop("resume", None)
        old["label"] = old["label"] + "_repro"
        for k, v in old.items():
            if k != "out":          # --out da linha de comando prevalece (nao reescreve a execucao original)
                setattr(args, k, v)
        args.from_metadata = None
    tools = set(args.tools.split(","))
    parts = set(args.parts.split(","))
    # 'mc' = as duas variantes; 'mcb' (bench) e 'mch' (hadamard) permitem dividir a etapa em chamadas menores
    variants_sel = [v for v, code in (("bench", "mcb"), ("hadamard", "mch")) if "mc" in parts or code in parts]
    repeats = args.repeats or (2 if args.quick else 7)
    nat_rep = max(1, min(repeats, 3))
    mc_ns = [4, 8, 12, 16] if args.quick else list(range(4, 17))
    sweep_ns = [8] if args.quick else [8, 12, 16]
    fam_ns = [10, 20] if args.quick else [10, 20, 40, 60, 80, 100]
    eq_mc_ns = [3, 4, 6] if args.quick else [3, 4, 5, 6, 7, 8]
    eq_fam_ns = [4, 8] if args.quick else [4, 8, 12, 16]

    run = Run(args)
    log = run.log
    env = environment()
    log.info("run_id=%s ferramentas=%s partes=%s repeticoes=%s env=%s", run.run_id, sorted(tools), sorted(parts),
             repeats, env)
    qv, kv = ver("qiskit"), ver("ket-lang")
    if "ket" in tools and kv is None:
        raise SystemExit("ket-lang nao instalado neste ambiente: use --tools qiskit")
    matrix = []

    def safe(desc, fn, **row):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001  (falhas viram linhas explicitas, nunca dados fabricados)
            log.error("FALHA %s: %s\n%s", desc, exc, traceback.format_exc())
            run.emit(status="failed", error=f"{type(exc).__name__}: {str(exc)[:300]}", **row)

    # ---------------------------------------------------------------- Qiskit: matriz multi-controlada
    if "qiskit" in tools and variants_sel:
        for variant in variants_sel:
            for n in mc_ns:
                for cfg, aux_res, builder in qiskit_mc_configs(n, variant):
                    base = dict(family="mc", variant=variant, n_logical=n, tool="qiskit", tool_version=qv,
                                config_id=cfg, mode="translate", aux_reserved=aux_res, seed="n/a")

                    def go(base=base, builder=builder, n=n):
                        circ, note = build(builder)
                        times, out, m = run_qiskit_translation(circ, BASIS_BP, repeats)
                        au = qiskit_aux_used(out, n)
                        for rep, t in enumerate(times):
                            run.emit(**base, rep=rep, t_compile_s=t, aux_used=au, qubits_total=n + au,
                                     cz_count=m["cz_count"], cnot_count=out.count_ops().get("cx", 0),
                                     gates_2q=m["cz_count"] + out.count_ops().get("cx", 0), gates_total=m["gates_total"],
                                     depth_total=m["depth_total"], depth_2q=m["depth_2q"], note=note)
                    safe(f"qiskit {cfg} {variant} n={n}", go, **base)
                log.info("[qiskit] mc %s n=%d ok", variant, n)
        matrix += [c[0] for c in qiskit_mc_configs(8, "bench")]

    # ---------------------------------------------------------------- Ket: matriz multi-controlada
    if "ket" in tools and variants_sel:
        from run_experiments import ket_mc_program

        for variant in variants_sel:
            for n in mc_ns:
                prog = ket_mc_program(n, variant)
                for cfg, nq in (("ket_noaux", n), ("ket_aux", 2 * n)):
                    for mode, reps in (("decomp", repeats), ("native", nat_rep)):
                        base = dict(family="mc", variant=variant, n_logical=n, tool="ket", tool_version=kv,
                                    config_id=cfg, mode=mode, aux_reserved=nq - n, seed="n/a")

                        def go(base=base, prog=prog, n=n, nq=nq, mode=mode, reps=reps):
                            rows, gates = ket_run(prog, n, nq, native=(mode == "native"), repeats=reps)
                            if mode == "native":
                                ops = ket_native_ops(gates)
                                m = ops_metrics(ops)
                                extra = dict(cz_count=m["cz_count"], cnot_count=0, gates_2q=m["cz_count"],
                                             gates_total=m["gates_total"], depth_total=m["depth_total"],
                                             depth_2q=m["depth_2q"], qubits_total=max(n, used_qubits(ops)))
                            else:
                                m = ket_decomp_metrics(gates)
                                extra = dict(cz_count=0, cnot_count=m["cz_count"], gates_2q=m["cz_count"],
                                             depth_2q=m["depth_2q"], qubits_total=max(n, m["qubits_used"]))
                            extra["aux_used"] = extra["qubits_total"] - n
                            for rep, r in enumerate(rows):
                                run.emit(**base, rep=rep, t_build_s=r["t_build"], t_compile_s=r["t_compile"], **extra)
                        safe(f"ket {cfg} {mode} {variant} n={n}", go, **base)
                log.info("[ket] mc %s n=%d ok", variant, n)
        matrix += ["ket_noaux", "ket_aux"]

    # ---------------------------------------------------------------- varredura da capacidade de auxiliares
    if "sweep" in parts:
        if "qiskit" in tools:
            for n in sweep_ns:
                for m_cap in range(0, n + 1):
                    base = dict(family="mc_sweep", variant="bench", n_logical=n, tool="qiskit", tool_version=qv,
                                config_id="qiskit_hls_cap", mode="translate", aux_reserved=m_cap, seed="n/a")

                    def go(base=base, n=n, m_cap=m_cap):
                        circ, note = build(lambda: multi_control_circuit_hls(n, m_cap, "bench"))
                        times, out, m = run_qiskit_translation(circ, BASIS_BP, max(repeats // 2, 1))
                        au = qiskit_aux_used(out, n)
                        for rep, t in enumerate(times):
                            run.emit(**base, rep=rep, t_compile_s=t, aux_used=au, qubits_total=n + au,
                                     cz_count=m["cz_count"], cnot_count=0, gates_2q=m["cz_count"],
                                     gates_total=m["gates_total"], depth_total=m["depth_total"],
                                     depth_2q=m["depth_2q"], note=note)
                    safe(f"qiskit sweep n={n} m={m_cap}", go, **base)
                log.info("[qiskit] sweep n=%d ok", n)
        if "ket" in tools:
            from run_experiments import ket_mc_program

            for n in sweep_ns:
                prog = ket_mc_program(n, "bench")
                for m_cap in range(0, n + 1):
                    base = dict(family="mc_sweep", variant="bench", n_logical=n, tool="ket", tool_version=kv,
                                config_id="ket_cap", mode="decomp", aux_reserved=m_cap, seed="n/a")

                    def go(base=base, prog=prog, n=n, m_cap=m_cap):
                        rows, gates = ket_run(prog, n, n + m_cap, native=False, repeats=max(repeats // 2, 1))
                        m = ket_decomp_metrics(gates)
                        qt = max(n, m["qubits_used"])
                        for rep, r in enumerate(rows):
                            run.emit(**base, rep=rep, t_build_s=r["t_build"], t_compile_s=r["t_compile"],
                                     aux_used=qt - n, qubits_total=qt, cz_count=0, cnot_count=m["cz_count"],
                                     gates_2q=m["cz_count"], depth_2q=m["depth_2q"])
                    safe(f"ket sweep n={n} m={m_cap}", go, **base)
                log.info("[ket] sweep n=%d ok", n)

    # ---------------------------------------------------------------- QV e QFT (traducao de base)
    for fam, path_fn in (("qv", qv_qasm_path), ("qft", qft_qasm_path)):
        if fam not in parts:
            continue
        if "qiskit" in tools:
            from qiskit import QuantumCircuit

            for n in fam_ns:
                base = dict(family=fam, variant="-", n_logical=n, tool="qiskit", tool_version=qv,
                            config_id="qiskit_noaux", mode="translate", aux_reserved=0,
                            seed="12345" if fam == "qv" else "n/a")

                def go(base=base, n=n):
                    t0 = time.perf_counter()
                    circ = QuantumCircuit.from_qasm_file(path_fn(n))
                    t_load = time.perf_counter() - t0
                    times, out, m = run_qiskit_translation(circ, BASIS_SX, repeats if n < 60 else 3)
                    for rep, t in enumerate(times):
                        run.emit(**base, rep=rep, t_build_s=t_load, t_compile_s=t, aux_used=0, qubits_total=n,
                                 cz_count=m["cz_count"], cnot_count=out.count_ops().get("cx", 0),
                                 gates_2q=m["cz_count"], gates_total=m["gates_total"], depth_total=m["depth_total"],
                                 depth_2q=m["depth_2q"])
                safe(f"qiskit {fam} N={n}", go, **base)
                log.info("[qiskit] %s N=%d ok", fam, n)
        if "ket" in tools:
            from run_experiments import ket_qasm_program

            for n in fam_ns:
                prog = ket_qasm_program(path_fn(n))
                for cfg, nq in (("ket_noaux", n), ("ket_aux", 2 * n)):
                    for mode, reps in (("decomp", repeats if n < 100 else 3), ("native", nat_rep if n < 100 else 1)):
                        base = dict(family=fam, variant="-", n_logical=n, tool="ket", tool_version=kv, config_id=cfg,
                                    mode=mode, aux_reserved=nq - n, seed="12345" if fam == "qv" else "n/a")

                        def go(base=base, prog=prog, n=n, nq=nq, mode=mode, reps=reps):
                            rows, gates = ket_run(prog, n, nq, native=(mode == "native"), repeats=reps)
                            if mode == "native":
                                ops = ket_native_ops(gates)
                                m = ops_metrics(ops)
                                extra = dict(cz_count=m["cz_count"], cnot_count=0, gates_2q=m["cz_count"],
                                             gates_total=m["gates_total"], depth_total=m["depth_total"],
                                             depth_2q=m["depth_2q"], qubits_total=max(n, used_qubits(ops)))
                            else:
                                m = ket_decomp_metrics(gates)
                                extra = dict(cz_count=0, cnot_count=m["cz_count"], gates_2q=m["cz_count"],
                                             depth_2q=m["depth_2q"], qubits_total=max(n, m["qubits_used"]))
                            extra["aux_used"] = extra["qubits_total"] - n
                            for rep, r in enumerate(rows):
                                run.emit(**base, rep=rep, t_build_s=r["t_build"], t_compile_s=r["t_compile"], **extra)
                        safe(f"ket {cfg} {mode} {fam} N={n}", go, **base)
                log.info("[ket] %s N=%d ok", fam, n)

    # ---------------------------------------------------------------- equivalencia (simulacao != compilacao)
    if "equiv" in parts:
        from qiskit import QuantumCircuit, qpy

        def fid(a, b):
            t0 = time.perf_counter()
            f = state_fidelity_from_zero(a, b)
            return f, time.perf_counter() - t0

        for variant in ("bench", "hadamard"):
            for n in eq_mc_ns:
                ref = multi_control_circuit(n, variant)
                compiled = {}
                if "qiskit" in tools:
                    for cfg, aux_res, builder in qiskit_mc_configs(n, variant):
                        eqb = dict(family="mc", variant=variant, n_logical=n, subject=cfg, aux_reserved=aux_res)

                        def go(eqb=eqb, builder=builder, cfg=cfg):
                            circ, _note = build(builder)
                            _t, out, _m = run_qiskit_translation(circ, BASIS_BP, 1)
                            f, ts = fid(ref, out)
                            au = qiskit_aux_used(out, n)
                            run.emit_eq(**eqb, fidelity=f, aux_used=au, qubits_total=n + au, t_sim_s=ts)
                            compiled[cfg] = out
                            if variant == "hadamard" and n in (4, 6, 8):
                                with open(os.path.join(run.dir, "compiled", f"{cfg}_n{n}.qpy"), "wb") as fh:
                                    qpy.dump(out, fh)
                        safe(f"equiv {cfg} n={n}", go, family="mc", variant=variant, n_logical=n, config_id=cfg,
                             mode="equiv")
                if "ket" in tools:
                    from run_experiments import ket_mc_program

                    for cfg, nq in (("ket_noaux", n), ("ket_aux", 2 * n)):
                        eqb = dict(family="mc", variant=variant, n_logical=n, subject=cfg, aux_reserved=nq - n)

                        def go(eqb=eqb, nq=nq, cfg=cfg):
                            _r, gates = ket_run(ket_mc_program(n, variant), n, nq, native=True, repeats=0)
                            k = max(n, used_qubits(ket_native_ops(gates)))
                            kc = native_ops_to_qiskit(gates, k)
                            f, ts = fid(ref, kc)
                            run.emit_eq(**eqb, fidelity=f, aux_used=k - n, qubits_total=k, t_sim_s=ts)
                            compiled[cfg] = kc
                        safe(f"equiv {cfg} n={n}", go, family="mc", variant=variant, n_logical=n, config_id=cfg,
                             mode="equiv")
                    if "qiskit" in tools:   # comparacao DIRETA Qiskit x Ket (nao apenas ambos contra o original)
                        for qc_, kc_ in (("qiskit_noaux", "ket_noaux"), ("qiskit_aux_hls_nm3", "ket_aux")):
                            if qc_ in compiled and kc_ in compiled:
                                f, ts = fid(compiled[qc_], compiled[kc_])
                                run.emit_eq(family="mc", variant=variant, n_logical=n, subject=f"cross_{qc_}_vs_{kc_}",
                                            fidelity=f, qubits_total=max(compiled[qc_].num_qubits, compiled[kc_].num_qubits),
                                            t_sim_s=ts)
                log.info("[equiv] mc %s n=%d ok", variant, n)
        for fam, path_fn in (("qv", qv_qasm_path), ("qft", qft_qasm_path)):
            for n in eq_fam_ns:
                path = path_fn(n)
                prefix = [i for i in range(n) if i % 3 == 1] if fam == "qft" else []
                ref = QuantumCircuit(n)
                if prefix:
                    ref.x(prefix)
                ref.compose(QuantumCircuit.from_qasm_file(path), inplace=True)
                if "qiskit" in tools:
                    def go(ref=ref, n=n):
                        _t, out, _m = run_qiskit_translation(ref, BASIS_SX, 1)
                        f, ts = fid(ref, out)
                        run.emit_eq(family=fam, variant="-", n_logical=n, subject="qiskit_noaux", aux_reserved=0,
                                    fidelity=f, aux_used=0, qubits_total=n, t_sim_s=ts)
                    safe(f"equiv qiskit {fam} N={n}", go, family=fam, variant="-", n_logical=n, mode="equiv")
                if "ket" in tools:
                    from run_experiments import ket_qasm_program

                    for cfg, nq in (("ket_noaux", n), ("ket_aux", 2 * n)):
                        def go(ref=ref, n=n, nq=nq, cfg=cfg, path=path, prefix=prefix):
                            _r, gates = ket_run(ket_qasm_program(path, prefix), n, nq, native=True, repeats=0)
                            k = max(n, used_qubits(ket_native_ops(gates)))
                            f, ts = fid(ref, native_ops_to_qiskit(gates, k))
                            run.emit_eq(family=fam, variant="-", n_logical=n, subject=cfg, aux_reserved=nq - n,
                                        fidelity=f, aux_used=k - n, qubits_total=k, t_sim_s=ts)
                        safe(f"equiv {cfg} {fam} N={n}", go, family=fam, variant="-", n_logical=n, mode="equiv")
                log.info("[equiv] %s N=%d ok", fam, n)

    log.info("Concluido: %s (linhas=%d, falhas=%d)", run.dir, run.n_rows, run.n_failed)
    run.close(env, sorted(set(matrix)))   # o hash de run.log so e calculado depois da ultima linha do log


if __name__ == "__main__":
    main()
