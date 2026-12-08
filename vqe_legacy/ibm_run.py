"""Etapa final: avalia a energia nos parâmetros ótimos em um backend IBM.
Uso:
  python ibm_run.py --params theta.json --model h2 --fake                 # teste local com ruído (grátis)
  python ibm_run.py --params theta.json --model h2 --backend ibm_kingston # QPU real 
Requer, para QPU real: QiskitRuntimeService.save_account(...) feito antes (token da sua conta IBM Quantum).
theta.json = lista de floats salva a partir do resultado do VQE no simulador (res['theta']).
"""
import argparse, json
import numpy as np
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import EstimatorV2 as RtEstimator
from common import get_terms, exact_ground_energy
from qiskit_backend import build_ansatz, to_sparse_pauli

ap = argparse.ArgumentParser()
ap.add_argument("--params", required=True)
ap.add_argument("--model", default="h2")
ap.add_argument("--n", type=int, default=2)
ap.add_argument("--layers", type=int, default=1)
ap.add_argument("--backend", default=None)
ap.add_argument("--fake", action="store_true")
ap.add_argument("--shots", type=int, default=4000)
a = ap.parse_args()

n = 2 if a.model == "h2" else a.n
terms = get_terms(a.model, n)
theta = np.array(json.load(open(a.params)))
qc, obs = build_ansatz(n, a.layers), to_sparse_pauli(terms, n)

if a.fake:
    from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
    from qiskit_aer import AerSimulator
    be = AerSimulator.from_backend(FakeSherbrooke())
    from qiskit_aer.primitives import EstimatorV2 as AerEst
    est_cls = lambda: AerEst.from_backend(be)
else:
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()
    be = service.backend(a.backend) if a.backend else service.least_busy(operational=True, simulator=False)
    est_cls = None
print("backend:", be.name)

pm = generate_preset_pass_manager(optimization_level=3, backend=be)
isa_qc = pm.run(qc)
isa_obs = obs.apply_layout(isa_qc.layout)

if a.fake:
    est = est_cls()
    est.options.default_shots = a.shots
    val = est.run([(isa_qc, isa_obs, theta)]).result()[0].data.evs
else:
    est = RtEstimator(mode=be)                 # modo job (Open Plan não permite session/batch)
    est.options.default_shots = a.shots
    est.options.resilience_level = 1           # mitigação (TREX); aumente com cuidado: custa tempo de QPU
    job = est.run([(isa_qc, isa_obs, theta)])
    print("job id:", job.job_id())
    val = job.result()[0].data.evs
print(f"E (hardware/ruído) = {float(val):.6f}   E exata = {exact_ground_energy(terms, n):.6f}")
print("profundidade pós-transpilação:", isa_qc.depth(), "| portas 2q:", isa_qc.num_nonlocal_gates())
