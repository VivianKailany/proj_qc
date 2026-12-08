#!/usr/bin/env bash
# Reproduz os testes de MANIPULACAO do Benchpress com o harness original, nas duas configuracoes do artigo:
#   (a) etiqueta 1.0 do repositorio + Qiskit 1.2.0 (versao usada por Nation et al.)  -> venv separado
#   (b) ramo principal do repositorio + Qiskit mais recente (ambiente atual)
# Requer acesso a github.com e pypi.org. Saidas: results/benchpress_original_*.json
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-$ROOT/.bp_work}"
mkdir -p "$WORK" "$ROOT/results"

echo "== (a) Benchpress 1.0 + Qiskit 1.2.0 =="
[ -d "$WORK/bp10" ] || git clone -q --depth 1 --branch 1.0 https://github.com/Qiskit/benchpress.git "$WORK/bp10"
python3 -m venv "$WORK/venv_q12"
"$WORK/venv_q12/bin/pip" install -q "qiskit==1.2.0" "qiskit-ibm-runtime==0.29.0" "pytest==8.1.1" "pytest-benchmark==4.0.0"
( cd "$WORK/bp10/benchpress" && PYTHONPATH="$WORK/bp10" "$WORK/venv_q12/bin/python" -m pytest \
    qiskit_gym/manipulate/test_manipulate.py -q -p no:cacheprovider \
    --benchmark-json="$ROOT/results/benchpress_original_qiskit-1.2.0.json" )

echo "== (b) Benchpress (ramo principal) + Qiskit atual =="
[ -d "$WORK/bphead" ] || git clone -q --depth 1 https://github.com/Qiskit/benchpress.git "$WORK/bphead"
python3 -m pip install -q qiskit qiskit-ibm-runtime pytest pytest-benchmark
( cd "$WORK/bphead/benchpress" && PYTHONPATH="$WORK/bphead" python3 -m pytest \
    qiskit_gym/manipulate/test_manipulate.py -q -p no:cacheprovider \
    --benchmark-json="$ROOT/results/benchpress_original_qiskit-latest.json" )
echo "Concluido. Rode 'python make_plots.py' para atualizar tabelas e figuras."
