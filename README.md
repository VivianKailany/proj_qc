# Qiskit × Ket: versões, qubits auxiliares e compilação de circuitos multi-controlados (v2)

Projeto de pesquisa (simulador/CPU; sem GPU, cluster, credenciais IBM ou hardware quântico).

**Pergunta:** como a evolução das versões dos SDKs e a disponibilidade de qubits auxiliares influenciam a eficiência da
compilação de circuitos multi-controlados? **RQ1** evolução do Qiskit; **RQ2** efeito dos auxiliares (e compromisso portas × qubits);
**RQ3** Qiskit recente × Ket. O recorte reproduz dois testes do Benchpress (Nation et al., Nat. Comput. Sci. 5, 427–435, 2025).

## Arquitetura
```
run_matrix.py              executor v2 (metadados, falhas registradas, varredura de auxiliares)  -> results/v2/<run_id>/
cross_version_equivalence.py  equivalência entre versões do Qiskit (circuitos QPY)
analyze_v2.py + tables_v2.py  validação dos dados, figuras A–H (figures/v2), tabelas e macros LaTeX (artigo/)
reports/                   relatório de auditoria, relatório de testes, JUnit
run_experiments.py, make_plots.py   executor/análise 
vqe_legacy/                código VQE anterior (fora do escopo)
```
Ferramentas: Qiskit 1.2.0 (versão do artigo) e 2.6.3, Ket 0.10.5.


## Instalação
Linux/macOS: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
**Windows (Python 3.11)**:
`py -3.11 -m venv .venv` · `.venv\Scripts\activate` · `pip install -r requirements.txt`.
O Qiskit 1.2.0 precisa de um ambiente separado: `python -m venv .venv_q12` e `pip install qiskit==1.2.0 numpy scipy`.

## Executar
```bash
python -m pytest tests -q                         # 32 testes (~30 s)
python run_matrix.py --quick --label teste        # execução rápida (< 1 min)
python run_matrix.py --label qiskit-2.6.3_ket-0.10.5                      # completa (partes: mc, sweep, qv, qft, equiv)
.venv_q12/bin/python run_matrix.py --tools qiskit --repeats 3 --label qiskit-1.2.0
python cross_version_equivalence.py results/v2/<run_1.2.0> results/v2/<run_2.6.3>
python analyze_v2.py                              # figuras A–H, tabelas, números (usa results/v2/manifest.json)
```
Cada chamada de `run_matrix.py` pode ser dividida (`--parts mcb,mch,sweep,qv,qft,equiv` + `--resume <dir>`). Reproduzir uma execução:
`python run_matrix.py --from-metadata results/v2/<run_id>/metadata.json`.

## Resultados (cada execução: raw.csv, equivalence.csv, metadata.json, run.log, compiled/*.qpy)
Colunas e definições estão em `metadata.json` (`definicoes`). `gates_2q` = CZ + CNOT; `aux_reserved` = capacidade extra; `aux_used` = qubits
extras que aparecem em portas; o tempo de simulação (`t_sim_s`) só existe na equivalência.

## Limitações
Um circuito (multi-controlado) exercita auxiliares; tempos de Qiskit e Ket não medem o mesmo trabalho; CPU de 1 núcleo, 3–7 repetições;
`MCXVChain`/`MCXRecursive` são obsoletas no Qiskit ≥ 2.1; o Ket descarta rotações desprezíveis na QFT (circuito aproximado);
equivalência só para n ≤ 8 e N ≤ 16; Windows/Python 3.11 e hardware quântico não testados.

---
## Notas da versão anterior 
# Reprodução parcial do Benchpress (Qiskit) + extensão com Ket — somente simuladores/CPU

Este projeto reproduz um recorte pequeno do artigo **Benchpress** (Nation et al., *Nature Computational Science* 5, 427–435, 2025,
DOI 10.1038/s43588-025-00792-y) com o **Qiskit** e o estende ao **Ket**, comparando tempo de compilação, portas de 2 qubits,
profundidade, total de portas e equivalência dos estados finais.
Tudo roda **localmente, em CPU**: sem GPU NVIDIA, sem cluster, sem credenciais IBM e sem hardware quântico.

## O que é reprodução e o que é novo
| | O quê | Origem |
|---|---|---|
| Reprodução | `test_multi_control_decompose` e `test_QV100_basis_change` com o Qiskit (harness original, Benchpress 1.0 + Qiskit 1.2.0) | Benchpress |
| Reprodução | Valor publicado de **7 349** portas CZ (n = 16) | Benchpress |
| Novo | Mesmos testes com Qiskit 2.6.2; varredura em n (4–16) e N (10–100) | este trabalho |
| Novo | Implementação em **Ket** (alvo de captura do circuito decomposto) e comparação Qiskit × Ket | este trabalho |
| Novo | Verificação de equivalência por vetor de estado (n ≤ 8; N ≤ 16) | este trabalho |

O Ket **não** foi avaliado no artigo original do Benchpress.

## Estrutura
```
run_experiments.py   # script ÚNICO de experimentos  -> results/raw_*.csv, equivalence_*.csv, environment_*.json
make_plots.py        # script ÚNICO de análise       -> figures/*.pdf|png, results/summary.csv, artigo/tabelas.tex
src/                 # circuits.py (circuitos), runners.py (métricas, Qiskit, Ket), ket_capture.py (alvo de captura do Ket)
tests/               # testes automatizados (pytest)
scripts/reproduce_benchpress_original.sh   # roda o harness ORIGINAL do Benchpress (tag 1.0/Qiskit 1.2.0 e ramo principal)
data/benchpress_qasm/  # circuitos QV do Benchpress (Apache-2.0; ver LICENSE_benchpress.txt)
results/             # dados brutos e processados dos experimentos já executados
figures/             # gráficos usados no artigo
artigo/              # artigo
vqe_legacy/          # código VQE anterior (Qiskit/CUDA-Q/Ket);
```

## Instalação
Python 3.10+ (testado com 3.12.3).
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Versões usadas nos resultados: Qiskit 2.6.2, ket-lang 0.10.5 (e Qiskit 1.2.0 em um segundo ambiente, criado pelo script abaixo).

## Executar
```bash
python -m pytest tests -q                     # testes
python run_experiments.py --quick             # teste rápido do ambiente 
python run_experiments.py --tag main          # experimento completo 
python make_plots.py                          # figuras, tabelas e summary.csv
```
Opções úteis de `run_experiments.py`: `--frameworks qiskit` (só Qiskit), `--parts mc,qv,equiv` (etapas), `--append`
(acrescenta aos CSV), `--repeats N`, `--tag ROTULO`.

**Qiskit 1.2.0 (versão do artigo)** — em um ambiente separado, com poucas repetições porque cada execução leva segundos:
```bash
python3 -m venv .venv_q12 && .venv_q12/bin/pip install "qiskit==1.2.0" numpy scipy
.venv_q12/bin/python run_experiments.py --frameworks qiskit --tag qiskit-1.2.0 --repeats 3 --parts mc
.venv_q12/bin/python run_experiments.py --frameworks qiskit --tag qiskit-1.2.0 --repeats 3 --parts qv --append
.venv_q12/bin/python run_experiments.py --frameworks qiskit --tag qiskit-1.2.0 --repeats 3 --parts equiv --append
```
**Harness original do Benchpress** (clona o repositório; precisa de internet):
```bash
./scripts/reproduce_benchpress_original.sh
```
Cada comando longo deve rodar em primeiro plano; em alguns ambientes, processos em segundo plano são encerrados ao fim da chamada.

## Como analisar os resultados
* `results/summary.csv`: mediana/IQR de tempo, portas CZ, profundidade 2Q, total de portas, qubits usados, por configuração.
* `results/raw_*.csv`: uma linha por repetição. `results/equivalence_*.csv`: fidelidade por caso.
* `artigo/tabelas.tex`: tabelas geradas pelo `make_plots.py`.

## Resultados obtidos (valores medidos neste ambiente; CPU Xeon 2,30 GHz, 1 núcleo lógico)
| Teste (n/N) | Ferramenta | Portas CZ | Prof. 2Q | Tempo mediano |
|---|---|---|---|---|
| Multi-controlada, n = 16 | Qiskit 1.2.0 (artigo: 7 349) | 7 349 | 6 231 | 2,53 s (3 rep.) |
| | Qiskit 2.6.2 | 1 389 | 598 | 7,7 ms |
| | Ket 0.10.5, sem auxiliares | 4 115 | 1 370 | 15 ms (decomposição) |
| | Ket 0.10.5, com auxiliares (2n qubits) | 631 | 255 | 0,97 ms (decomposição) |
| QV, N = 100 | Qiskit 1.2.0 / 2.6.2 / Ket | 15 000 (todos) | 300 (todos) | 6,5 s / 0,34 s / 0,44 s |

Equivalência: 84 comparações, maior desvio 1 − F ≈ 7·10⁻¹⁴ (erro numérico). Detalhes e ressalvas no artigo (seções VI e VII).

## Ressalvas importantes
* Os tempos **não medem o mesmo trabalho** nas duas ferramentas (tradução no Qiskit; decomposição + serialização JSON no Ket;
  chamadas de retorno em Python no modo nativo). Compare contagens de portas e profundidades com mais confiança que tempos.
* Os resultados do Ket dependem do número de qubits auxiliares disponíveis; o Qiskit, nesta tradução, não usa auxiliares.
* O Ket parece tratar de forma especial qubits ainda em |0⟩ (uma Toffoli sobre qubits novos gera circuito vazio; ver
  `tests/test_project.py::test_ket_known_zero_observation`). O circuito do Benchpress começa com X, então não é afetado.
* Apenas 2 dos 1 066 testes do Benchpress; sem topologias de dispositivo; sem execução em hardware quântico.

