# Qiskit × Ket: versões, qubits auxiliares e compilação de circuitos multi-controlados

Projeto de pesquisa.

**Pergunta:** como a evolução das versões dos SDKs e a disponibilidade de qubits auxiliares influenciam a eficiência da compilação de circuitos multi-controlados?

- **RQ1:** evolução das versões do Qiskit;
- **RQ2:** efeito dos qubits auxiliares e compromisso entre portas e qubits;
- **RQ3:** comparação entre Qiskit recente e Ket.

O trabalho realiza uma reprodução parcial de dois testes do Benchpress (Nation et al., *Nature Computational Science*, v. 5, p. 427–435, 2025) e amplia a análise com experimentos no Ket. O Ket não foi avaliado no artigo original.

## Arquitetura

```text
run_matrix.py
    executor v2 (metadados, falhas registradas e varredura de auxiliares)
    -> results/v2/<run_id>/

cross_version_equivalence.py
    equivalência entre versões do Qiskit (circuitos QPY)

analyze_v2.py
    validação dos dados e geração das figuras A–H (figures/v2)
    e dos números utilizados no artigo (artigo/numeros.tex)

tables_v2.py
    geração das tabelas do artigo

reports/
    relatórios de auditoria, testes e JUnit

run_experiments.py, make_plots.py
    executor e análise da versão anterior

vqe_legacy/
    código VQE anterior (fora do escopo)
```

**Ferramentas e versões utilizadas:**

- Qiskit 1.2.0;
- Qiskit 2.6.3;
- Ket 0.10.5.

## Instalação

**Linux/macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (Python 3.12.10):**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

O Qiskit 1.2.0 precisa de um ambiente separado para evitar conflitos entre versões.

**Windows:**

```powershell
py -3.12 -m venv .venv_q12
.\.venv_q12\Scripts\python.exe -m pip install "qiskit==1.2.0" numpy scipy
```

**Linux/macOS:**

```bash
python3 -m venv .venv_q12
.venv_q12/bin/pip install "qiskit==1.2.0" numpy scipy
```

## Executar

**Testes automatizados:**

```bash
python -m pytest tests -q
```

**Execução rápida:**

```bash
python run_matrix.py --quick --label teste
```

**Execução completa com Qiskit 2.6.3 e Ket 0.10.5:**

```bash
python run_matrix.py --label qiskit-2.6.3_ket-0.10.5
```

A execução completa contempla circuitos multi-controlados, varredura de auxiliares, QV, QFT e equivalência.

**Execução com Qiskit 1.2.0:**

Windows:

```powershell
.\.venv_q12\Scripts\python.exe run_matrix.py --tools qiskit --repeats 3 --label qiskit-1.2.0
```

Linux/macOS:

```bash
.venv_q12/bin/python run_matrix.py --tools qiskit --repeats 3 --label qiskit-1.2.0
```

**Equivalência entre versões do Qiskit:**

```bash
python cross_version_equivalence.py results/v2/<run_1.2.0> results/v2/<run_2.6.3>
```

**Análise dos resultados:**

```bash
python analyze_v2.py
```

O script gera figuras A–H, tabelas e macros LaTeX, utilizando os identificadores de execução definidos em `results/v2/manifest.json`.

Cada chamada de `run_matrix.py` pode ser dividida em partes:

```bash
python run_matrix.py --parts mcb,mch,sweep,qv,qft,equiv --label teste
```

Para retomar uma execução:

```bash
python run_matrix.py --resume results/v2/<run_id>
```

Também é possível reproduzir uma execução a partir dos metadados:

```bash
python run_matrix.py --from-metadata results/v2/<run_id>/metadata.json
```

## Resultados

Cada execução é armazenada em `results/v2/<run_id>/`, contendo:

- `raw.csv`: métricas coletadas em cada repetição;
- `equivalence.csv`: resultados das verificações de equivalência;
- `metadata.json`: informações do ambiente, configurações e definições das métricas;
- `run.log`: registro da execução;
- `compiled/*.qpy`: circuitos compilados em formato QPY.

As principais métricas são:

- `t_build_s`: tempo de construção do circuito;
- `t_compile_s`: tempo de compilação;
- `t_sim_s`: tempo de simulação, disponível nas execuções de equivalência;
- `gates_2q`: quantidade de portas de dois qubits, considerando CZ e CNOT;
- `depth_2q`: profundidade de portas de dois qubits;
- `gates_total`: quantidade total de portas;
- `aux_reserved`: capacidade extra reservada para qubits auxiliares;
- `aux_used`: quantidade de qubits auxiliares efetivamente utilizada em portas;
- `qubits_total`: quantidade total de qubits do circuito.

As definições completas das métricas estão registradas no campo `definicoes` de `metadata.json`.

## Limitações

- A análise do efeito dos qubits auxiliares concentra-se em circuitos multi-controlados. Portanto, os resultados não podem ser generalizados para todas as classes de circuitos quânticos.
- Os tempos de compilação do Qiskit e do Ket não representam exatamente o mesmo trabalho interno e não devem ser interpretados como uma comparação direta de desempenho equivalente.
- Os experimentos v2 foram executados em CPU, utilizando um núcleo lógico e entre três e sete repetições, conforme a configuração.
- As estratégias `MCXVChain` e `MCXRecursive` são obsoletas nas versões recentes do Qiskit, a partir da série 2.1, com remoção prevista para a versão 3.0.
- O Ket descarta rotações desprezíveis na QFT, produzindo uma representação aproximada do circuito.
- A verificação de equivalência foi limitada a circuitos multi-controlados com até oito qubits e circuitos QV/QFT com até 16 qubits.
- A matriz v2 foi executada no Windows 11, com Python 3.12.10. Linux e macOS não foram avaliados nessa matriz.
- Não foram utilizados GPU, cluster computacional, credenciais IBM Quantum ou hardware quântico real.

## Reprodução e reprodutibilidade

O projeto distingue a reprodução parcial dos testes do Benchpress das extensões experimentais implementadas neste trabalho.

A reprodução utiliza o Qiskit 1.2.0 como referência. A matriz experimental v2 amplia a investigação com o Qiskit 2.6.3 e o Ket 0.10.5, incluindo circuitos multi-controlados, varreduras de qubits auxiliares, QV, QFT e verificações de equivalência.

Os dados brutos, metadados, registros de execução, testes automatizados e scripts de análise são mantidos no projeto para permitir a inspeção e a repetição dos experimentos.

**Referência principal:**

Nation et al. *Benchpress: benchmarking quantum software frameworks*. Nature Computational Science, v. 5, p. 427–435, 2025. DOI: [10.1038/s43588-025-00792-y](https://doi.org/10.1038/s43588-025-00792-y).