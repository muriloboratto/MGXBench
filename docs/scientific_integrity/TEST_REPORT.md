# Relatório de testes

## Ambiente local e linha de base

macOS ARM64, Python 3.10 em venv isolado com dependências declaradas. MPI MPICH 4.3.0, CMake instalado e CUDA/nvcc ausente. A configuração CUDA local ficou bloqueada (log `local_cmake.log`). A execução inicial com Python padrão não continha pytest. Após instalação das dependências em venv, a suíte de referência apresentou 247 aprovados, 11 falhas e 6 subtestes aprovados (`initial_pytest_venv.log`).

## Regressão após correções

`python -m pytest -q tests/ dashboard/tests/` apresentou 279 aprovados, 6 falhas e 6 subtestes aprovados em 143,05 s (`final_pytest.log`). As seis falhas correspondem integralmente ao arquivo `slurm/sdumont/plan_campaign.py`, removido antes do trabalho. A remoção preexistente foi preservada e os testes não foram desativados para ocultar as falhas. As cinco falhas anteriores relativas à proveniência, JURECA e Advisor foram corrigidas. O resultado completo desta suíte foi obtido enquanto as últimas extensões independentes estavam sendo finalizadas. Os testes adicionais são registrados abaixo.

- Proveniência e analytics: 24 testes aprovados, incluindo verificação de todos os hashes originais, artefatos, classificação sintética explícita e comparabilidade (log `provenance_tests.log`).
- Contrato, validação numérica, launcher e diagnósticos: 31 testes aprovados em execução focalizada. Teste independente C++ aprovado, incluindo permutações, painel stale, perda, NaN e Inf.
- MPI large count: quatro combinações MPI-4 e fallback, ranks 1/4, aprovadas por MPICH usando `FI_PROVIDER=tcp mpirun -launcher fork -iface lo0`. A tentativa sem configuração explícita de loopback imprimiu sucesso e ficou bloqueada na finalização. Veja `COMPUTATIONAL_CORRECTIONS.md` e `local_mpi.log`.
- Extração do pacote fonte em diretório limpo, verificação do manifesto, `benchmark.py --help`, `advisor.py --help`, testes de topologia, preflight e empacotamento: 14 aprovados e 3 subtestes aprovados. A reprodução completa de arquivos históricos depende da seleção de evidências apropriada.
- Validação GPU: compilação ocorreu no SDumont, evidências e accounting no `SDUMONT_VALIDATION_REPORT.md`.
- Modelos, energia e escalabilidade, execução focalizada final: 61 testes aprovados, 6 subtestes aprovados, 2 testes selecionados fora da execução focalizada. Veja `MODEL_ENERGY_SCALABILITY.md`.

### Rodada final e integração Advisor

Após o último filtro de contratos científicos, uma execução intermediária (`final_pytest_complete.log`) revelou uma regressão no Advisor, que agrupava as duas decomposições sob `auto` e recusava calibragens JURECA de contratos de entrada distintos. A correção enumera explicitamente os contratos de entrada e saída, memória, backend e contexto da plataforma para recomendações comparáveis. A regressão focalizada do Advisor, fingerprints e visualizações teve 26 aprovações (`advisor_final_regression.log`). A execução completa subsequente (`final_pytest_verified.log`) obteve **280 aprovados, 6 falhas preexistentes e 6 subtestes aprovados** em 151,93 s. Nenhuma falha nova nesta execução.

O CTest executado no SDumont com CMake/CTest 4.3.1 após fallback de uma incompatibilidade libssl no módulo antigo aprovou os cinco testes disponíveis (job 11797520): MPI large count configured e legacy em um e quatro ranks, e referência numérica C++.

A regressão focalizada após a inclusão dos arquivos de snapshots e testes de interpretação das características medidas obteve oito testes aprovados (`final_integrity_regression.log`). O consolidator das novas campanhas passou no teste de conservação dos samples e exclusão de valores declarados sintéticos, com intercâmbio CSV/JSON/Excel.

A execução de MPI local foi repetida e registrada em `local_mpi_verified.log`: quatro combinações concluídas com código 0. Na extração limpa final do Source Package, 34 testes e três subtestes passaram. Na extração limpa do Reproducibility Package foram reproduzidas exatamente as métricas agregadas dos 15 resumos modelo/split da avaliação JURECA e as sete referências independentes. O teste do empacotamento exige a presença e o hash de todos os 1.812 arquivos do novo manifesto de campanha. Os testes focalizados de empacotamento e consolidação terminaram com três aprovações.

No ambiente Python 3.11.7 do SDumont, as dependências pytest, pandas, numpy, pydantic, streamlit, plotly e openpyxl estavam disponíveis. A execução remota da seleção CPU (`test_scientific_protocol.py`, `test_independent_evaluation.py`, `test_energy_integration.py`) aprovou 22 testes em 5,01 s. A suíte completa com o acervo histórico foi executada localmente; o checkout remoto isolado de execução contém o snapshot fonte e não depende da instalação estável nem de dados históricos. Arquivo `sdumont_python_cpu_tests.log`.
