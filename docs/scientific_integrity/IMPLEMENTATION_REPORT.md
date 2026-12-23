# Relatório de implementação

Base Git `b4c7fb38c1b924943a572a20538e9a9a4daa7c00`, branch `fix/scientific-integrity-and-validation`. A árvore inicial continha mudanças extensas rastreadas e não rastreadas. Consulte `initial_git_status.txt`. Nenhum commit, push ou merge foi realizado durante esta auditoria. Os snapshots enviados ao SDumont possuem manifesto de conteúdo e hashes dos binários.

| Correção | Implementação principal |
|---|---|
| NC01/NC02/NC03/NC11 | `configuration/provenance.py`, `tools/audit_provenance.py`, `dashboard/services/results.py`, `dashboard/views/analytics.py`, `tests/test_scientific_provenance.py`, ajustes aos testes de analytics e advisor. Registro CSV/JSON/XLSX externo à planilha histórica. |
| NC04 | `configuration/protocol.py`, `benchmark.py`, `autotuning/predictive.py`, `configuration/plot_benchmark.py`, dashboard analytics/prediction, testes de protocolo. Classificação do contrato e seleção condicionada. |
| NC05 | `common/numerical_validation.hpp`, executáveis 1D/2D, parsing de resultados e métricas do benchmark, testes CPU C++ de referência e integração Python. |
| NC13 | `1D-row-block/mmb.cu`, `2D-block-matrix/mmb.cu`, kernels CUDA e mecanismos comuns de diagnóstico. `CMakeLists.txt` admite ausência da fonte de teste preexistente. |
| NC10 | `tools/package_source.py`, `tests/test_scientific_package.py`. Modos source e reproducibility com manifesto, paths necessários e opcionais. |
| NC06/NC08/NC07 | `autotuning/evaluation.py`, `autotuning/predictive.py`, `autotuning/energy.py`, telemetria de configuração, ferramentas de preflight e planejamento e testes associados. |
| NC09 | `application_advisor/workloads.py`, `application_advisor/engine.py`, `application_advisor/evidence.py`, `dashboard/views/application_advisor.py`, regressões de caracterização e predição. |
| Validação SDumont | `slurm/sdumont/scientific_integrity_build.sh`, `slurm/sdumont/scientific_integrity_job.sh`, `tools/consolidate_integrity_campaign.py`. Logs, scripts efetivamente enviados, metadados, accounting e checksums por campanha. |
| NC12 | `README.md`, `GUIDE.md`, `dashboard/README.md`, `dashboard/docs/APPLICATION_ADVISOR_VALIDATION.md`, e o conjunto desta documentação. |

A distribuição resultante é metadado científico e filtro de análise. Os novos modos de validação utilizam inputs identificados e verificação de todos os elementos, com tolerância dependente de N e do FP64. Veja [correções computacionais](COMPUTATIONAL_CORRECTIONS.md). A validação constante histórica permanece disponível e a tolerância da validação não constante é um contrato explícito. As verificações de erro acrescentam diagnóstico a chamadas relevantes sem adicionar barreiras de comunicação ao protocolo medido.

A fonte opcional `2D-block-matrix/tests/test_gemm.cu` e o planejador `slurm/sdumont/plan_campaign.py` estavam removidos no checkout original. A fonte de teste ausente está reportada pelo CMake. As regressões que referenciam o planejador removido continuam identificadas no relatório de testes.

Ajuste de integração final no Advisor: o filtro de contratos de entrada inviabilizou uma solicitação AUTO que misturava 1D SSS e SUMMA. A interface agora enumera os contratos de entrada e saída da aplicação em solicitações concretas e agrupa apenas candidatos comparáveis. As recomendações de diferentes classes de memória e de backend são identificadas no contexto do resultado. Uma declaração de feature medida no descritor sem auditoria independente é `UNVERIFIED`. O primeiro teste que revelou a regressão e a execução final constam do relatório local.
