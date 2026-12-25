# Validação do padrão de Memory Preflight no SDumont

## Diagnóstico e implementação

A CLI de benchmark substituía a política omitida por `auto`. No autotuning, a triagem preditiva consultava os limites da alocação e estimava a demanda mesmo em modo `off`. O gerador de jobs do Studio também escolhia `auto` quando recebia apenas um limite de RAM.

A CLI de benchmark e os subcomandos de calibração e predição usam a mesma definição de `--memory-preflight`, com padrão `off`. Nesse modo, o benchmark usa o bypass já suportado pelo executável nativo e o autotuning segue diretamente para o modelo de desempenho após os demais filtros técnicos. Os relatórios registram a política, o indicador de ativação e o estado `NOT_EVALUATED` quando a avaliação foi omitida. As opções de orçamento e margem ficam disponíveis para os modos ativos. `--preflight-only` exige `auto`, `strict` ou `warn`.

## Experimento

O job `11800001` usou quatro GPUs no nó `sdumont8061`, 160 GiB de RAM de host, decomposição 1D, N = 32768, FP64 e extrapolação. A calibração assinada e o binário verificados no job `11799993` foram aceitos sem divergência de assinatura. A calibração contém MMM e NNN, com amostras em N = 1024 e 2048. No job anterior, omitir a política avaliou os dois candidatos em modo `auto`. [Validação anterior do ranking](SDUMONT_UNIFIED_AUTOTUNING_VALIDATION.md)

Os comandos da seção 7 de `prompt-preflight.md` produziram a mesma ordem, as mesmas previsões, dois candidatos elegíveis, zero avaliações e zero rejeições por preflight. Os dois relatórios marcaram a capacidade como `NOT_EVALUATED`.

| Posição | Estratégia | Saída de C | Tempo previsto (s) |
| --- | --- | --- | --- |
| 1 | NNN | `replicated` | 0,040173867 |
| 2 | MMM | `root` | 16,386756969 |

Os modos `auto`, `strict` e `warn` avaliaram dois candidatos cada um. Com `--preflight-only`, todos emitiram a decisão nativa `proceed` para NNN, com classificação `NEAR_CAPACITY`. A política `strict` confirmou a viabilidade antes das duas medições com `off`.

| Execução | Política efetiva | Repetições FP64 validadas | Mediana (s) | Avaliações nativas |
| --- | --- | --- | --- | --- |
| Parâmetro omitido | `off` | 5 de 5 | 2,604700432 | 0 |
| `--memory-preflight off` | `off` | 5 de 5 | 2,592296651 | 0 |

O Slurm registrou `COMPLETED`, código `0:0`, em 11 min 54 s. Os dois benchmarks mediram NNN com o mesmo protocolo, incluindo dois aquecimentos externos, e exportaram JSON e CSV. A comparação verificou a equivalência da política e do ranking.

Os artefatos estão em `/scratch/treinamento/murilo.boratto2/MGXBench-default-preflight.3fLoUW9I/MGXBench/results/`. O arquivo `job-11800001/verification.json` consolida a comparação, com SHA-256 `0d542090d24d6f9f56a8d13edfd4c59c4b3c0ea5cd98a99bd299b0f077b5226e`. O manifesto `SHA256SUMS` lista 89 arquivos.

O job usou o snapshot enviado antes da extração do helper para a triagem desligada. O benchmark medido e a definição da CLI eram idênticos aos arquivos finais. Uma repetição offline com a mesma calibração comparou os relatórios do snapshot e do código final para omissão e as quatro políticas, com resultados iguais após desconsiderar caminhos de arquivo e tempos internos do próprio autotuner.

## Cobertura automatizada e escopo

A suíte principal teve 257 testes aprovados, dois pulados por falta de arquivos históricos e seis subtestes aprovados. Os cenários de falta de memória foram simulados. Os testes verificam as políticas na CLI, o bypass nativo, o uso de calibrações históricas e a preservação dos erros de alocação. Quatro testes focados do Studio passaram. A suíte completa do Studio teve 65 aprovações, 11 falhas e cinco erros, os mesmos resultados da versão imediatamente anterior a esta mudança.

O GEMM, a precisão FP64, os protocolos de medição e os modelos preditivos permanecem iguais. A diferença científica está no conjunto avaliado. Com `off`, uma previsão de desempenho pode incluir uma configuração cuja viabilidade de memória ainda é desconhecida.

- CLI e motor preditivo em `benchmark.py`, `autotuning/memory.py`, `autotuning/memory_constraints.py` e `autotuning/predictive.py`.
- Integrações em `dashboard/schemas/prediction.py`, `dashboard/services/slurm.py`, `dashboard/views/optimization.py` e `application_advisor/engine.py`. O Advisor continua solicitando `auto` explicitamente para seu planejamento de viabilidade.
- Testes em `tests/test_auto_preflight.py`, `tests/test_configuration_layout.py`, `tests/test_joint_prediction.py`, `tests/test_predictive_memory.py`, `tests/test_runtime_diagnostics.py`, `tests/test_speedup.py`, `tests/test_ucx_benchmark.py`, `tests/test_unified_prediction.py`, `tests/test_workflow.py`, `dashboard/tests/test_execution.py` e `dashboard/tests/test_prediction.py`.
- Documentação em `README.md`, `GUIDE.md`, `dashboard/docs/USER_GUIDE.md`, `MODEL_ENERGY_SCALABILITY.md`, `REPRODUCIBILITY_REPORT.md` e `SCIENTIFIC_METHODOLOGY.md`.
