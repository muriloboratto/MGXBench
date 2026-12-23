# Parecer técnico-científico final — MGXBench

Base `b4c7fb38c1b924943a572a20538e9a9a4daa7c00`, branch `fix/scientific-integrity-and-validation`. A auditoria foi executada sobre o checkout existente, incluindo alterações preexistentes. Resultados originais permanecem integralmente preservados. A árvore de experimentos foi inventariada por SHA-256 antes das intervenções. Os novos resultados e artefatos derivados foram escritos em `experiments/scientific_integrity_validation/`, com separação de campanhas e identificação de código/ambiente.

## Resumo executivo

A auditoria de 672 linhas das três planilhas correlacionou 219 linhas SDumont à execução original, preservando 453 valores sem evidência correspondente (224 JUPITER, 224 JURECA, 5 SDumont). A classificação de proveniência, a resolução de evidências e filtros de comparabilidade foram corrigidos. A coerência aritmética de um resultado não implica sua origem experimental. A ausência de evidência não permite classificá-lo como sintético.

No SDumont, a campanha funcional principal de 56 configurações nas duas decomposições e sete estratégias, com um e quatro ranks, cuBLAS FP64 e memória explícita, foi integralmente aprovada. A expansão para 4096/8192 em quatro GPUs produziu 27 medições válidas e uma recusa de preflight por reserva do heap NVSHMEM, adequadamente diagnosticada. Na etapa final, 28 configurações index/seeded e 28 configurações managed/unified foram aprovadas, assim como a repetição separada de WWW com heap de 3 GiB. O total é **140 configurações medidas e numericamente validadas**, uma configuração recusada por preflight e uma medição de energia GPU em protocolo de telemetria próprio.

A avaliação prospectiva do autotuning, congelada antes de uma alocação independente N4096, comprovou a seleção do melhor observado nos dois grupos comparáveis e MAPE de 24,35% para power-law/AUTO. A inclusão do custo de calibração resultou em economia negativa para um único alvo, explicitamente registrada. As outras formulações têm métricas de replay e/ou indicação de indisponibilidade conforme sua cobertura e dados de treinamento.

## Situação final das NCs

Oito NCs têm validação objetiva (NC04, NC05, NC06, NC08, NC09, NC10, NC11, NC12), uma foi corrigida com cobertura experimental de falhas injetadas pendente (NC13), e quatro exigem evidência externa (NC01, NC02, NC03, NC07). A classificação detalhada e os critérios usados constam da matriz de não conformidades. A última suíte Python completa teve 280 aprovações, seis subtestes aprovados e seis falhas preexistentes por fonte de planejamento ausente. O novo teste de consolidação, posterior à última suíte completa, também foi aprovado. CTest no SDumont aprovou cinco testes e os quatro ensaios MPI large count locais terminaram com código zero.

Os 10.198 hashes originais foram conferidos novamente sem nenhuma divergência. A energia medida por potência amostrada foi 20.139,01 J para quatro GPUs durante 63,968223 s na janela MPI de 64 multiplicações do job 11797520. A maior vazão registrada na nova campanha foi 27,789 TFLOP/s na execução 1D SSS N8192 com quatro GPUs.

## Prontidão científica para SCALE Challenge 2027

A base atual sustenta uma demonstração controlada da execução FP64 distribuída, dos contratos científicos, da classificação de evidências e do pipeline de seleção com validação independente. A prontidão para alegações quantitativas amplas sobre desempenho histórico JUPITER/JURECA e escalabilidade até N65536/64 GPUs depende de evidências originais e campanhas específicas. A demonstração deve manter o suporte GEMM executável separado das caracterizações analíticas de Stencil, FFT e RTM. A energia de GPU estimada deve exibir suas hipóteses e o escopo da medição.

## Pendências e recomendações

- JUPITER: recuperar os artefatos da alocação/campanha original, sobretudo N32768, 16 GPUs, 2D XXX, e validar metadados e amostras. O plano N65536 contém 70 linhas teóricas e nenhuma execução. Submeter campanha posterior somente após avaliação de capacidade, quota e autorização. A plataforma informa manutenção e bloqueio de acessos no momento da auditoria.
- JURECA: recuperar o consolidado original e mapear as 224 linhas aos exatos jobs, estatísticas e condições. Preservar calibrações e ground truth existentes como dados distintos. A plataforma informa manutenção e bloqueio de acessos.
- SDumont: recuperar os resultados originais dos cinco casos de N32768 não corroborados, sem substituir os tempos históricos pela campanha nova. Executar testes de falhas CUDA/NCCL/NVSHMEM injetadas em alocação apropriada antes de afirmar cobertura de todo o runtime.
- Aplicações não GEMM: obter implementações específicas de stencil/FFT/RTM e medições independentes antes de atribuir validação experimental a essas recomendações.
- A suíte Python tem seis falhas anteriores relacionadas a um planejador removido pelo pesquisador. A revisão preservou a alteração original.

## Índice de entregáveis

- [Auditoria inicial](INITIAL_AUDIT.md), [relatório de NCs](NON_CONFORMITY_REPORT.md), [metodologia](SCIENTIFIC_METHODOLOGY.md), [proveniência](EXPERIMENTAL_PROVENANCE.md).
- [Implementação](IMPLEMENTATION_REPORT.md), [testes](TEST_REPORT.md), [SDumont](SDUMONT_VALIDATION_REPORT.md), [reprodução e distribuição](REPRODUCIBILITY_REPORT.md).
- [Correções computacionais](COMPUTATIONAL_CORRECTIONS.md) e [modelos, energia e escalabilidade](MODEL_ENERGY_SCALABILITY.md).

Os pacotes de distribuição estão em `dist/scientific_integrity/`. A planilha nova consolidada e os registros CSV/JSON estão em `experiments/scientific_integrity_validation/SDUMONT-V100/functional-20261223/consolidated/`. Os snapshots de código executado permanecem arquivados individualmente. Os resultados de energia da janela MPI de 64 loops possuem planilha própria dentro do consolidado.

A extração limpa do pacote fonte aprovou 34 testes e três subtestes. O pacote de reprodução recompôs as métricas dos 15 resumos de avaliação JURECA com sete referências independentes. Todos os artefatos novos foram conferidos pelo manifesto da campanha. A evidência original e os snapshots com as respectivas condições de execução estão disponíveis para auditoria posterior.

Também foram aprovados 22 testes Python CPU focados no ambiente SDumont (contrato científico, avaliação independente e integração de energia).
