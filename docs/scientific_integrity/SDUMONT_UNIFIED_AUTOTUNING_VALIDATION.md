# Validação do ranking preditivo no SDumont

## Diagnóstico

`benchmark.py` encaminha o modo AUTO para `autotuning/predictive.py`. O carregador aceita calibrações históricas e assinadas conforme o ambiente. `rank_models` aplica as restrições da solicitação e o preflight de memória. `select_predictions` estima o tempo dos candidatos elegíveis, e `autotuning/resource_selection.py` aplica o objetivo escolhido. `auto` exporta o ranking e, com `--auto-validate`, mede o vencedor.

Antes da mudança, `select_predictions` bloqueava saídas diferentes dentro de uma calibração. `rank_models` também bloqueava o ranking final misto e filtrava implicitamente por saída distribuída com decomposição AUTO. A mudança removeu esses três pontos e manteve `--output-distribution` como filtro explícito. O relatório registra a saída de cada candidato. O speedup preditivo contra MPI continua exigindo uma referência de mesmo contrato de saída.

## Execução de 25 de dezembro de 2026

Ambos os jobs usaram um nó com quatro GPUs, decomposição 1D, FP64 e alvo N = 32768. A CLI fez a previsão por extrapolação sem filtro de saída e repetiu a seleção com `--auto-validate` para medir o vencedor. A calibração produzida na alocação usou N = 1024 e 2048, cuBLAS, memória explícita e duas estratégias, MMM e NNN. Foram aceitas as quatro combinações de estratégia e tamanho.

O job `11799988` rejeitou a calibração histórica porque o modelo de GPU, a visibilidade dos dispositivos, o posicionamento dos ranks e a topologia divergiam da assinatura armazenada. Após calibrar na alocação, o preflight excluiu MMM no alvo porque a reserva de memória de host era de 64 GiB para um mínimo estimado de 128 GiB. A validação numérica de NNN passou, com mediana de 2,592604799 s. O Slurm marcou o job como `FAILED` por causa da asserção do script que exigia um ranking misto.

Na comparação offline, com a calibração nova e orçamento de 160 GiB, a revisão anterior (`676afef`) encerrou com código 2 por detectar saídas diferentes. A versão atual encerrou com código 0 e ordenou NNN (`replicated`) e MMM (`root`) no mesmo ranking.

O job `11799993` reservou 160 GiB de memória de host no mesmo nó e aceitou o modelo assinado do primeiro job. O comando do RF06 produziu duas previsões positivas e finitas, em ordem crescente de tempo. O preflight preditivo admitiu ambos os candidatos, com capacidade HBM livre marcada como desconhecida até a verificação nativa.

| Posição | Estratégia | Saída de C | Tempo previsto (s) |
| --- | --- | --- | --- |
| 1 | NNN | `replicated` | 0,040173867 |
| 2 | MMM | `root` | 16,386756969 |

O Slurm registrou `COMPLETED`, código `0:0`, em 5 min 45 s, com quatro Tesla V100-SXM2-32GB no nó `sdumont8046`. O preflight nativo liberou os dois aquecimentos e as cinco repetições do vencedor. NNN passou na validação numérica FP64 e obteve mediana de 2,593273329 s. O benchmark exportou `replicated` em JSON e CSV.

O alvo foi 16 vezes maior que o maior tamanho calibrado. Para NNN, o erro relativo absoluto da previsão foi 98,45%. A medição valida a execução do vencedor preditivo. Apenas NNN foi medido no tamanho alvo, portanto a ordem de desempenho medido entre os dois candidatos permanece indeterminada.

Os resultados remotos estão em `/scratch/treinamento/murilo.boratto2/MGXBench-output-ranking-mixed.KaQnNUS4/MGXBench/results/`. Foram verificados os 29 arquivos listados em `SHA256SUMS`. O ranking está em `auto_prediction_extrapolation_1d/autotuning_prediction.json`, com SHA-256 `3258765e34b128ba069db7ee754971e11dc9ae03e54b42c1abe9344922a645b9`. O extrato da validação está em `job-11799993/verified-results.json`.

## Regressões automatizadas e escopo

A suíte principal registrou 246 aprovações, dois testes pulados por falta de arquivos históricos e seis subtestes aprovados. Os dois testes focados do Studio também passaram. A comparação da suíte completa do Studio com a revisão anterior mostrou nove falhas e cinco erros preexistentes associados a arquivos de campanha ausentes, além de duas falhas de integração na busca conjunta. Nessas duas buscas, a remoção do filtro implícito de saída expõe o veto independente de distribuição de entrada.

A estratégia 1D `SSS` usa a saída `distributed` e um contrato de entrada diferente de MMM e NNN. A verificação de entrada preservada nesta mudança impede que as três entrem juntas no ranking. Os testes automatizados cobrem `distributed` em calibrações separadas de 1D e 2D.
