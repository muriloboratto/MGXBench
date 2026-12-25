# Validação do autotuning global no SDumont

## Diagnóstico e implementação

O modo AUTO carregava calibrações por arquivo, ajustava um modelo por candidato e ranqueava as previsões por objetivo. Dois vetos de distribuição de entrada e dois vetos de memória efetiva impediam o ranking misto, mesmo depois da remoção do veto de saída na MOD01. A execução do candidato selecionado dependia de `--auto-validate`.

O ranking agora reúne configurações calibradas de comunicação, backend e memória. Os contratos de entrada, saída e memória efetiva aparecem nos metadados. Os desempates preservam as métricas do objetivo e usam a identidade da calibração e do candidato. As verificações de assinatura, alocação, geometria, evidência e protocolo de medição continuam aplicáveis. O Memory Preflight permanece em `off` por padrão.

Na CLI, o AUTO mede o vencedor da previsão dentro da alocação. `--predict-only` mantém a execução limitada à previsão, e `--offline-profile` usa a calibração arquivada sem hardware ativo. A previsão é arquivada antes do lançamento. Falhas ficam associadas ao vencedor predito, e o AUTO encerra a tentativa sem substituir o candidato.

## Reprodução com a calibração original

A comparação offline usou o arquivo existente na instalação do SDumont, com SHA-256 `48a04894a09c1e4bb5fa75346bd804cb32298a212bad0ca0894553ea50d62c79`. O código anterior (`774a6f3`) encerrou com código 2 por divergência de entrada. O código atual encerrou com código 0, ranqueou os sete candidatos calibrados, sem avaliações de preflight, e colocou SSS (`row-block A; root B`, `distributed`) em primeiro com 3,106365 s previstos. A ordem completa foi SSS, XXX, NNN, CCC, WWW, YYY e MMM. Essa comparação offline não executou o GEMM.

## Campanha em quatro GPUs

O job `11800020` calibrou três configurações em N = 8192 e 16384, aceitando as seis combinações de configuração e tamanho. O preflight estrito em N = 32768 liberou as três antes da medição. O binário e os dois arquivos de calibração foram congelados antes do teste-alvo.

O espaço nominal da campanha 1D em quatro GPUs tem 42 combinações, com sete estratégias de comunicação, dois backends e três modos de memória. A campanha calibrou três combinações e deixou 39 sem observações nesse ambiente. O ranking do job `11800024` admitiu os três candidatos calibrados, com zero exclusões e zero avaliações de preflight no AUTO. O teste separado com a calibração original rejeitou os sete candidatos PCIe na alocação SXM2 por diferenças de GPU, binário, software, runtime, visibilidade, posicionamento dos ranks e topologia.

| Posição predita | Estratégia | Backend / memória | Entrada / saída | Previsão (s) | Mediana medida (s) | Erro relativo absoluto |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | NNN | cuBLAS / explicit | A e B no rank raiz / replicada | 2,162324934 | 2,582219524 | 16,2610% |
| 2 | SSS | cuBLAS / explicit | A em blocos por linha, B no rank raiz / distribuída | 2,172823727 | 3,168716277 | 31,4289% |
| 3 | CCC | CUDA / managed | A e B no rank raiz / reunida no rank raiz | 40,176162107 | 44,825435851 | 10,3720% |

No teste offline com essas mesmas calibrações novas, a versão anterior descartou o arquivo cuBLAS inteiro por diferenças de entrada e retornou somente CCC. A versão atual avaliou os três candidatos antes de escolher NNN.

O comando obrigatório, sem `--auto-validate` e sem filtro de distribuição, executou NNN automaticamente. A validação FP64 passou nas cinco repetições, após dois aquecimentos externos, com mediana de 2,582219524 s. O erro absoluto foi 0,419894590 s (16,2610%). A política registrada foi `off`, com capacidade `NOT_EVALUATED`, e os resultados foram exportados em JSON e CSV.

O job `11800024` também mediu SSS separadamente com o mesmo protocolo. SSS passou nas cinco repetições FP64 e teve mediana de 3,168716277 s, com erro absoluto de 0,995892550 s (31,4289%). Nesse script, o launcher MPI consumiu a entrada padrão do laço que percorria os candidatos, de modo que CCC foi encaminhado para um job dedicado com entrada padrão fechada.

O job dedicado `11800030` atingiu o limite de 20 minutos da fila após dois aquecimentos e quatro repetições completas de CCC. As quatro foram recuperadas dos logs nativos com validação numérica e término normal de cada lançamento. A repetição interrompida foi descartada. O job `11800063` terminou com código `0:0` e forneceu a quinta amostra validada, de 44,862377989 s, após dois novos aquecimentos, no mesmo nó e com a mesma assinatura e binário. A mediana de CCC agrega as cinco amostras de duas alocações.

A previsão usada para selecionar o vencedor foi congelada às 11:50:17 UTC, antes da execução de NNN. O SHA-256 da previsão congelada é `2683c7340918b76bee7781db550033c4c56409bd43caa0cc4619ddc496375eab`. O relatório final do comando obrigatório está em `/scratch/treinamento/murilo.boratto2/MGXBench-global-auto.bekPb5Vo/target/MGXBench/results/auto_prediction_extrapolation_1d/autotuning_prediction.json`, com SHA-256 `4e659eb186c599e4cf3cf2c8d3f83e24d9438531609a1f86cbf642016b6d4e5c`.

NNN teve a menor mediana observada entre as três configurações, com diferença de 0% entre o tempo do vencedor predito e o menor tempo medido para esse conjunto. As medições são independentes da alocação de calibração e comparam a ordem dos tempos observados para os contratos testados. Os 240 artefatos dos quatro jobs foram conferidos por SHA-256. O consolidado `selection-verification.json` tem SHA-256 `4f8efffa76f8116bd6acce72fb25940d238b525db6556b8da7b22d71a74a12c9`.

## Validação automatizada

A suíte principal registrou 261 testes aprovados, dois pulados por ausência de arquivos históricos e seis subtestes aprovados. Os 11 testes focados do Studio passaram. A busca conjunta que antes falhava por mistura de entradas voltou a funcionar nas duas telas afetadas. A suíte completa do Studio registrou 68 aprovações, nove falhas e cinco erros, todos associados à ausência de arquivos de campanha no checkout.

## Arquivos

- CLI e ranking em `benchmark.py`, `autotuning/predictive.py` e `autotuning/resource_selection.py`.
- Relatórios do Studio em `dashboard/schemas/prediction.py`, `dashboard/services/prediction.py`, `dashboard/services/prediction_validation.py` e `dashboard/views/optimization.py`.
- Regressões em `tests/test_auto_preflight.py`, `tests/test_joint_prediction.py`, `tests/test_unified_prediction.py` e `dashboard/tests/test_prediction.py`.
- Documentação em `README.md`, `GUIDE.md`, `dashboard/docs/USER_GUIDE.md`, `MODEL_ENERGY_SCALABILITY.md`, `REPRODUCIBILITY_REPORT.md` e `SCIENTIFIC_METHODOLOGY.md`.
