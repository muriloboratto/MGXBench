# Relatório técnico da calibração topológica integrada

## Diagnóstico original

A revisão `53e22aa` reproduziu o erro do prompt, que exigia `--decomposition` e `--size` ao tentar executar o modo topológico. A aquisição existente em `autotuning/calibrate_topology.py` já reutilizava probes CUDA, MPI, NCCL e NVSHMEM e exportava coeficientes associados à assinatura de uma calibração GEMM. O consumidor lia esquemas 1 e 2. A CLI independente podia procurar arquivos automaticamente, mas precisava encontrar um modelo GEMM assinado e compatível. O modo `--offline-profile` permitia previsão com calibrações arquivadas e sem execução na infraestrutura ao vivo.

## Arquitetura e interface

`benchmark.py --topology-calibrate` aciona a descoberta e os microbenchmarks com a alocação e os executáveis de sondagem. A aquisição pode preceder a calibração de desempenho. As duas interfaces reutilizam `autotuning/calibrate_topology.py`. A validação de argumentos do modo GEMM permanece aplicada nas execuções convencionais. O comando integrado aceita `--topology-warmup`, `--topology-repeats`, `--topology-message-sizes` e `--topology-probe-dir` para configurar as medições. Os parâmetros `--ranks`, `--output`, `--launcher` e `--launcher-args` selecionam a alocação e a saída. [Fluxo, exemplos e referência da CLI](../../GUIDE.md#topology)

A descoberta mantém os tipos de evidência separados. As matrizes CUDA registram cópias medidas no nó em modos P2P e via host, com direção, tamanho e unidades. Os probes coletivos medem estratégias específicas e identificam a colocação dos ranks. A latência coletiva usa a mediana do menor payload e a largura de banda vem do inverso da inclinação ajustada sobre os demais payloads. As medidas ponto a ponto permanecem como caracterização da topologia. O custo preditivo utiliza apenas os coeficientes de coletivas compatíveis.

## Esquema JSON e predição

O esquema continua na versão inteira `2`. `hardware` registra o inventário e as medições por nó. `acquisition` guarda o protocolo, unidades, software e procedência. `allocations` preserva a forma legada indexada por assinatura GEMM e estratégia. Cada entrada de `hardware_profiles` associa `identity`, `decomposition` e `backends`, permitindo preparar os coeficientes antes do modelo GEMM. Os coeficientes incluem `latency_us`, `bandwidth_gb_s` em GB/s decimais e `source`. Para SUMMA, `summa_sequential` pode identificar a grade e os eixos comunicantes. Campos de inventário e posições de matrizes sem evidência usam `null` quando indisponíveis.

A identidade do perfil inclui características observáveis da GPU, geometria, comunicação, runtime e launcher. A compatibilidade usa características de topologia e colocação lógica. O hostname e o UUID permanecem no inventário para auditoria. Perfis incompatíveis recebem diagnóstico durante a seleção.

O modelo existente estima comunicação por $C=m\alpha+V/\beta$, onde $m$ é o número lógico de operações, $V$ o volume lógico em bytes, $\alpha$ a latência em segundos e $\beta$ a largura de banda em bytes por segundo. Em grades 2D com coeficientes por eixo, soma-se a contribuição dos eixos ativos. A regressão ajusta um intercepto e um termo cúbico não negativos aos resíduos $T_{\mathrm{GEMM}}-C$. A previsão soma ao ajuste o custo de comunicação no tamanho-alvo. Para um rank, o custo de comunicação é zero. Assim, a comunicação prevista é retirada antes do ajuste e reinserida uma vez no alvo.

## Arquivos e testes

O relatório técnico é o novo arquivo. A CLI e a aquisição mudaram em `benchmark.py` e `autotuning/calibrate_topology.py`. `autotuning/topology_cuda.cu` amplia as estatísticas do probe de pares. `autotuning/topology.py`, `autotuning/predictive.py` e `autotuning/evaluation.py` associam perfis às calibrações. O Studio usa a mesma seleção de evidências em `dashboard/components/advisor_topology.py` e expõe os perfis em `dashboard/views/optimization.py`. A documentação foi atualizada no README, no guia, na metodologia científica, no relatório de reprodução e no guia do Studio. Os testes adicionados ou atualizados ficam em `tests/test_topology.py` e `tests/test_joint_prediction.py`.

A suíte principal registrou **282 aprovados, 2 pulados e 6 subtestes aprovados** em 24,21 s. A seleção final de topologia passou em 24 testes, e a do dashboard em 11, com um teste de arquivo histórico ausente filtrado. Outra execução focalizada passou em 59 casos de topologia, predição, avaliação independente e UCX. Os casos de CLI e schema usaram sondas simuladas, incluindo uma, quatro e oito GPUs, um ou dois nós, escopos intra e inter-nó, diagnóstico de incompatibilidade e preservação de um arquivo de saída existente. A integração CLI com GEMM simulado exercitou predição, validação e feedback. Uma verificação local separada confirmou a exibição de ambos os formatos de métricas na tabela do Studio usando coeficientes sintéticos. O comando `python3 benchmark.py --help` lista o modo de topologia e suas opções. Esses testes verificam comportamento do software. As medições requerem a infraestrutura da campanha correspondente.

## Evidência experimental e retrocompatibilidade

O job SDumont `11800207` executou `benchmark.py --topology-calibrate --ranks 4 --output autotuning/models/topology-metrics.json` com quatro V100 em um nó. A repetição `11800209` completou com `0:0` em 38 s, com 11 s de compilação das sondas e 24,335 s de aquisição. O nó `sdumont8061` tinha quatro Tesla V100-SXM2-32GB e conectividade `NV2` em todos os pares. A execução usou cinco warmups e 20 repetições por tamanho, com 64 B, 256 KiB, 1 MiB, 4 MiB e 8 MiB. A verificação confirmou 180 casos de par, caminho, direção e tamanho com mínimo, máximo, média, mediana e desvio padrão. O perfil foi produzido sem modelo ou binário de GEMM. O probe opcional de `SSS` estava ausente. O escopo inter-nó ficou como não aplicável. O Slurm informou `(null)` como nome do cluster nos relatórios coletados. O código passou a usar o hostname nesse caso.

| Cópia entre pares | Latência unidirecional em 64 B (µs) | Largura de banda unidirecional em 8 MiB (GB/s) | Largura de banda bidirecional agregada em 8 MiB (GB/s) |
| --- | ---: | ---: | ---: |
| CUDA P2P | 8,496 | 46,488 | 91,722 |
| Via host | 15,333 | 6,285 | 12,534 |

Cada célula resume a mediana das medianas dos pares. A largura de banda bidirecional usa 8 MiB por direção. A tabela seguinte mostra os coeficientes do comunicador 1D ajustados às medições coletivas.

| Estratégia | Proxy de latência (µs) | Largura de banda efetiva (GB/s) |
| --- | ---: | ---: |
| MMM | 1,2665 | 2,33553 |
| CCC | 9,8380 | 14,53458 |
| NNN | 16,4075 | 74,74261 |

O SHA-256 do `topology-metrics.json` congelado é `b3ac9fa14ae4687c8d56a612d27b5116299c005376702411f4c35b7dab4cd831`. Os dez artefatos de resultado foram conferidos com SHA-256. A evidência da campanha está em `/scratch/treinamento/murilo.boratto2/MGXBench-topo2.P3LnR4IP/`, incluindo `discovery-final/MGXBench/results/job-11800209/discovery-verification.json`.

O replay offline aplicou o parser de afinidade às informações NVIDIA, PCI e MPI já registradas. Identificou as GPUs 0 e 1 no domínio NUMA 0, com CPUs 0–7, e GPUs 2 e 3 no domínio 1, com CPUs 24–31. Também recuperou os caminhos físicos GPU–NIC e a associação rank–PCI para `CCC` e `NNN`. O replay usou a aquisição congelada como fonte e manteve seu hash.

O job de confirmação `11800219` concluiu em 38 s com código `0:0` e produziu outro perfil sem modelo ou binários GEMM. O relatório registrou o hostname `sdumont8061` quando o nome de cluster estava ausente, os 180 casos medidos, a conectividade `NV2` e as afinidades GPU–NUMA e GPU–NIC. As GPUs 0 e 1 tinham caminho `PIX` para `NIC0` e as GPUs 2 e 3 para `NIC1`. A descoberta CUDA levou 0,114 s, as cópias entre pares 1,675 s e a coleta externa de inventário 0,866 s. A inspeção completa do nó levou 2,857 s e a aquisição incluindo coletivas levou 24,235 s. O JSON de confirmação tem SHA-256 `66c22f3ec8a2657133e8cece976af0b5aaccc97cdeb31e5f1282e3db44a59fad` e está em `discovery-confirm/MGXBench/results/job-11800219/`. A avaliação independente usa o perfil congelado de `11800209`.

O job `11800211` concluiu em 3 min 24 s com código `0:0`. A calibração GEMM levou 183 s e aceitou as oito combinações de `CCC` e `NNN` com N = 4096, 8192, 12288 e 16384. Usou cuBLAS FP64, memória `explicit`, um warmup e duas repetições. Os três modelos ranquearam os mesmos dois candidatos para N = 32768. A predição por topologia consumiu o perfil criado antes do treino. Os forecasts foram congelados às 15:42:50 UTC antes da execução-alvo em outra alocação.

Os hashes SHA-256 congelados da calibração GEMM e de `frozen-forecast.json` são `9d06af83748d3c83cf2695960716bc5fdd5aceececa9d4a0df15e7749dfa7a10` e `1d8d15e42f96214d1cf03563de535a28dd36a4e9898c753df50918e159593495`, respectivamente. O manifesto `training/MGXBench/results/job-11800211/frozen-forecast.sha256` também registra o hash do perfil topológico usado na predição.

| Preditor | NNN previsto (s) | CCC previsto (s) | Tempo da CLI de predição (s) | Avaliação do modelo (ms) |
| --- | ---: | ---: | ---: | ---: |
| Extrapolação | 2,343446 | 2,793042 | 0,4000 | 0,120 |
| Ridge (`ml`) | 2,090743 | 3,073015 | 0,3450 | 0,461 |
| Topologia | 2,384394 | 2,857034 | 0,3540 | 0,335 |

### Validação independente em N = 32768

O job `11800213` concluiu em 5 min 02 s com código `0:0`. Foram medidos os dois candidatos elegíveis no alvo, com o mesmo protocolo de aquecimento e repetição do treino e com preflight estrito separado das medições FP64. O AUTO por topologia selecionou e executou `NNN`, com mediana de **2,5882021365 s**. A execução fixa de `CCC` obteve **3,318026489 s**. O tempo de parede combinado das duas execuções foi de 293 s. A seleção já estava congelada antes da alocação de validação. Os contratos de saída diferem, e o ranking descreve qual estratégia atende mais rapidamente ao objetivo operacional da campanha.

| Preditor | Erro absoluto NNN (s) | Erro absoluto CCC (s) | APE NNN | APE CCC | MAPE | RMSE (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Extrapolação | 0,244756 | 0,524984 | 9,457% | 15,822% | 12,639% | 0,409582 |
| Ridge (`ml`) | 0,497459 | 0,245011 | 19,220% | 7,384% | 13,302% | 0,392107 |
| Topologia | 0,203809 | 0,460992 | 7,875% | 13,894% | 10,884% | 0,356407 |

Os três modelos colocaram `NNN` em primeiro e `CCC` em segundo, com correlação de Spearman de 1, acurácia top-1 e por pares de 100% e regret de seleção de 0%. A topologia obteve os menores MAPE e RMSE neste ensaio. O conjunto contém dois candidatos e um único tamanho-alvo em um nó V100. As três previsões coincidiram na decisão de seleção.

O resumo `target/MGXBench/results/job-11800213/score.json` tem SHA-256 `3136b7fa6fd70f3a140316ca258d463b1465a9529f0b3ba5ae9bdde5e223fe8f`. Foram conferidos 136 artefatos do treino e 51 artefatos da validação por SHA-256.

### Validação explícita e feedback

O job `11800216` executou `--auto-validate` em N = 32768 com dois warmups e cinco repetições. O vencedor `NNN` passou na validação FP64 com mediana de **2,595550587 s**. O relatório marca `matched_measurement_protocol=false` porque o treino usou um warmup e duas repetições. A avaliação independente acima usa exclusivamente as medições de `11800213` com protocolo compatível.

O mesmo job concluiu em 8 min 15 s com código `0:0`. Na etapa `--auto-validate --auto-feedback`, executada sobre uma cópia com um warmup e duas repetições, `NNN` obteve **2,5909454435 s** com protocolo compatível e feedback `SAVED`. O modelo original, o backup e o snapshot tiveram o mesmo SHA-256 `9d06af83748d3c83cf2695960716bc5fdd5aceececa9d4a0df15e7749dfa7a10`. Os SHA-256 da cópia atualizada e do arquivo separado com a observação são `8446d076a7b6307c067dc9f05c3652c38b8d05d57f13ec6250022e80278c766b` e `4e246b18fd045402bd3ea1e4da56c752c0aaf53a35fc590cec28be9d49923ed5`, respectivamente. O perfil topológico e o conjunto de treinamento utilizados para calcular o escore permaneceram registrados pelos hashes anteriores.

O laudo `compatibility/MGXBench/results/job-11800216/feedback-verification.json` tem SHA-256 `76b11ac0f4418366d9c60089a8d4382ad6d4a4f3ca5a2d8000971d0e08222773`. Foram conferidos 54 artefatos desse job por SHA-256.

O [relatório anterior do SDumont](SDUMONT_TOPOLOGY_VALIDATION.md) apresenta uma comparação histórica dos modelos e documenta o fluxo em que o probe recebe primeiro uma calibração GEMM. Seus resultados identificam os jobs, a topologia e o artefato avaliado. A aquisição integrada tem evidência própria no novo job.

As mudanças preservam a formulação preditiva, os critérios de validação numérica e o workload original. Os arquivos históricos de topologia dos esquemas 1 e 2 continuam no formato de origem. Para comparar modelos use o mesmo conjunto de candidatos e congele previsões antes de obter os tempos do alvo. Quando houver feedback, preserve o snapshot de treino anterior e use referências independentes para avaliar o modelo atualizado.

## Testes físicos pendentes

- Medir o fluxo integrado em múltiplos nós, com evidência da colocação do comunicador, e verificar a portabilidade em A100/JURECA e GH200/JUPITER.
- Medir UCX e GPUDirect RDMA em uma alocação que comprove os caminhos ativos e emita evidência própria dos transportes.
- Verificar o probe NVSHMEM opcional no modo integrado com `SSS`.

## Conformidade por prioridade

O percentual conta prioridades integralmente atendidas e verificadas, com peso igual. Uma prioridade parcial ou pendente recebe zero no numerador. Testes simulados verificam regras de software. As prioridades de validação experimental dependem de evidência em alocação real.

| Prioridade | Situação | Evidência e limite |
| --- | --- | --- |
| 01. Auditoria | Conforme | Diagnóstico identifica a CLI, a fonte dos coeficientes, os esquemas, a fórmula, a associação aos candidatos e o modo offline. |
| 02. CLI integrada | Conforme | Ajuda e testes exercitam a validação condicional, a saída em JSON e a preservação de arquivos existentes. |
| 03. Descoberta | Parcial | Há inventário de CPU, GPU, NUMA, rede, alocação e ferramentas presentes. A descoberta de todos os campos, versões e afinidades depende da infraestrutura. A cobertura completa de GPU–NIC, NVSwitch e GPUDirect RDMA não foi demonstrada. |
| 04. Microbenchmarks | Parcial | CUDA mede pares no nó. MPI, NCCL e NVSHMEM têm probes de coletivas com escopo explícito. Faltam medições físicas deste fluxo em múltiplos nós e ensaios dedicados de desempenho UCX e GPUDirect RDMA. |
| 05. Gerador JSON | Conforme | Geração e validação dos perfis do esquema 2, exportação com proveniência e leitura dos arquivos legados foram verificadas. |
| 06. Predição | Conforme | A integração simulada consome coeficientes compatíveis, confirma o efeito do custo de comunicação e mantém a seleção dos modelos anteriores. |
| 07. Fluxo completo | Conforme | Aquisição, treino, predição e validação passaram em quatro V100. O job `11800216` confirmou validação explícita, feedback em cópia e preservação do modelo e da observação. |
| 08. Compatibilidade | Conforme | Casos simulados cobrem hardware equivalente e recusa por diferenças de modelo, arquitetura, alocação, topologia, runtime e launcher. |
| 09. UCX | Parcial | A aquisição registra a descoberta UCX quando disponível. O preditor preserva evidências específicas por assinatura UCX. Falta caracterização experimental dos parâmetros UCX no novo fluxo. |
| 10. Diagnósticos | Conforme | Casos de software exercitam as categorias previstas para arquivos ausentes ou inválidos, insuficiência de recursos, incompatibilidade, métricas ausentes, caminhos não suportados e falhas de aquisição ou predição. O preditor explícito de topologia retorna diagnóstico quando faltam coeficientes. |
| 11. Saída no terminal | Conforme | A CLI em teste produz o relatório com identificação, escopo, situação das medições e caminho. Erros e caminhos omitidos recebem diagnósticos. |
| 12. Validação científica | Conforme | O job `11800213` mediu os dois candidatos em referência independente. O escore calculou erro absoluto, APE, MAPE, RMSE, ranking, Spearman, regret e os custos de aquisição, treinamento, predição e validação. |
| 13. Validação SDumont | Conforme | Os jobs `11800209`, `11800211` e `11800213` concluíram a aquisição integrada, o treino, o ranking e a validação independente em quatro V100. |
| 14. Portabilidade | Parcial | Os probes usam atributos descobertos e suas dependências configuráveis. Faltam execuções físicas em A100/JURECA e GH200/JUPITER. |
| 15. Regressão | Conforme | Os testes de software cobrem CLI, perfil e saída, geometrias de uma, quatro e oito GPUs, escopo, validação, feedback, UCX e preditores anteriores. |

**Conformidade integral verificada com a evidência acima** — 11 de 15 prioridades, ou **73,3%**. Quatro prioridades estão parciais.
