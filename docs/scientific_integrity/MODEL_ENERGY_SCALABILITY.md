# NC04, NC06, NC08 e NC07: comparabilidade, avaliação e viabilidade

## NC04 — Unified Predictive Autotuning Candidate Space

O autotuner usa `configuration.protocol.output_placement` para registrar onde C termina. `select_predictions` e `rank_models` aceitam distribuições de saída diferentes, e `--output-distribution` pode restringir a seleção a uma distribuição específica. Se os contratos de entrada ou de memória efetiva ou os protocolos de medição divergirem, restrinja as estratégias, os modos de memória ou os arquivos de calibração aos que compartilham esses contratos. Os modos de memória explicitamente alocados no dispositivo e os heaps simétricos residentes no dispositivo partilham o contrato `device-resident-allocation`. Modos managed e unified, inclusive a indicação de oversubscription potencial, têm contratos próprios. Os relatórios registram a distribuição de saída, o modo de memória efetivo e seu contrato. Comparações Pareto medidas no dashboard usam coortes por distribuição, modo de memória efetivo, decomposição, backend e protocolo. O usuário seleciona uma coorte no gráfico.

## NC06 — avaliação independente

`autotuning.evaluation` implementa três estágios reproduzíveis:

- `calibrate-reports`: opcional, assina o contexto observado nos relatórios selecionados de uma alocação, sem alegar obtenção de fingerprint nativo. Confere a cobertura dos tamanhos, mesmo binário, mesmo protocolo, origem e configuração, e recusa duplicatas.
- `freeze`: valida SHA-256 e valores de calibração confrontando os relatórios brutos, exclui o tamanho-alvo antes de ler sua resposta, congela a calibração e os parâmetros do modelo, gera predições e resultados de rolling-origin e interpolação leave-one-size-out. AUTO seleciona o modelo usando apenas folds internos de treinamento. A avaliação não altera os modelos nem habilita feedback. O JSON identifica cada grupo de comparabilidade, previsões, candidatos excluídos e hashes de fonte. Um arquivo tar histórico pode ser lido diretamente sem extração. A identidade SLURM é recuperada de `allocation.json` adjacente somente quando o relatório não possui identidade própria.
- `score`: usa o snapshot e somente resultados brutos independentemente alocados, excluindo hashes ou alocações previamente utilizados para calibração ou intervalo. Verifica validação numérica, tempos individuais, mediana, configuração, binário, topologia, GPU, driver, runtime, bibliotecas, região cronometrada, entradas/saídas e modo de memória. Compara grupos homogêneos. O melhor observado é explicitamente identificado, incluindo cobertura incompleta. Métricas MAE, RMSE, MAPE, mediana APE, MPE (sinal predito menos medido), Top-1, Top-3, regret em porcentagem e custos estão no JSON. Erros agregados são descritivos e incluem quantidade de pares. Modelos sem evidência ou pontos suficientes ficam com métricas indisponíveis. As métricas de custo separam observações de calibração, busca, validação e varredura no alvo. A duração de lançamentos cronometrados não contém warmups, preparação, espera do SLURM ou execuções que falharam. Consequentemente o custo total experimental completo permanece indisponível sem accounting adicional.

O caminho `auto --auto-validate` registra um snapshot de previsão datado e sua referência SHA-256 antes de executar o candidato. `adaptive_feedback_requested` identifica o protocolo adaptativo separadamente. A validação prospectiva usa novos relatórios com alocação independente. Os ensaios retrospectivos abaixo não são novas medições nem atestam registro da predição originalmente anterior à execução do alvo.

### Replay JURECA

Campanha histórica `mgxbench-jureca-20261213.1mz1hIXF`, calibração 1D/4 GPUs, alocação 16005378 e ground truth N32768, alocação 16005384. 42 amostras de calibração e 7 candidatos de referência verificados contra relatórios originais. As quatro estratégias com saída root e memória explícita (MMM, YYY, CCC, XXX) constituem o grupo de seleção. WWW usa memória efetiva simétrica, NNN tem resultado replicado e SSS tem entrada e saída distribuídas. São publicados resultados separado por cada grupo, além dos erros agregados por modelo.

| Modelo | MAPE holdout, 7 pares | MAPE root/explicit, 4 pares | Regret root/explicit |
|---|---:|---:|---:|
| Piecewise power-law | 24,79% | 17,18% | 0% |
| Ridge | 13,63% | 17,23% | 0% |
| Physical polynomial | 4,79% | 5,16% | 0% |
| Topology-aware | Indisponível | Indisponível | Indisponível |
| AUTO | 6,73% | 5,16% | 0% |

O grupo root/explicit tem 24 observações de calibração e quatro no alvo. O seletor necessita de uma observação no alvo, reduzindo o esforço **somente no alvo** em 75%. Para um único alvo, incluindo as 24 observações de calibração, a economia por contagem é −525%. O tempo de lançamentos cronometrados na calibração é 1.155,46 s. A busca exaustiva observada no alvo custa 544,18 s, e a validação selecionada 83,91 s. O tempo parcial total representa aumento de aproximadamente 127,75% frente à busca exaustiva no alvo. A seleção acertou o melhor observado no grupo para os quatro modelos disponíveis. As calibrações podem ser reutilizadas em outros alvos, mas essa amortização não foi quantificada como economia efetiva.

Reprodução local (arquivos de origem permanecem somente leitura):

```bash
campaign=experiments/JURECA-A100/predictive/mgxbench-jureca-20261213.1mz1hIXF
calibration=$campaign/calibration/1d-4gpu/16005378
output=/tmp/mgxbench-jureca-evaluation-new
python -m autotuning.evaluation freeze --model "$calibration/training-model.json" --evidence "$calibration/runs" --target 32768 --output "$output/frozen.json"
python -m autotuning.evaluation score --snapshot "$output/frozen.json" --reference "$campaign/ground-truth" --output "$output/scores.json"
```

Artefatos: `experiments/scientific_integrity_validation/JURECA-A100/model_evaluation_20261223/{frozen.json,scores.json,metrics.csv}`. Arquivos `initial_*` foram tentativas intermediárias de geração do relatório. Não são novas observações ou resultados finais.

### Replay SDumont e topology-aware

Campanha histórica 2D/8 GPUs, alocação 11782611, 35 observações válidas de calibração conferidas pelo arquivo `calibration-reports.tar.gz`. Os coeficientes topology-aware provêm dos arquivos de sondagem `topology-host.csv` e `topology-device.csv`, cujos SHA-256 coincidem com `metrics.json`. Não foi encontrada referência independente compatível N3328 no conjunto de relatórios pesquisado de `campaign-20261211`.

| Modelo | Rolling-origin: pares / MAPE | Interpolação: pares / MAPE |
|---|---:|---:|
| Piecewise power-law | 21 / 9,43% | 21 / 4,90% |
| Ridge | 7 / 10,85% | 21 / 6,40% |
| Physical polynomial | 7 / 13,12% | 21 / 4,25% |
| Topology-aware | 2 / 10,17% | 6 / 3,18% |
| AUTO | 21 / 9,43% | 21 / 4,90% |

As amostras topology-aware disponíveis cobrem apenas os backends com sondagem correspondente, e os pares diferem entre modelos por requisitos mínimos de treinamento. Esses dados não constituem ranking global entre modelos. Erros rolling-origin e de interpolação são descritivos de calibração histórica e não independência de alocação.

```bash
base=experiments/SDUMONT-V100
output=/tmp/mgxbench-sdumont-evaluation-new
python -m autotuning.evaluation freeze --model "$base/calibration/2D-external-warmup/8gpu-11782611.json" --evidence "$base/topology/job-11782611/calibration-reports.tar.gz" --target 3328 --topology "$base/topology/job-11782611/metrics.json" --output "$output/frozen.json"
python -m autotuning.evaluation score --snapshot "$output/frozen.json" --reference "$base/raw/campaign-20261211" --output "$output/scores.json"
```

Artefatos: `experiments/scientific_integrity_validation/SDUMONT-V100/model_evaluation_20261223/{frozen.json,scores.json,metrics.csv}`. Tentativas `initial_rejected_*` identificam a execução intermediária que rejeitava relatórios contendo preflight estimado. Essa restrição foi corrigida porque as estimativas de memória são independentes dos tempos efetivamente medidos e validados.

### Validação prospectiva SDumont

Se houver uma campanha inicial com relatórios validados N1024 e N2048 em 4 GPUs, grid 2×2, BK 256, cuBLAS, explicit e validação constante, criar o modelo via `python -m autotuning.evaluation calibrate-reports --evidence <job-inicial> --ranks 4 --sizes 1024 2048 --grid 2 2 --bk 256 --output <novo>/model.json`. Congelar a previsão N4096 com `freeze` antes de uma alocação de teste separada. Usar `score` somente após obtenção do alvo. O algoritmo power-law e fallback AUTO aceitam dois tamanhos. Ridge, físico e topologia necessitam mais amostras. Este estágio só será denominado prospectivo após a geração verificável da previsão e execução externa subsequente.

## NC08 — energia

`integrate_gpu_power` calcula a integral trapezoidal, interpolando somente entre amostras que delimitam completamente a janela. Exige IDs únicos, potência finita não negativa e intervalos sem lacunas acima do limite. Resultados incluem `MEASURED`, escopo `gpu-only`, janela, quantidade de GPUs, frequência efetiva e maior lacuna por GPU. Os samplers armazenam os CSV brutos com UUID, tempo monotônico, potência, memória, erros de amostragem e o intervalo nominal da consulta. A duração medida pelo relógio monotônico é confrontada com o tempo MPI. Coleta multinó utiliza relógios locais e soma apenas quando todas as GPUs foram verificadas. Janelas end-to-end e MPI têm escopos explícitos. Falhas de cobertura produzem `UNAVAILABLE`, e o consumo de CPU/host/nó não está incluído.

As previsões energéticas têm `ESTIMATED` ou `UNAVAILABLE` mesmo quando a potência média de entrada se originou de telemetria histórica. Com potência constante assumida, a energia é proporcional a GPU-seconds, não uma medida independente. `--gpu-power-w` identifica a hipótese de potência constante. O dashboard mantém uma coluna separada para energia estimada, uma para medida, e usa somente as medidas para a fronteira Pareto, respeitando os contratos de comparação. O custo energético integral por GPU é uma estimativa numérica da energia medida a partir da potência amostrada, não um contador de energia total do nó.

## NC07 — grandes problemas JUPITER

O planejamento de capacidade usa estimativas solicitadas explicitamente. Na CLI de benchmark e no autotuning, ative `--memory-preflight` com a política `auto`, `strict` ou `warn` para avaliar a viabilidade preventiva. Para verificar a capacidade observada sem medir GEMM, combine a política com `--preflight-only` na alocação de destino.

O diretório histórico `experiments/jupiter_n65536/` não existe no checkout inicial. Nenhum resultado pendente foi alterado. `python -m tools.plan_large_problem <novo-diretório>` constrói uma campanha teórica com N65536, 4/8/16/32/64 GPUs, 70 configurações (duas decomposições, sete estratégias). Utiliza os modelos de alocação por rank existentes com payload, HBM fixo/pico, buffers, pinned memory, host, reserva NVSHMEM, grid retangular e MPI count. Não presume capacidade física da GH200, disponível para a alocação, nem suporte a oversubscription. Capacidades podem ser fornecidas explicitamente para uma avaliação posterior (`--hbm-mib`, `--host-mib`, `--allow-oversubscription`, `--static-heap`). O ambiente real, CMake/CTest e preflight de runtime devem confirmar cada execução. O plano identifica as estratégias NVSHMEM cujo modo solicitado unified efetivamente resulta em symmetric-only (a opção de alocações locais unificadas é uma variante separada, somente quando explicitamente ativada e suportada). Para N65536 a matriz integral possui 4.294.967.296 elementos FP64, ou 32 GiB. As dez configurações 1D MMM/CCC previstas exigem MPI large count ou fallback segmentado. O suporte é verificado no build. Não se infere suporte a partir do sistema de arquivos local.

Artefato `experiments/scientific_integrity_validation/JUPITER-GH200/n65536_plan_20261223/{plan.json,plan.csv}`: 50 potencialmente elegíveis e 20 incompatíveis com a memória unified efetiva, sob as hipóteses de capacidades desconhecidas e sem oversubscription. Todos os 70 estão `NOT_EXECUTED`, sem validação numérica, com proveniência indisponível. Nenhum job JUPITER foi submetido. A autorização e os recursos do centro devem ser obtidos antes de qualquer campanha ampla.

## Testes focados

Os testes `test_independent_evaluation.py`, `test_joint_prediction.py`, `test_predictive_validation.py`, `test_ucx_predictive.py`, `test_resource_selection.py`, `test_predictive_memory.py`, `test_auto_preflight.py`, `test_memory_preflight.py`, `test_nvshmem_memory.py`, `test_energy_integration.py`, `test_jupiter_evidence.py` e testes do dashboard foram executados localmente. Verificam hashes/holdout por fixtures, exclusão da resposta alvo, métricas assinadas, impossibilidade de calcular Top-1 e Top-3 globais em cobertura parcial, compatibilidade de contratos, energia integrada e lacunas, planejamento sem PASS, e ausência de comparações entre coortes. Os fixtures de testes são temporários e não constituem evidência científica. Os resultados quantitativos acima provêm exclusivamente dos relatórios históricos verificados.

### Validação prospectiva SDumont concluída

Calibração 2D/4 GPUs com 14 observações N1024 e N2048 do job 11797477. O modelo e a predição de N4096 foram gravados e hashados às 19:14:22 UTC, antes da submissão da alocação independente 11797495 no mesmo nó. Sete referências no alvo foram aceitas, em dois grupos com memória efetiva distinta (cinco e dois candidatos). A expansão continha 21 relatórios relativos a outros tamanhos ou decomposições, recusados pelo filtro de avaliação. Não houve feedback adaptativo.

Power-law e AUTO (fallback power-law com dois tamanhos) obtiveram MAE 0,01081 s, RMSE 0,01164 s, MAPE 24,35%, mediana APE 20,14%, MPE −24,35%, Top-1/Top-3 100% e regret 0% nos dois grupos comparáveis observados. Não há validação independente prospectiva para ridge, physical ou topology-aware com apenas dois tamanhos de treinamento. Suas métricas são indisponíveis nessa campanha. Não se extrapola o resultado para tamanhos ou estratégias que não foram medidos.

No grupo de cinco candidatos, o seletor necessita de uma única observação no alvo (80% de redução somente no alvo), mas incluindo as dez observações de calibração o esforço por contagem para um alvo é −120%. O custo de lançamentos cronometrados da calibração é 55,84 s, da validação selecionada 7,28 s e da varredura dos cinco candidatos 30,65 s, resultando em −105,95% de redução incluindo calibração. Os dois grupos e todos os modelos têm seus resultados completos nos artefatos `prospective-model-20261223/{forecast.json,score.json,metrics.csv}`. As despesas de warmups, preparações, espera SLURM e energia não estão incluídas nessas durações de lançamentos.

### Verificação de energia no SDumont

O job 11797520 validou a integração amostrada em execução real, protocolo específico 1D MMM N8192, 4 GPUs, cuBLAS explicit, 64 loops e uma inicialização de warmup interno. A janela MPI durou 63,968223 s, com 254 amostras internas por GPU e zero erros de amostragem. O integral total das GPUs foi 20.139,01 J (78,71 W por GPU em média). As amostras, limites, UUIDs e integrais locais constam dos dados novos. O escopo é GPU-only da região MPI registrada. A energia dos nós permanece indisponível. A amostra de 64 loops constitui um protocolo de telemetria próprio.
