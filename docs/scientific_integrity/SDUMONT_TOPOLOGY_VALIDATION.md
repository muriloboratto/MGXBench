# Validação da calibração topológica no SDumont

## Implementação

A CLI `python3 autotuning/calibrate_topology.py` valida a assinatura de uma calibração GEMM, identifica as GPUs disponíveis e mede os caminhos de comunicação da alocação. Os probes coletivos históricos e o conversor 2D foram reutilizados sem alterar os arquivos do acervo. A nova interface usa apenas os eixos ativos, valida a identidade dos ranks observados e registra o escopo de comunicação de cada eixo.

O probe CUDA mede pares no mesmo nó nas duas direções, com P2P quando disponível e com memória de host fixada. A latência representa a mediana de conclusão da menor mensagem. As matrizes de largura de banda usam o maior tamanho de mensagem. O JSON distingue dados ausentes de medições e mantém os coeficientes coletivos separados das cópias entre pares.

Os coeficientes permanecem no esquema `allocations[signature][strategy]` consumido pelo preditor. A formulação topológica, o GEMM FP64 e os protocolos de medição existentes foram preservados. O gerador cobre MPI com buffers no host, MPI CUDA-aware, NCCL e o probe NVSHMEM opcional. A descoberta multinó está integrada ao Slurm, com escopo observado por comunicador.

## Testes locais

A suíte principal teve 264 testes aprovados, dois pulados por ausência de artefatos históricos e seis subtestes aprovados. Os testes dedicados cobriram o esquema existente, o gerador 1D, a compatibilidade da assinatura, o mapeamento das GPUs e os escopos intra e inter-nó em dados simulados.

## Calibração e topologia medida

O job `11800154` usou quatro Tesla V100-SXM2 no nó `sdumont8061`. As oito observações de treino foram aceitas para `CCC` e `NNN`, em N = 4096, 8192, 12288 e 16384, com cuBLAS, memória explícita, dois aquecimentos e cinco repetições. A chamada de calibração GEMM levou aproximadamente 417 s. A assinatura do modelo é `a1aee54f07d11e6d` e o binário GEMM permaneceu idêntico ao longo da campanha.

O job `11800160` compilou os quatro probes CUDA, MPI host, MPI CUDA-aware e NCCL com CUDA 11.2. A compilação levou aproximadamente 14 s e a aquisição levou 19,956 s. Foram usados 64 bytes, 256 KiB, 1 MiB, 4 MiB e 8 MiB, com cinco aquecimentos e 20 repetições. As quatro GPUs apresentaram capacidade 7.0 e conectividade `NV2` em todos os pares. O probe CUDA mediu 180 combinações de tamanho, transporte e direção.

| Cópia entre pares | Latência unidirecional de 64 B (µs) | Banda unidirecional de 8 MiB (GB/s) | Banda bidirecional agregada de 8 MiB (GB/s) |
| --- | ---: | ---: | ---: |
| CUDA P2P | 8,241 | 46,536 | 91,823 |
| Via host | 14,485 | 6,288 | 12,539 |

A tabela usa a mediana entre as medianas dos pares para cada operação. A latência inclui a conclusão e a sincronização da cópia. Os coeficientes usados na predição foram ajustados das amostras coletivas validadas, com unidades decimais e payload lógico.

| Estratégia | Proxy de latência (µs) | Largura de banda efetiva (GB/s) |
| --- | ---: | ---: |
| CCC | 9,4055 | 14,6953 |
| NNN | 16,052 | 78,7657 |

O JSON usado nos três forecasts foi congelado antes das medições-alvo, com SHA-256 `ef8fc0d5fec8104cd629d745ebfabdf67f4de0a180dae7695f23a046fe9bfe47`. A matriz de conectividade estruturada nesse artefato ficou vazia devido a códigos de formatação do cabeçalho do `nvidia-smi`. A correção do parser foi verificada com a saída bruta e confirmada no job `11800169`, que gerou um novo JSON em 19,911 s de aquisição, sem GEMM. A matriz final registra `NV2` em todos os 12 pares direcionados. Esse JSON tem SHA-256 `b4b2952f38660d4feb3d9f6b764b8abd3ac72f972921e6d11de3fb04db7fcbef`. A avaliação preservou os coeficientes congelados do primeiro probe.

## Avaliação independente

Os três modelos ranquearam `NNN` e `CCC` no mesmo conjunto de candidatos, com previsão congelada às 14:42:39 UTC antes da alocação do alvo. O comando do prompt rodou com o modelo `topology` em N = 32768 no job `11800163`, distinto do treino. O AUTO selecionou `NNN` e mediu o candidato nas cinco repetições FP64, com mediana de 2,596594741 s. Os dois candidatos passaram no preflight estrito separado, e as medições de GEMM usaram a política padrão `off`.

CCC foi medido separadamente no mesmo job, com mediana de 3,327641701 s e cinco repetições validadas. O job concluiu com código `0:0` em 11 min 31 s. Os três preditores acertaram o vencedor e o único par do ranking, com regret de seleção de 0%. Os tempos comparam contratos de saída distintos e representam a seleção operacional neste conjunto.

| Preditor | NNN previsto (s) | CCC previsto (s) | APE NNN | APE CCC | MAPE | Tempo da CLI (s) | Avaliação dos modelos (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Extrapolação | 2,381675 | 2,905930 | 8,277% | 12,673% | 10,475% | 0,414753 | 0,120 |
| Ridge (`ml`) | 2,113865 | 3,142853 | 18,591% | 5,553% | 12,072% | 0,361117 | 0,364 |
| Topologia | 2,409273 | 2,933471 | 7,214% | 11,845% | 9,530% | 0,377047 | 0,286 |

O resultado vale para dois candidatos e um tamanho-alvo em um único nó V100. A execução multinó, A100 e GH200 permanece sem validação física nesta campanha. O relatório de pontuação tem SHA-256 `825b6b96fc9962bd242d71553cdbf14f135d64822d24a9ba12e6ed2d74b8a2ac`. A evidência remota está em `/scratch/treinamento/murilo.boratto2/MGXBench-topology.UegSmWIS/`. Foram conferidos 236 arquivos dos quatro jobs.
