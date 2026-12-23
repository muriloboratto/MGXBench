# Validação do autotuning UCX no Santos Dumont

Os jobs usaram a partição `sequana_gpu_dev`, V100, CUDA 11.2, Open MPI 4.1.4 e UCX 1.13.0. O benchmark usou decomposição 1D, cuBLAS, memória explícita e MPI CUDA-aware. Os relatórios incluem o ambiente observado nos ranks e logs da pilha UCX.

| Job | Alocação | Etapa |
|---|---|---|
| [11786466](job-11786466/summary.json) | 1 nó, 4 V100 | Smoke test aprovado para `CCC` e `XXX` |
| [11786467](job-11786467/summary.json) | 2 nós, 8 V100 | Smoke test aprovado e [calibração](job-11786467/calibration.json) em N=4096 e N=8192 |
| [11786497](job-11786497/summary.json) | 2 nós, 8 V100 | Segunda tentativa de validação, bloqueada pela assinatura UCX |
| [11786502](job-11786502/summary.json) | 2 nós, 8 V100 | Validação aprovada para `CCC` e `XXX` em N=6144 |

O job 11786467 produziu 68 medições válidas em 72 tentativas de calibração. Quatro tentativas falharam antes da correção que separa as saídas Slurm por tarefa. Dezesseis políticas de cada estratégia mantiveram os dois tamanhos válidos. O limite de memória em modo estrito impediu o ranking do primeiro holdout, pois a memória livre ainda não estava disponível na fase preditiva. O job seguinte revelou que a coleta de `UCX_NET_DEVICES=all` alterava a assinatura de uma alocação com a mesma configuração efetiva. O código passou a normalizar esse padrão e continua registrando restrições explícitas de dispositivos.

## Resultados em N=6144

Cada estratégia comparou 16 políticas elegíveis, com quatro amostras cronometradas por política em dois blocos de ordem inversa. A referência preservou as três configurações UCX herdadas. Os diagnósticos e as execuções de `--auto-validate` foram coletados separadamente.

| Estratégia | Política escolhida | Previsão (s) | Mediana AUTO (s) | Mediana da referência (s) | Redução de tempo | Erro de previsão |
|---|---|---:|---:|---:|---:|---:|
| `CCC` | Transporte herdado, limite de 1 rail, v1 | 0,258460 | 0,247504 | 0,394896 | 37,32% | 4,43% |
| `XXX` | Transporte herdado, limite de 2 rails, v2 | 0,163144 | 0,152003 | 0,193322 | 21,37% | 7,33% |

O AUTO escolheu a menor mediana medida para ambas as estratégias. O erro usa a diferença absoluta entre previsão e mediana medida, dividida pela mediana medida. A redução usa a diferença entre a mediana de referência e a do AUTO, dividida pela mediana de referência.

Os logs confirmaram a seleção do PML UCX, a biblioteca efetivamente carregada e os parâmetros recebidos pelos oito ranks. O limite de rails foi verificado na configuração. A contagem efetiva de rails e o protocolo por mensagem ficaram indeterminados nos logs. A cobertura em hardware foi de nós V100 homogêneos, e os testes locais incluíram uma alocação heterogênea simulada.

## Reprodução

Para repetir a previsão com o modelo arquivado, execute na raiz do MGXBench.

```bash
python3 benchmark.py --offline-profile \
  --decomposition 1d --ranks 8 --size 6144 --libraries CCC \
  --compute-backend cublas --memory explicit \
  --ucx-tls AUTO --ucx-rndv-rails AUTO --ucx-protocol AUTO \
  --auto-model experiments/SDUMONT-V100/ucx/job-11786467/calibration.json \
  --output results/ucx-replay-ccc
```

Os comandos e parâmetros das execuções em hardware constam nos manifests e nos registros de cada job. O guia descreve a submissão por etapas e os requisitos para reutilização do modelo. [Guia do MGXBench](../../../GUIDE.md#97-tune-ucx-transport-rendezvous-rails-and-protocol)
