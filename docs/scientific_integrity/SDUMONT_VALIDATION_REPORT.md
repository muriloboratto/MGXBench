# Validação no SDumont

Campanha `scientific-integrity-20261223`, plataforma SDUMONT-V100. Diretório isolado `/scratch/treinamento/murilo.boratto2/MGXBench-scientific-integrity-20261223.gCTXVPmt`. O acesso SSH passou a funcionar após VPN e autenticação interativa pelo pesquisador no Terminal local. Nenhuma senha foi registrada. A instalação estável existente não foi alterada.

## Ambiente e limites

Dados capturados em `experiments/scientific_integrity_validation/SDUMONT-V100/environment-20261223/`. Partição `sequana_gpu_dev`, conta `treinamento`, QoS `normal`, MaxWall 20 minutos, MaxJobs=1 e MaxSubmitJobs=1. Limites registrados de 192 CPUs e quatro nós. Associação/QoS não informou saldo monetário ou quota GPU-hours. A campanha pequena respeita os limites apresentados pelo SLURM e os jobs são sequenciais. Inspeção `11797464` em `/prj` encerrou sem disponibilizar stdout. A repetição em `/scratch`, `11797466`, produziu evidência de GPU Tesla V100-SXM2-32GB, 32768 MiB, driver 560.35.03. A inspeção não envolveu GEMM.

Versões: GCC 9.3.0, CUDA 11.2.152, Open MPI 4.1.4, NCCL 2.13, NVSHMEM 3.1.7, UCX 1.13.0, CMake 3.30.3, Python 3.11.7 (Anaconda 2024.02), numpy 1.26.4. O MPI do build não oferece MPI-4 large count. Usa fallback segmentado.

## Build

Job `11797471` concluído em 40 s, exit `0:0`. Arquitetura CUDA `70`, `MGXBENCH_USE_CUBLAS=ON`, `MGXBENCH_BUILD_TESTS=ON`. Executáveis `mm_1d`, `mm_2d` e os testes C++ compilados. Fonte histórica opcional `test_gemm.cu` ausente no checkout. Os logs CMake emitiram aviso de clock skew devido à representação local das datas no ZIP. Build limpo foi concluído, e os conteúdos e binários foram conferidos por SHA-256 antes da submissão. Os artefatos de build estão sob `functional-20261223/build/`.

## Campanha inicial

Protocolo: N=1024,2048, ranks 1 e 4, todas as sete estratégias, 1D/2D, cuBLAS FP64 explicit, warmup externo 1, repetições 3, uma multiplicação interna, caminho distribuído preservado mesmo para um rank, BK256 (grids 1×1 e 2×2). Cada configuração tem logs e relatório próprio. Job `11797474` (1 GPU): 28/28 configurações PASS, 3min09s, exit `0:0`. Os 338 artefatos hashados no job foram verificados após transferência sem divergência. Job `11797477` (4 GPUs) submetido após a conclusão de `11797474`. A tentativa de submissão concorrente foi rejeitada por `AssocMaxSubmitJobLimit` e não contornamos essa restrição.

A primeira execução do CTest no nó `sdumont8061` falhou ao carregar libssl.so.10 do binário CTest legado. O resultado deve ser registrado separadamente da execução GEMM. Será tentado outro módulo CMake/CTest disponível em alocação subsequente.

Job `11797477` (4 GPUs) concluído em 4min30s, exit `0:0`, 28/28 configurações PASS. A campanha inicial completou 56/56 configurações de multiplicação com validação numérica, incluindo as estratégias NVSHMEM e caminhos distribuídos com um rank. Os jobs iniciais utilizaram a mesma árvore de execução e os mesmos hashes de binário. O CTest legado do job 11797477 permanece registrado como falha ambiental de carregamento, embora os 28 benchmarks tenham sido aprovados.

## Validação prospectiva

A calibração de N1024 e N2048 em 4 GPUs (alocação 11797477, 2D grid 2×2 BK256, cuBLAS explicit) foi construída a partir de 14 observações verificadas. Os snapshots `model.json` e `forecast.json` foram congelados às 19:14:22 UTC, antes da submissão do job independente `11797495`. O alvo N4096 usa exclusivamente as observações do novo job como referência. O tamanho N8192 testa uma configuração adicional 2D 1×4/BK512. Os hashes e o horário pré-submissão constam em `prospective-model-20261223/`.

Job `11797495`, expansão explicit 4 GPUs: 27/28 configurações PASS e uma SKIPPED_BACKEND_INCOMPATIBLE, 6min, exit `1:0` do controlador que contabiliza skips como configurações sem aprovação. A linha 1D WWW N8192 foi recusada pelo preflight devido a reserva estática NVSHMEM de 1 GiB e payload de 1,75 GiB por rank, com diagnóstico e saída 77. As medições N4096 2D do job alimentaram a validação independente (sete referências aceitas, sem vazamento de alocação). Métricas em `MODEL_ENERGY_SCALABILITY.md`. A variante com reserva ampliada será uma execução separada, preservando esse skip e seu contrato original.

## Validação não constante e telemetria

Job `11797520`, fase `optional-validation`: 28/28 configurações PASS, quatro GPUs, N1024, cuBLAS explicit, 1D/2D, todas as sete estratégias e os modos index/seeded (14 cada). O parser exigiu as evidências dos ranks e todos os elementos contratados. Foram registrados 123 blocos de evidência rank/repetição por modo. Zero elementos inválidos. No modo index, o maior erro absoluto e relativo observado foi zero. No modo seeded com semente 42, os máximos foram 6,76792×10⁻¹² (absoluto), 1,080829×10⁻¹⁵ (relativo) e 1,208771×10⁻⁹ (norma de Frobenius local ao rank). Estes valores decorrem das verificações de todas as posições do C produzido. Os testes negativos CPU incluem erros de linhas, colunas, painéis, dados ausentes e valores não finitos. O método estruturado determinístico cobre os elementos. Freivalds não foi necessário para essa validação.

O fallback para CMake/CTest 4.3.1 superou a dependência ausente de libssl.so.10 e validou 5/5 testes em 3,93 s: MPI large count configured/legacy em 1 e 4 ranks e referência numérica independente. Os dois logs são preservados.

Telemetria separada: 1D MMM N8192, quatro GPUs, cuBLAS explicit, warmup interno 1, 64 multiplicações internas, janela monotônica de 63,968223 s compatível com MPI_Wtime. Foram obtidas 1.016 amostras de potência dentro da janela (254 por GPU), sem erros de amostragem, intervalo nominal 0,18 s. Energia GPU integrada 20.139,01 J, potência média por GPU 78,71 W. Proveniência MEASURED, escopo GPU-only, sem energia de CPU/nó. A execução tem um protocolo específico de telemetria de longa duração e não deve ser consolidada junto às medições de uma multiplicação interna. CSV por UUID, janela, extremos, integrais por dispositivo e resumo em `raw/job-11797520-optional-validation/energy-1d-N8192/`.

## Modos de memória, heap e consolidação final

O job 11797520 terminou em 10min46s com exit `0:0`. Na fase `memory-validation`, N4096, quatro GPUs, 1D/2D e sete estratégias, 28/28 configurações aprovaram a validação numérica. Em cada modo solicitado (managed e unified), dez configurações tiveram o respectivo modo efetivo e quatro utilizaram `symmetric-only`, conforme o contrato NVSHMEM. A fase `heap-validation` executou 1D WWW N8192 com reserva explícita `NVSHMEM_SYMMETRIC_SIZE=3G`. A configuração passou com média 0,058889312 s, memória efetiva `symmetric-only`. É uma variante separada com nova reserva, identificada no ambiente e label. Seu resultado não substitui o skip com heap de 1 GiB no job 11797495 nem os valores históricos de N32768.

A campanha forma 141 linhas: 140 medições validadas e uma recusa de compatibilidade. Separadamente existe uma medição GPU-only de telemetria, em janela de 64 multiplicações. Os arquivos `functional-20261223/consolidated/{validation.csv,validation.json,validation.xlsx,energy.csv}` guardam registros, metadados, métricas e proveniência. A planilha preserva as primeiras colunas históricas e contém uma aba de energia. O máximo de throughput observado nestas novas execuções foi 27,789 TFLOP/s (SSS 1D N8192, 4 GPUs, 0,039566385 s, symmetric-only). Esse valor descreve uma configuração medida, com contrato de saída distribuída e operação FP64, sem ranking entre contratos incompatíveis. O strong scaling da campanha inicial tem 28 comparações de configuração fixa com o mesmo modelo/driver e pilha de software observada, sob alocações distintas. A maior aceleração observada foi 3,207× (SSS 2D N2048, eficiência 80,17%). A menor foi 0,046× (CCC 1D N1024, eficiência 1,15%). As medições pequenas são sensíveis a overhead. O custo de GPU-seconds e as comparações com MMM dentro do contrato estão na planilha.

Os checksums produzidos no SDumont confirmam 1.718 arquivos transferidos entre as seis fases. Os metadados e logs adicionais de accounting também foram arquivados e incluídos no manifesto local. Jobs de build e benchmark consumiram aproximadamente 5.333 GPU-seconds de alocação (1,48 GPU-h), estimados pelos tempos SLURM e quantidade de GPUs alocadas, separados de GPU-seconds de GEMM. Nenhum job com oito ou mais GPUs foi submetido. Os dois pequenos probes encerraram em zero segundos de accounting.

Os testes Python de CPU dos contratos científicos, avaliação independente e integração energética passaram no ambiente remoto isolado (22 aprovados em 5,01 s). A execução usou somente testes CPU no login node, sem workloads CUDA ou benchmarks MPI intensivos. A suíte completa, incluindo os testes dependentes do acervo histórico e do dashboard, está registrada no relatório de testes local.
