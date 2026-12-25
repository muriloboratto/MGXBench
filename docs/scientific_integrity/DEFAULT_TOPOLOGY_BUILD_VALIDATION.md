# Compilação padrão das sondas topológicas e portabilidade

## Auditoria e configuração

Na revisão `cdfada7`, o CMake já escolhia a arquitetura CUDA a partir de `CMAKE_CUDA_ARCHITECTURES` ou de `native`. As sondas `topology_cuda`, `topology_mpi_host`, `topology_mpi_cuda` e `topology_nccl` dependiam de `MGXBENCH_BUILD_TOPOLOGY_PROBES=ON`, cujo padrão era `OFF`. A sonda `nvshmem_probe` tinha uma opção separada. A descoberta de dependências do GEMM precedia a definição das sondas, de modo que a ausência de MPI, NCCL ou NVSHMEM impedia configurar até uma compilação parcial. A CLI de topologia precisava encontrar as sondas já compiladas.

A configuração de arquitetura dos scripts de referência usa SM 70 no SDumont, SM 80 no JURECA e SM 90 no JUPITER. O workflow de CMake preexistente inspecionava a estrutura do projeto. O instalador usava `nvidia-smi` para detectar a arquitetura visível e aceitava a seleção explícita com `CUDA_ARCH`.

O padrão de `MGXBENCH_BUILD_TOPOLOGY_PROBES` agora é `ON` em um cache novo. O CMake e o instalador conservam o diretório e as opções topológicas armazenadas no cache. O instalador mantém também o tipo de build e respeita a arquitetura e a opção cuBLAS armazenadas quando não recebe novos valores explícitos. `MGXBENCH_BUILD_NVSHMEM_PROBE=AUTO` segue o modo principal e a disponibilidade das dependências. Um pedido explícito de `ON` para NVSHMEM usa sua política própria e exige MPI C++ e os componentes do NVSHMEM. O resumo do CMake identifica os executáveis selecionados e as dependências ausentes por sonda.

Um build completo continua exigindo CUDA, MPI, NCCL e NVSHMEM. Com `MGXBENCH_BUILD_GEMM=OFF`, o CMake deixa a sondagem disponível conforme as dependências. `topology_cuda` usa o CUDA. As sondas MPI requerem MPI C++, a sonda NCCL usa MPI C++ e NCCL, e a sonda NVSHMEM usa MPI C++ e NVSHMEM. A seleção explícita de arquitetura permite compilar sem GPUs visíveis quando o ambiente de compilação é compatível.

O guia registra os comandos para compilar, migrar o cache e executar a calibração. A caracterização continua associando os resultados às sondas, à geometria e aos transportes observados. Os relatórios históricos de topologia e GEMM mantêm a configuração usada em suas respectivas campanhas. [Guia de compilação](../../GUIDE.md#build-configuration) · [Fluxo de calibração](../../GUIDE.md#topology)

## Verificações locais

A execução focalizada passou em **52 testes** de configuração CMake, calibração topológica e predição conjunta em macOS ARM64 com CMake 4.5.1. Os testes de configuração usaram o grafo de alvos real com descoberta simulada de CUDA, MPI, NCCL e NVSHMEM. Verificaram o padrão, o `ON` e `OFF` explícitos, a preservação e migração do cache, a política de NVSHMEM, a propagação de SM 70, 80 e 90, `CUDAARCHS`, `native` e os diagnósticos de dependências indisponíveis. Os testes Python cobriram caminhos de sondas ausentes e sem permissão de execução, geração de métricas, seleção e uso pelo preditor. A configuração simulada verifica a seleção de alvos e de arquiteturas. A compilação CUDA e a execução física dependem da plataforma usada no experimento.

A suíte principal final registrou **301 aprovados, 2 pulados por ausência de artefatos arquivados e 6 subtestes aprovados**.

## Compilação física no SDumont

O ambiente do job `11800242` registrou x86-64, CUDA 11.2.152, driver NVIDIA 560.35.03, GCC 9.3.0, Open MPI 4.1.4, módulo NCCL 2.13 para CUDA 11.2, NVSHMEM 3.1.7, UCX 1.13.0, Python 3.11.7 e CMake 4.3.1. A evidência remota está em `/scratch/treinamento/murilo.boratto2/MGXBench-mod06.vLGJ4jYU/`. O ambiente e a matriz de builds ficam em `build-phase/MGXBench/results/job-11800242/`. Os registros de autotuning ficam em `integration/MGXBench/results/job-11800244/`.

O job `11800242`, no nó `sdumont8061`, configurou um diretório novo passando somente `-DMGXBENCH_USE_CUBLAS=ON` para a campanha GEMM posterior. CMake usou `native` e o build produziu `mm_1d`, `mm_2d`, `topology_cuda`, `topology_mpi_host`, `topology_mpi_cuda`, `topology_nccl` e `nvshmem_probe`. `cuobjdump` confirmou SM 70 nos executáveis verificados. Uma compilação separada com `MGXBENCH_BUILD_TOPOLOGY_PROBES=OFF` preservou os binários do GEMM e os testes funcionais FP64 em 1D e 2D passaram. A reconfiguração sem a opção manteve o valor `OFF` no cache. A migração explícita para `ON` restaurou as cinco sondas no mesmo diretório de build.

O build isolado de sondas passou. Com a descoberta de MPI desabilitada para o teste, a configuração parcial manteve `topology_cuda` e diagnosticou as sondas que precisam de MPI. Em seguida, o comando `benchmark.py --topology-calibrate --ranks 4 --output autotuning/models/topology-metrics.json` foi executado com as sondas do build padrão em quatro V100. O esquema foi validado e os coeficientes de `CCC`, `MMM`, `NNN` e `SSS` foram registrados. A aquisição levou 39,5505 s. As coletivas intra-nó apresentaram largura de banda de 2,333 a 76,427 GB/s e latência de 1,224 a 15,822 µs. A categoria inter-nó ficou como não aplicável nesta alocação de um nó. O SHA-256 do JSON é `085cf4245200623a8631465efa49e85110df4d1bcd434f7239fecdb3486f17eb`.

A calibração GEMM do mesmo job aceitou os dois candidatos `CCC` e `NNN` e as oito combinações com N = 4096, 8192, 12288 e 16384. O job `11800242` concluiu em 4 min 58 s com código `0:0`.

### Integração com o autotuning

No job `11800244`, a execução direcionada a um cache com as sondas desativadas retornou código 2 e indicou a reconfiguração para `ON`. Com as sondas do build padrão e o perfil adquirido, o preditor topológico ranqueou `NNN` em 2,526262 s e `CCC` em 2,944236 s para N = 32768. A execução padrão mediu `NNN` com dois warmups e cinco repetições e registrou mediana de 2,589913 s e erro de 2,46%. A execução com `--auto-validate` usou um warmup e duas repetições e registrou mediana de 2,598698 s e erro de 2,79%. Ambas passaram na validação FP64.

O caso `--auto-validate --auto-feedback` usou um warmup e duas repetições para seguir o protocolo de treino. A mediana medida foi 2,5984863425 s. A observação de N = 32768 foi acrescentada à cópia da calibração. O arquivo original, o backup e o snapshot anterior compartilhavam o SHA-256 `df8b03b721b6ca03715120c448a45e1f6e8f43ccdf28760d0f84dc605ee6c249`. O job concluiu em 10 min 40 s com código `0:0`. `integration-verification.json` registra os três modos aprovados.

### Confirmação do build literal e do instalador

O job `11800250` executou `cmake -S . -B build` e `cmake --build build -j 4` em um diretório novo, sem opções de arquitetura ou de topologia. O CMake selecionou `native`, os sete executáveis foram compilados para SM 70 e a configuração padrão de cuBLAS ficou `OFF`. O comando integrado de calibração gerou um perfil válido com SHA-256 `6c9a6595565053665f110781fc8f8856fa9c6d99f7004cf12c9ca9f57c98b880`.

Em um diretório separado com cache existente, o `install.sh` preservou Debug, SM 70, cuBLAS desativado e sondas topológicas desativadas, e compilou `mm_1d` e `mm_2d`. O job concluiu em 1 min 15 s com código `0:0`. O registro da confirmação fica em `confirmation/MGXBench/results/job-11800250/`. Foram verificados por SHA-256 236 artefatos, sendo 151 do build e treino, 69 da integração e 16 da confirmação.

## Cobertura entre plataformas

A campanha física desta revisão usou quatro V100 em x86-64 no SDumont. A compilação CUDA e a execução experimental com A100/SM 80 no JURECA e GH200/SM 90 em ARM64 no JUPITER permanecem pendentes. Os casos locais para SM 80 e SM 90 verificam a configuração. Os experimentos inter-nó também permanecem pendentes nesta revisão.
