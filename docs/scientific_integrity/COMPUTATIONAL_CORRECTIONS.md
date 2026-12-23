# Contratos de execução, validação numérica e falhas (NC04, NC05 e NC13)

## NC04 — equivalência semântica

A auditoria do caminho de saída identificou os seguintes contratos para execução distribuída. A colocação de C em 1D depende da terceira operação da estratégia (gather para o rank 0, all-gather NCCL ou retenção local SSS).

| Decomposição/estratégia | Entrada inicial | C após região medida |
|---|---|---|
| 1D MMM, YYY, CCC, XXX, WWW | A e B no rank 0 | Root |
| 1D NNN | A e B no rank 0 | Replicated |
| 1D SSS | A por blocos de linhas e B no rank 0 | Distributed |
| 2D SUMMA, todas | A nos roots das linhas e B nos roots das colunas do grid | Distributed |
| Local GEMM opcional, 1 GPU | Local | Local |

A estratégia distribuída em um único rank mantém o contrato nominal da biblioteca e o caminho explícito de execução. Nenhum resultado distribuído foi modificado por redistribuição adicional de C. O módulo `configuration/protocol.py` define os contratos. O benchmark registra precisão, operação, distribuição de entrada/saída e protocolo de validação. Speedup vs. MMM e seleção de menor tempo no relatório do benchmark são restritos a grupos comparáveis. O gerador de figuras inclui contrato, decomposição, memória efetiva, região de temporização, warmups, repetições e protocolo de validação na agregação. Os dados históricos permanecem intactos. As figuras recalculadas usam os novos grupos.

## NC05 — validação numérica

O modo padrão `constant` preserva A[i,k]=1, B[k,j]=2 e C[i,j]=2N, bem como as tolerâncias existentes e o posicionamento da validação após o encerramento da região cronometrada. A verificação antiga de gerações de painéis permanece disponível por variável de ambiente e é identificada como protocolo próprio quando reportada pelo executável.

Novas campanhas de validação usam `benchmark.py --validation-mode index` ou `--validation-mode seeded --validation-seed 42`. A semente é um inteiro não negativo de 31 bits. Os dados são FP64, determinísticos, estritamente positivos e dependentes das coordenadas globais. A entrada segue o mesmo armazenamento e layout do algoritmo. O protocolo index usa i/N, k/N e j/N. O protocolo seeded usa mistura inteira bijetiva de 32 bits com sal distinto por eixo, normalizada por 2³². São matrizes estruturadas de baixo posto, adequadas às falhas de comunicação abordadas. A distribuição seeded não representa uma matriz de entradas independentes.

A[i,k] = r(i) + a(k), B[k,j] = b(k) + c(j), onde r ∈ [1,2), c ∈ [2,3), a,b ∈ [0,1). A referência independente para N ≤ 32 é o produto escalar em long double para cada elemento. Para N > 32, calcula-se uma vez por rank as somas dos termos internos e de seus produtos em long double:

`C[i,j] = N*r(i)*c(j) + r(i)*sum(b) + c(j)*sum(a) + sum(a*b)`.

Todos os elementos finais disponíveis são verificados, com complexidade de referência O(N²) para o problema completo. Em 1D, o rank 0 verifica a matriz completa nos contratos root, todos os ranks verificam suas cópias no contrato replicated, e cada rank verifica seu bloco no contrato distributed. Em 2D cada rank verifica o bloco correspondente às suas coordenadas no grid. O percurso 1D opcional transfere segmentos de até 64 KiB para o host depois da medição. 2D reaproveita a cópia de validação existente. A validação não constante é uma campanha funcional explícita e não entra no fluxo AUTO de calibração. O fast path local de uma GPU não implementa esses modos.

Para entradas positivas, o produto escalar não apresenta cancelamento. Usando u = 2⁻⁵³ e γ = (N+4)u/(1−(N+4)u), a tolerância relativa é 8γ, com margem para arredondamento das entradas, associação do produto e referência. A saída registra erros máximos absoluto e relativo, norma de Frobenius residual por rank, sua versão relativa, número de elementos e falhas, método e semente. NaN e Inf são falhas. O launcher verifica cobertura completa dos ranks e elementos e armazena as métricas reportadas. A referência por momentos avalia deterministicamente cada elemento. Uma projeção de Freivalds complementar para matrizes não estruturadas permanece uma extensão futura. A troca simultânea e consistente dos mesmos índices internos de A e B preserva matematicamente AB e não constitui erro de saída.

## NC13 — falhas de runtime e comunicação

Chamadas CUDA anteriormente não verificadas na implementação 1D (cópias síncronas e assíncronas, memset, sincronização de streams e eventos, liberação) agora usam os mecanismos existentes de checagem. Há uma checagem de lançamento assíncrono após a chamada GEMM que não acrescenta sincronização de dispositivo. As operações NCCL permanecem verificadas. As chamadas cuBLAS já verificavam criação/execução/configuração. A liberação agora também é verificada. A validação CUDA verifica a liberação de seus buffers e distingue falha de memória de falha geral. Operações MPI de inicialização, comunicação, preflight e finalização são verificadas. Os communicators derivados herdam MPI_ERRORS_RETURN, permitindo diagnóstico e MPI_Abort em falha. Os mecanismos de inicialização/alocação NVSHMEM que oferecem retorno já são tratados por NvshmemMemory. As APIs de barreira e transferências void não fornecem status recuperável. Não foram adicionadas novas sincronizações de comunicação para melhorar a detecção de falhas.

O diagnóstico inclui rank, operação e categoria quando disponíveis. Um erro detectado determina saída não zero. Falhas assíncronas sem retorno observado ainda dependem de diagnóstico do runtime e timeout configurado no launcher. A confirmação experimental de falhas injetadas e abortos distribuídos permanece necessária.

## Testes

- `c++ -std=c++17 -O2 tests/test_numerical_validation.cpp -o /tmp/mgx-validation-test && /tmp/mgx-validation-test` — aprovado. Verifica referência por produto escalar e por momentos, permutações de linhas/colunas, painel stale, elemento perdido, NaN/Inf para index e seeded, e entradas constantes.
- `python -m pytest -q tests/test_scientific_protocol.py tests/test_workflow.py tests/test_runtime_diagnostics.py` — 31 aprovados. Suíte de contratos, evidência numérica, geração de relatórios, classificação de falhas e regressões do launcher.
- MPICH 4.3.0 local: `test_mpi_large_count.cpp` compilado com `MGX_HAVE_MPI_LARGE_COUNT` 0 e 1, `MGX_TEST_MPI_LEGACY_LIMIT=7`, executado em 1 e 4 ranks. As quatro combinações encerraram com código 0 usando `FI_PROVIDER=tcp mpirun -launcher fork -iface lo0`. A primeira tentativa da configuração padrão ficou parada após imprimir sucesso em 1 rank, e foi encerrada. A interface loopback explícita resolveu o problema local.
- CMake `MGXBENCH_BUILD_TESTS=ON` inclui o teste CPU `numerical_validation`. A fonte opcional `2D-block-matrix/tests/test_gemm.cu` já estava removida antes da auditoria. O CMake agora evita falhar ao configurar quando ela está ausente e informa essa condição. A remoção original não foi revertida.
- Build CUDA remoto bem-sucedido no SDumont, job 11797471, conforme confirmação da coordenação. A execução real das sete estratégias e o estado da campanha constam no relatório SDumont.

As alterações preservam o conteúdo das regiões medidas e não mudam a precisão nem o protocolo de comunicação. Os novos checks de retorno podem ter custo no caminho de sucesso. A versão exata dos binários e código deve acompanhar as novas campanhas. A validação funcional não implica equivalência de desempenho à campanha histórica.
