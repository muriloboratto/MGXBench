# Auditoria inicial do MGXBench

Data local: 2026-12-23. Base `main`, commit `b4c7fb38c1b924943a572a20538e9a9a4daa7c00`.

O checkout inicial contém 29 alterações rastreadas e numerosos arquivos não rastreados, incluindo módulos científicos, dashboard e arquivos experimentais. A branch de correção foi criada sobre esse checkout sem reset, stash ou checkout de arquivos. O estado e o diff estatístico originais estão registrados nos arquivos `initial_git_status.txt` e `initial_git_diff_stat.txt`.

## Inventário e dependências

- 1D-row-block e 2D-block-matrix: executáveis C++17/CUDA FP64, MPI, NCCL, NVSHMEM, backend cuBLAS opcional. Common contém aritmética verificada, preflight, MPI large count e suporte GPU.
- benchmark.py e configuration: launcher, seleção de grid, runtime, telemetria, estatística e visualizações.
- autotuning: modelos preditivos, memória, topologia, seleção de recursos e energia.
- application_advisor, applications e advisor.py: descritores e modelos de workloads. Dashboard: consumo de resultados, análise, execução e predição.
- slurm: campanhas JUPITER, JURECA e SDumont. Tests e dashboard/tests: regressões. Tools: empacotamento e diagnósticos.
- 10.198 arquivos experimentais originais inventariados em `original_results.sha256` (incluindo arquivos não rastreados). Repositório possui 90 arquivos Git rastreados. Os módulos listados têm 174 arquivos visíveis por rg.
- Ambiente local macOS, Python 3.15.3 padrão sem pytest. Python 3.10, MPI e CMake disponíveis. Nvcc ausente. Build CUDA e execução multi-GPU indisponíveis localmente. Suíte inicial será tentada em venv Python 3.10 com dependências declaradas. O log da primeira tentativa consta em `initial_pytest.log`.

## Riscos e planejamento

NC01, NC02, NC11 e NC03: caminhos de evidência ausentes e referência JUPITER apontando a arquivo SDumont. Verificar as três planilhas com evidência da plataforma e classificação conservadora. NC04, NC05 e NC13: contratos de saída, validação constante e chamadas de runtime precisam ser auditados preservando a região cronometrada. NC10: o empacotador omite módulos atuais e presume arquivos opcionais. NC06: verificar isolamento de dados e métricas de seleção. NC08: distinguir energia estimada, medida e escopo. NC07: auditar preflight e campanha N65536 (diretório citado não localizado no inventário inicial). NC09: caracterizar sustentação experimental por workload. NC12: consolidar documentação, testes e relatório. A validação SDumont depende de acesso autorizado, módulos e recursos disponíveis.

As mudanças seguirão a ordem de dependência especificada, com resultados novos em diretório separado. Nenhuma alteração anterior será revertida nem publicada.

## Resultado dos testes de referência

Após instalação isolada das dependências declaradas em `/tmp/mgxbench-integrity-venv` (Python 3.10), a execução de `python -m pytest -q tests/ dashboard/tests/` terminou com 247 aprovados, 11 falhas e 6 subtestes aprovados em 179,59 s. Seis falhas referem-se ao arquivo `slurm/sdumont/plan_campaign.py` previamente deletado. Cinco referem-se a expectativas antigas de evidência e de disponibilidade de calibração no dashboard. O log completo está em `initial_pytest_venv.log`. CMake local confirmou ausência de nvcc em `local_cmake.log`.

A conferência independente reaplicou o manifesto inicial em 23/12/2026, com 10.198 arquivos verificados e nenhuma divergência de conteúdo (`original_integrity_final.log`). A lista de tamanhos e datas de modificação observados posteriormente foi gravada em `original_inventory_metadata.csv` com indicação temporal dos campos.
