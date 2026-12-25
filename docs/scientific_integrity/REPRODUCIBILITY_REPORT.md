# Reprodução e distribuição

## Artefatos históricos

No diretório raiz, verificar `shasum -a 256 -c docs/scientific_integrity/original_results.sha256` (macOS) ou `sha256sum -c docs/scientific_integrity/original_results.sha256` (Linux). A lista cobre o inventário anterior ao trabalho. Os registros derivados ficam em `experiments/scientific_integrity_validation/` e não alteram as planilhas originais.

## Global Multi-Dimensional Predictive Autotuning

Para reproduzir um ranking, guarde o comando completo, os arquivos de calibração com seus SHA-256 e `autotuning_prediction.json`. Registre o ambiente, a alocação, o tamanho de matriz, o modelo preditivo, o objetivo e a política de Memory Preflight. Quando a execução especificar `--output-distribution`, guarde também o valor do filtro. Confira `ranking`, `best` e `candidate_exclusions`. Verifique as distribuições de entrada e saída e os contratos de memória efetiva.

O exemplo de extrapolação 1D em quatro GPUs está no guia. Execute em uma alocação compatível para medir o vencedor e guarde `prevalidation_prediction.json` junto com o resultado medido e o job ID. Para repetir somente a predição, use `--predict-only`. Para calcular acurácia e regret com referência independente, use o protocolo `autotuning.evaluation freeze` e `score`. [Guia de calibração e predição](../../GUIDE.md#autotuning) · [Avaliação independente](MODEL_ENERGY_SCALABILITY.md#nc06--avaliação-independente)

O experimento em quatro V100 registra o ranking que mistura contratos, a execução automática do vencedor e a comparação independente no tamanho-alvo. [Validação do autotuning global no SDumont](SDUMONT_GLOBAL_AUTOTUNING_VALIDATION.md)

## Memory Preflight

Registre a política efetiva de Memory Preflight com o comando e os relatórios. Na CLI atual, a omissão de `--memory-preflight` equivale a `--memory-preflight off`. Para reproduzir uma campanha anterior, identifique a política pela versão e pelos artefatos originais e especifique-a ao repetir a campanha. Para comparar somente o ranking, use `--predict-only` com a mesma calibração e alocação em ambas as execuções e compare a política, o conjunto elegível e o candidato escolhido. Ao medir o candidato, compare os resultados de validação e registre a variabilidade dos tempos. [Políticas e exemplos](../../GUIDE.md#memory-preflight)

O job `11800001` compara esses cenários em quatro GPUs. [Validação do padrão de Memory Preflight no SDumont](SDUMONT_DEFAULT_PREFLIGHT_VALIDATION.md)

O job `11799993` registra a previsão 1D e a validação FP64 do vencedor para N = 32768. [Validação do ranking preditivo no SDumont](SDUMONT_UNIFIED_AUTOTUNING_VALIDATION.md)

## Automatic Hardware Topology Discovery and Communication Calibration

Arquive juntos o modelo GEMM assinado, `topology-metrics.json`, as amostras e os diagnósticos dos probes. Registre os hashes, o job Slurm, a colocação de ranks e GPUs, as versões do CUDA e MPI, os tamanhos de mensagens, warmups e repetições. Guarde a previsão congelada e os relatórios do alvo de uma alocação independente para reproduzir a avaliação. Compare os modelos sobre o mesmo conjunto de candidatos com métricas disponíveis e identifique lacunas de cobertura. [Comandos de calibração e predição](../../GUIDE.md#topology)

A aquisição pelo comando integrado pode preceder a calibração GEMM. Escolha um caminho novo para cada arquivo de topologia e registre a identidade do perfil associado ao modelo. Guarde a calibração anterior e os relatórios correspondentes antes de aplicar `--auto-validate --auto-feedback`. [Relatório técnico da integração](TOPOLOGY_CALIBRATION_REPORT.md)

Registre também a revisão do código, `CMAKE_CUDA_ARCHITECTURES`, os valores das opções de build, o resumo de dependências do CMake e os hashes das sondas compiladas. Em um diretório novo, os probes disponíveis são habilitados por padrão. Em um diretório existente, verifique os valores no cache. Reproduza a caracterização com as GPUs alocadas e com a mesma geometria, o mesmo runtime e os probes da campanha. [Configuração de build](../../GUIDE.md#build-configuration) · [Validação da compilação padrão](DEFAULT_TOPOLOGY_BUILD_VALIDATION.md)

A campanha em quatro V100 separou o treino GEMM, a aquisição topológica e a validação no alvo. [Validação da calibração topológica no SDumont](SDUMONT_TOPOLOGY_VALIDATION.md)

## Pacotes

```bash
python3 tools/package_source.py /tmp/mgxbench-source.zip
python3 tools/package_source.py /tmp/mgxbench-reproducibility.zip --mode reproducibility
python3 tools/package_source.py /tmp/mgxbench-selected.zip --mode reproducibility --evidence experiments/SDUMONT-V100/raw
```

O pacote fonte inclui módulos, documentação, testes, modelos essenciais, configurações CI e Streamlit. Arquivos opcionais podem faltar. Arquivos fonte obrigatórios ausentes geram diagnóstico. O pacote de reprodução inclui as planilhas, registros novos e evidências selecionadas pela opção repetível `--evidence`. A seleção é restrita à árvore `experiments/`. O manifesto `PACKAGE_MANIFEST.sha256` verifica conteúdos do próprio pacote. Arquivos ocultos não explicitamente admitidos, caches, chaves e diretórios temporários não são empacotados.

Em um diretório limpo, descompactar o ZIP, entrar em `MGXBench`, verificar `PACKAGE_MANIFEST.sha256` e instalar dependências Python em venv. Usar as versões de módulos e flags registradas nos logs de compilação para CUDA. A suíte completa dependente dos arquivos históricos exige evidências selecionadas no pacote de reprodução.

## SDumont

A campanha funcional está em `slurm/sdumont/scientific_integrity_job.sh`. Usar somente alocação autorizada de 1 ou 4 GPUs, conta `treinamento`, partição `sequana_gpu_dev`. A fase `initial` precede as fases `optional-validation` e `expansion`. O script produz diretórios por Job ID e configuração, metadata, logs, resultados JSON/CSV e checksums. Registrar a versão da árvore e binários. A árvore inicial está modificada localmente e o commit-base sozinho não identifica seu conteúdo.

The default reproducibility package also includes hash-verified training and reference artifacts referenced by the archived evaluation snapshots, plus the exact deployment ZIPs for the dirty-tree SDumont builds. To repeat an exhaustive search for archival evidence, explicitly select the full relevant historical platform data paths. The default package consists of selected evidence. Use the original inventory metadata CSV for current file sizes and modification times. The original SHA-256 list was captured before changes, while size/mtime inventory was recorded later.

Os artefatos finais de distribuição são produzidos em `dist/scientific_integrity/`, com checksums externos do ZIP e manifesto interno. Os snapshots exatos enviados ao SDumont também constam em `functional-20261223/build/deployment-v1.zip` e `deployment-v2.zip`. A segunda árvore reutilizou os binários idênticos após verificação de hashes de todas as fontes C++/CUDA e acrescentou o parser das métricas numéricas, mantendo o contrato de tempo. A expansão prospectiva utilizou a primeira árvore para assegurar continuidade da calibração. O job final usou a segunda árvore e os scripts externos identificados por SHA-256.

Validação em diretórios limpos concluída: `benchmark.py --help`, `advisor.py --help`, 34 testes e três subtestes passaram no pacote fonte. No pacote de reprodução, a repetição de `freeze` e `score` da avaliação JURECA reproduziu exatamente os 15 resumos agregados de modelos/splits, com sete referências independentes. O manifesto interno do pacote de reprodução contém os 1.812 arquivos do manifesto da campanha nova. O relatório de verificação externo `dist/scientific_integrity/package-verification.txt` registra a conferência dos ZIPs.

## Global and Semantic-Aware Speedup Metrics

Os arquivos `benchmark.json` e `benchmark.csv` da campanha de 24/12/2026 registram as razões observadas da própria execução. Para reproduzir o cenário funcional, use o snapshot arquivado da campanha com a pilha CUDA/cuBLAS configurada em uma alocação de quatro GPUs:

```bash
python3 benchmark.py --decomposition 1d --size 4096 --ranks 4 \
    --libraries MMM YYY CCC XXX NNN WWW SSS --compute-backend cublas \
    --memory explicit --warmup 1 --repeats 1 \
    --speedup-baseline MMM --speedup-mode both --output results/speedup-validation
```

Guarde o job SLURM, o protocolo, o ambiente, o manifesto da fonte e os hashes dos binários com os resultados. A geração offline com `configuration/plot_benchmark.py` usa as razões salvas para cada execução e pode ser feita após copiar os arquivos. Os campos de speedup ficam vazios para referências ou candidatos indisponíveis e o código de diagnóstico registra a causa.

Em 24 de dezembro de 2026, o job SDumont `11799103` concluiu os seis cenários da CLI em quatro Tesla V100-SXM2-32GB, com 37 de 37 casos validados. Os cenários usaram N4096, cuBLAS FP64, memória solicitada `explicit`, um warmup externo e uma repetição. A decomposição 2D usou grid 2×2 e BK256. O job inicial `11799100` terminou antes das medições por indisponibilidade de `libssl.so.10` no CMake. A repetição adotou CMake 4.3.1 e manteve os compiladores GCC 9.3 e CUDA 11.2. Os resultados arquivados incluem contabilidade SLURM, ambiente, saídas nativas e checksums. [Status dos cenários](../../experiments/scientific_integrity_validation/SDUMONT-V100/speedup-20261224/job-11799103/status.tsv) · [Relatório HTML do cenário MMM/both](../../experiments/scientific_integrity_validation/SDUMONT-V100/speedup-20261224/functional-report/report.html)

A campanha complementar usou 1D, cuBLAS FP64, memória solicitada `explicit`, dois warmups externos, cinco repetições, `MMM` e modo `both`. Com quatro V100, o job `11799105` concluiu N4096, N8192 e N16384 com 7, 6 e 5 backends validados, respectivamente. O preflight classificou como `SKIP` uma configuração em N8192 e duas em N16384 por exceder a reserva de memória simétrica. O verificador comparou numericamente as razões e os rankings das medições com as saídas nativas. [Status da campanha com quatro GPUs](../../experiments/scientific_integrity_validation/SDUMONT-V100/speedup-20261224/job-11799105/status.tsv)

Com oito V100 em dois nós, os jobs `11799114` e `11799116` concluíram os mesmos três tamanhos e registraram 7, 6 e 5 backends validados, respectivamente. As duas alocações respeitaram o limite de duração do SLURM e usaram os mesmos binários verificados por SHA-256. Os mesmos três casos receberam `SKIP` de memória simétrica, com a reserva original. O total da validação funcional e complementar foi de 73 medições validadas e seis `SKIP` de preflight. [Status de N4096 e N8192 com oito GPUs](../../experiments/scientific_integrity_validation/SDUMONT-V100/speedup-20261224/job-11799114/status.tsv) · [Status de N16384 com oito GPUs](../../experiments/scientific_integrity_validation/SDUMONT-V100/speedup-20261224/job-11799116/status.tsv) · [Planilha consolidada](../../experiments/scientific_integrity_validation/SDUMONT-V100/speedup-20261224/consolidated/validation.xlsx)
