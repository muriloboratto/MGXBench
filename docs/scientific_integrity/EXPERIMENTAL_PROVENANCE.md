# Proveniência experimental — auditoria das planilhas históricas

Campanha de auditoria documental de 2026-12-23. Os arquivos experimentais de entrada não foram alterados. O registro consolidado conta 672 linhas, com 224 em cada plataforma, identifica cada linha pela planilha, aba, número da linha e SHA-256, e referencia o artefato nativo quando existe correspondência verificável. Os arquivos gerados são `experiments/scientific_integrity_validation/provenance-audit-20261223/provenance.{csv,json,xlsx}`. A planilha consolidada contém as tabelas originais de resultados e uma aba complementar `Provenance`. O manifesto `checksums.sha256` registra os hashes dos três arquivos novos.

| Plataforma | MEASURED | UNVERIFIED | Total |
|---|---:|---:|---:|
| JUPITER | 0 | 224 | 224 |
| JURECA | 0 | 224 | 224 |
| SDumont | 219 | 5 | 224 |
| Total | 219 | 453 | 672 |

## Método de classificação

O resolvedor em `configuration/provenance.py` localiza `benchmark.json` na árvore da plataforma e consulta referências SHA-256 do registro de proveniência quando disponíveis. A identificação da plataforma usa metadados internos ou, no caso específico do SDumont, hostname e alocação SLURM compatíveis. Compara dimensão, decomposição, GPUs/ranks, estratégia e nome do backend de comunicação, configuração computacional confirmada para os bytes exatos da planilha, modo de memória solicitado, tempos consolidados e execução validada. Os tempos com seis casas decimais admitem arredondamento de 0,5 microssegundo. Tempos de maior precisão exigem correspondência à precisão armazenada. A média e a mediana do artefato devem ser compatíveis com os samples e cada execução deve indicar validação numérica bem-sucedida. Uma única origem compatível é necessária para atribuir `MEASURED`. Os tempos originais e seus status continuam disponíveis. A indicação histórica `PASS` de uma planilha sem evidência não comprova a validação numérica.

A categoria `SYNTHETIC` exige classificação explicitamente registrada. Sem evidência suficiente, uma linha que contém tempo é `UNVERIFIED`. Ausência de resultado é `UNAVAILABLE`. `PREDICTED` e `EXTRAPOLATED` preservam sua declaração. Nenhuma destas categorias é usada como medição para validar uma predição. Os valores `UNVERIFIED` são excluídos de comparações automáticas e permanecem disponíveis nos gráficos de arquivo e nas exportações. Os SHA-256 do workbook e da evidência são preservados separadamente. Metadados ausentes, incluindo commit Git da execução antiga, permanecem nulos. O contrato de distribuição de C é derivado da estratégia histórica documentada e identificado como tal.

## NC01 — JUPITER

A árvore local JUPITER-GH200 contém a planilha e artefatos de visualização, sem relatórios `benchmark.json`, logs de lançamento, metadados SLURM ou dados individuais de tempo. A referência anterior a um arquivo SDumont com uma aba JUPITER e supostas premissas de cenário sintético está ausente e a busca no histórico Git não localizou o artefato. Nenhuma das 224 linhas possui comprovação de origem. Em particular, a configuração N=32768, 16 GPUs, 2D, XXX registra 0,47288487804878054 s e 148807,34708206315 GFLOP/s (148,807 TFLOP/s), coerente aritmeticamente com 2N³/t. A coerência aritmética não identifica a origem experimental. A linha permanece `UNVERIFIED`.

**Status** `PENDING_EXTERNAL_EVIDENCE`. Recuperar do JUPITER os relatórios de execução e seus samples, arquivos SLURM e stdout/stderr, manifests de campanha e consolidação, versões/binários e resultados de validação numérica, incluindo evidências de qualquer cenário predito ou sintético explicitamente declarado. O material proveniente de uma outra plataforma não será usado como evidência de medição JUPITER.

## NC02 — JURECA

Foram pesquisados 1.071 `benchmark.json` na árvore JURECA-A100, abrangendo baseline, calibração, smoke, energia e UCX, além dos arquivos de controlador, campanha, logs e manifests locais. Há 198 linhas com alternativas da mesma configuração básica e 26 sem essa correspondência. Nenhuma média ou mediana das alternativas coincide com a planilha dentro da tolerância de arredondamento de seis casas. Os artefatos mostram campanhas distintas, incluindo `jureca-baseline-preflight-off`, `auto-calibration`, smoke, diferentes modos de memória, backends e repetições. Assim, cada execução é preservada como seu próprio resultado. A aba `Audit` documenta valores anteriores de GFLOP/s e speedup e declara que os tempos foram preservados. Ela não vincula individualmente cada tempo ao relatório nativo. O hash atual dessa planilha difere dos hashes anteriormente registrados como configuração confirmada pelo operador. Não foi possível atribuir cuBLAS, modo de memória ou protocolo de tempo a cada linha sem evidência adicional.

**Status** `PENDING_EXTERNAL_EVIDENCE`. Recuperar o relatório consolidado original `MGXBench_JURECA_Consolidado.txt`, a planilha anterior se pertinente, os relatórios nativos usados na consolidação, identificação dos jobs, warmups/repetições, versão do código e definição das estatísticas.

## NC11 — evidências auxiliares

Os caminhos anteriormente consultados em `dashboard/services/results.py` eram:

- `experiments/SDUMONT-V100/mgx-sdumont-1-4-8-16GPUs.out`
- `experiments/JURECA-A100/reciclage/MGXBench_JURECA_Consolidado.txt`
- `experiments/SDUMONT-V100/reciclage/old_without_cublas/MGXBench_SDUMONT_results_20261210.xlsx` (para a classificação JUPITER)

Nenhum dos três arquivos consta do inventário local nem foi recuperado do histórico Git. O dashboard agora usa descoberta de artefatos nativos no diretório da plataforma e referências verificáveis SHA-256 do registro de proveniência, com ausência ou incompatibilidade explicitamente registradas. A ausência não modifica o valor histórico. A análise dos 219 casos SDumont substitui a dependência de um caminho fixo pela corroboração dos relatórios nativos da mesma campanha. Os casos JUPITER/JURECA seguem abertos.

## NC03 — SDumont

Foram auditadas todas as 224 linhas e pesquisados 772 `benchmark.json` na árvore SDUMONT-V100. 219 tempos correspondem a uma única execução validada da campanha `raw/campaign-20261210`, cuBLAS FP64, memória solicitada explicit, warmup externo 1, repetição 1, `inner_loops=1`, tempo médio por multiplicação obtido na região MPI_Wtime original. Entre as correspondências, 160 têm modo efetivo `explicit` e 59 `symmetric-only`. Os nomes históricos `MPI-CHUNKED-ASYNC` e `NVSHMEM-CHUNKED-SYNC` foram mantidos exatamente. O relatório identifica o job, alocação, modo efetivo, samples e SHA-256 do binário. O commit Git histórico não aparece no relatório.

As cinco linhas restantes têm N=32768, decomposição 1D e os seguintes valores (preservados):

| Linha Excel | GPUs | Estratégia | Tempo histórico (s) | Estado |
|---:|---:|---|---:|---|
| 26 | 1 | SSS | 13,328353 | UNVERIFIED |
| 27 | 1 | WWW | 10,024038 | UNVERIFIED |
| 83 | 4 | WWW | 2,506010 | UNVERIFIED |
| 139 | 8 | WWW | 4,445440 | UNVERIFIED |
| 195 | 16 | WWW | 10,056032 | UNVERIFIED |

Os relatórios da campanha 2026-12-10 registram `SYMMETRIC_HEAP_PAYLOAD_EXCEEDS_RESERVATION` para esses mesmos casos. Outras campanhas têm tempos distintos, que não sustentam o valor histórico. Os caminhos, hashes, motivos de skip e alternativas de tempos estão registrados no JSON/CSV de proveniência. A confirmação dos cinco resultados exige os artefatos da execução que originou cada valor, possivelmente uma campanha ou execução adicional com outra configuração de heap.

**Status** `PENDING_EXTERNAL_EVIDENCE` para a origem das cinco linhas. As outras 219 têm correspondência verificável com o resultado medido. Novas execuções de validação devem gerar novos registros e não alterar esta planilha.

## Reprodução da auditoria

Instalar `openpyxl` no ambiente Python e executar, a partir do repositório, `python tools/audit_provenance.py --output experiments/scientific_integrity_validation/provenance-audit-NOVO-ID`. O diretório de destino deve ser novo. O script lê os originais, gera a planilha complementar e os checksums e não executa benchmarks. `python -m pytest tests/test_scientific_provenance.py dashboard/tests/test_analytics.py` testa a integridade do manifesto inicial, classificação, correspondência dos artefatos verificados, preservação dos valores e comparações semânticas da distribuição final.

### Localização remota documentada

O guia histórico `slurm/jupiter/CAMPAIGN.md` registra o diretório `/e/scratch/mgx/mgxbench-jupiter-20261212.mO9GR491`, IDs de jobs e procedimento de sincronização. Esses metadados são pistas de recuperação e não comprovam por si só a origem de qualquer linha da planilha. Não foi aberta sessão JUPITER ou JURECA nesta validação SDumont. A recuperação deverá verificar os arquivos originais das alocações correspondentes.

Em 2026-12-23, as sondagens SSH de leitura em modo `BatchMode=yes` aos hosts documentados `login.jupiter.fz-juelich.de` e `jureca.fz-juelich.de` retornaram `Permission denied (publickey)`. Ambos os banners de login informaram bloqueio de acesso às filas e aos próprios login nodes decorrente de manutenção de segurança, sem prazo confirmado de retorno. Nenhuma sessão foi autenticada e nenhuma alteração ou job foi submetido nesses centros. A revisão deverá ser retomada após a reabertura e acesso autorizado.
