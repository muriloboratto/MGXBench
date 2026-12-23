# Reprodução e distribuição

## Artefatos históricos

No diretório raiz, verificar `shasum -a 256 -c docs/scientific_integrity/original_results.sha256` (macOS) ou `sha256sum -c docs/scientific_integrity/original_results.sha256` (Linux). A lista cobre o inventário anterior ao trabalho. Os registros derivados ficam em `experiments/scientific_integrity_validation/` e não alteram as planilhas originais.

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
