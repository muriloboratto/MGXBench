# Matriz de não conformidades

Data: 2026-12-23. A situação se refere exclusivamente aos critérios observáveis nesta auditoria. A existência de código corrigido e uma execução bem-sucedida são evidências distintas.

| NC | Descrição | Severidade | Arquivos modificados | Testes executados | Evidência | Status |
|---|---|---|---|---|---|---|
| NC01 | Rastreabilidade JUPITER | Crítica | provenance.py, audit_provenance.py, results.py | Regressões de proveniência | 224 UNVERIFIED. Artefatos originais ausentes. Acesso externo em manutenção | PENDING_EXTERNAL_EVIDENCE |
| NC02 | Rastreabilidade JURECA | Alta | provenance.py, audit_provenance.py, results.py | Regressões de proveniência | 224 UNVERIFIED. 1071 relatórios examinados. 198 alternativas de configuração. Acesso em manutenção | PENDING_EXTERNAL_EVIDENCE |
| NC11 | Evidências auxiliares | Alta | provenance.py, results.py, analytics.py | Testes ausência/hash/incompatibilidade e dashboard | Resolução por plataforma. 24 testes focados aprovados | VALIDATED |
| NC03 | Divergências SDumont | Média | provenance.py, audit_provenance.py, results.py | Auditoria integral das 224 linhas e hashes | 219 MEASURED, cinco UNVERIFIED. Skips de heap na campanha histórica | PENDING_EXTERNAL_EVIDENCE |
| NC04 | Equivalência semântica | Alta | protocol.py, benchmark.py, predictive.py, dashboard, advisor | Contratos, seleção de coortes, speedup e Pareto. 56/56 inicial | Contratos de entrada/saída, memória e protocolo explícitos | VALIDATED |
| NC05 | Validação numérica | Alta | numerical_validation.hpp, kernels e mmb.cu 1D/2D, benchmark.py, testes C++/Python | CPU: permutações, painel, perda, NaN/Inf. CTest. Campanha não constante | 28/28 index/seeded PASS. Referência independente e normas registradas | VALIDATED |
| NC13 | Erros CUDA/comunicação | Média | mmb.cu, kernels, headers comuns | Diagnósticos locais, CTest MPI e preflight remoto | Abort/skip de heap controlado. Falhas assíncronas injetadas pendentes | CORRECTED |
| NC10 | Empacotamento | Alta | package_source.py, test_scientific_package.py | Extração limpa, manifesto, CLI e testes | 14 testes limpos. Pacotes source/reproducibility | VALIDATED |
| NC06 | Validação autotuning | Alta | evaluation.py, predictive.py, testes, documentação | Holdout, rolling-origin, interpolação, segregação por hash/alocação | Replay JURECA. Holdout prospectivo SDumont 7 referências, MAPE 24,35% e regret 0% nos grupos. Custos registrados | VALIDATED |
| NC08 | Energia | Média | energy.py, sample_gpu_telemetry.py, sample_multinode_gpu_telemetry.py, dashboard | Integral, lacunas, fronteira Pareto e classificação | Job 11797520: 20.139,01 J medidos, 1.016 amostras na janela MPI | VALIDATED |
| NC07 | Escalabilidade | Média | plan_large_problem.py, testes de preflight | Plano 70 configurações. Falha heap reserva 1 GiB detectada no SDumont | N65536 JUPITER NOT_EXECUTED. Heap 3 GiB validou WWW N8192 no SDumont. Requer ambiente e autorização | PENDING_EXTERNAL_EVIDENCE |
| NC09 | Advisor | Média | workloads.py, engine.py, evidence.py, advisor UI e testes | 26 testes Advisor/visualizações aprovados. Suíte completa | GEMM executável e previsão, stencil analítico, FFT/RTM caracterização | VALIDATED |
| NC12 | Documentação | Alta | README, GUIDE, dashboard docs, slurm/jupiter/CAMPAIGN.md, documentação científica | Revisão de consistência e inventário | Relatórios finais, revisão e atualização versionada dos documentos históricos | VALIDATED |

A evidência específica das NCs 01/02/03/11 está em [proveniência](EXPERIMENTAL_PROVENANCE.md). A NC04/05/13 está em [correções computacionais](COMPUTATIONAL_CORRECTIONS.md). A avaliação de modelos, energia e viabilidade está em [modelos, energia e escalabilidade](MODEL_ENERGY_SCALABILITY.md). Testes e evidências de alocações novas estão nos relatórios [local](TEST_REPORT.md) e [SDumont](SDUMONT_VALIDATION_REPORT.md).
