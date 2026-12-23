# Validação do MGXBench Studio no Santos Dumont

| Job Slurm | Alocação | Caso | Resultado |
|---|---|---|---|
| 11786580 | 1 V100 | 1D, `MMM`, cuBLAS, memória explícita, N=2048 | Job submetido, consultado e recuperado pelo serviço Slurm do Studio. Validação numérica aprovada e mediana de 0,012331 s em três repetições. |
| [11786584](job-11786584/validation-audit.json) | 2 nós, 8 V100 | 2D SUMMA, grade 2 × 4, N=3328 | Sete candidatos validados. `YYY` ficou em primeiro na previsão e na medição. Erro percentual absoluto médio de 2,11%. |
| [11786589](job-11786589/validation-audit.json) | 4 nós, 16 V100 | 2D SUMMA, grade 4 × 4, N=3328 | Sete candidatos validados. `YYY` ficou em primeiro na previsão e na medição. Erro percentual absoluto médio de 1,93%. |

As previsões foram geradas antes da campanha, a partir dos modelos assinados dos jobs 11782611 e 11782620. N=3328 ficou fora da calibração. A validação usou alocações distintas, o mesmo binário 2D, painel SUMMA de largura 256 e o protocolo das calibrações, com um aquecimento e duas repetições por candidato. Cada diretório de job preserva o relatório original, a assinatura observada, a previsão e a auditoria de correspondência.

O Studio descobre os relatórios no diretório `experiments`. Em **Performance Analytics → Predicted vs. Measured**, os [14 pares auditados](historical-matched-predictions.json) populam o gráfico e a tabela de evidências. O smoke test pode ser localizado por job em **Experimental History**.
