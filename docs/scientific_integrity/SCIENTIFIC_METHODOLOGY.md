# Metodologia científica e extensões

## Contrato experimental

O workload de referência é GEMM, C = AB, matrizes quadradas FP64. Contabilização de throughput de 2N³ FLOPs por multiplicação. Preservam-se 1D Row-Block, 2D SUMMA, um rank MPI por GPU, MMM/YYY/CCC/XXX/NNN/WWW/SSS, CUDA/cuBLAS, explicit/managed/unified/auto.

| Decomposição | Estratégia | Distribuição final C |
|---|---|---|
| 1D | MMM, YYY, CCC, XXX, WWW | Root |
| 1D | NNN | Replicada |
| 1D | SSS | Distribuída |
| 2D | Todas | Distribuída |

A comparação exige a mesma operação, precisão, região e semântica da temporização, distribuição de entrada/saída, memória efetiva e ambiente experimental compatível. O caminho local de uma GPU constitui um contrato distinto. Warmups, repetições, loops internos e estatística são parâmetros de protocolo e devem constar nos artefatos. Os resultados históricos conservam sua estatística original. Speedup em relação a MMM precisa indicar o baseline. Strong scaling usa o mesmo problema, estratégia e contrato, com speedup T(1)/T(p) e eficiência T(1)/(p T(p)).

A campanha funcional usa warmup externo 1, três repetições, um loop interno, cuBLAS, explicit, FP64. Essa campanha tem identificação e evidências próprias e não substitui resultados históricos.

## Proveniência e validação

MEASURED requer evidência de execução compatível. PREDICTED identifica predição. EXTRAPOLATED identifica predição fora do domínio de calibração. SYNTHETIC requer evidência de origem sintética. UNVERIFIED indica ausência de sustentação suficiente. UNAVAILABLE indica dado indisponível. O status de verificação registra separadamente a qualidade da evidência e lacunas de metadados. Uma correspondência de tempo por si só não prova ambiente, versão ou semântica.

As medições são preservadas byte a byte. As extensões de validação não constante são explicitamente identificadas para reprodução. A validação probabilística, quando utilizada, tem seu próprio contrato e nível de confiança. O custo de verificação é registrado separadamente da multiplicação conforme a temporização instrumentada.

## Métricas

GPU-seconds = p × T. Energia estimada = p × T × potência assumida, proporcional a GPU-seconds quando a potência é constante. Energia GPU medida requer amostras com identificação de GPU e integração temporal cobrindo os limites de tempo da execução. A energia de nós requer uma medição independente em nível de nó.

A qualidade de modelos é avaliada com dados de validação fora da calibração e de seleção de hiperparâmetros. MAE, RMSE, MAPE, erro percentual mediano e assinado descrevem a acurácia. Top-1/Top-3 e regret descrevem qualidade de seleção. Regret = 100 × (T selecionado − T mínimo observado)/T mínimo observado dentro do conjunto comparável medido. Cobertura incompleta limita a alegação ao melhor observado. Custos de calibração, busca e validação integram a avaliação do esforço experimental.
