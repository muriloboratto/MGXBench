# Metodologia científica e extensões

## Contrato experimental

O workload de referência é GEMM, C = AB, matrizes quadradas FP64. Contabilização de throughput de 2N³ FLOPs por multiplicação. Preservam-se 1D Row-Block, 2D SUMMA, um rank MPI por GPU, MMM/YYY/CCC/XXX/NNN/WWW/SSS, CUDA/cuBLAS, explicit/managed/unified/auto.

| Decomposição | Estratégia | Distribuição final C |
|---|---|---|
| 1D | MMM, YYY, CCC, XXX, WWW | Root |
| 1D | NNN | Replicada |
| 1D | SSS | Distribuída |
| 2D | Todas | Distribuída |

A comparação de desempenho semanticamente equivalente exige a mesma operação, precisão, região e semântica da temporização, distribuição de entrada/saída, memória efetiva e ambiente experimental compatível. O caminho local de uma GPU constitui um contrato distinto. Warmups, repetições, loops internos e estatística são parâmetros de protocolo e devem constar nos artefatos. Os resultados históricos conservam sua estatística original. Speedup em relação a MMM precisa indicar o baseline. Strong scaling usa o mesmo problema, estratégia e contrato, com speedup T(1)/T(p) e eficiência T(1)/(p T(p)).

A campanha funcional usa warmup externo 1, três repetições, um loop interno, cuBLAS, explicit, FP64. Essa campanha tem identificação e evidências próprias e não substitui resultados históricos.

## Global and Semantic-Aware Speedup Metrics

Para uma referência medida $T_b$ e um candidato medido $T_i$, o Global Reference Speedup (GRS) é $T_b/T_i$. O Semantic-Equivalent Speedup (SES) usa a mesma razão somente quando a referência e o candidato têm a mesma classe de `configuration.protocol.comparison_key`. A classe exige, entre outros campos, a mesma distribuição de entrada e saída, memória efetiva e caminho de execução. O GRS admite classes distintas e descreve tempos observados. SES restringe a comparação de desempenho ao mesmo contrato de execução.

O agrupamento usa as identidades de campanha, execução, ambiente e alocação quando disponíveis, além de workload, operação, precisão, N, ranks, decomposição, grid e BK de SUMMA, backend computacional e memória solicitada. Protocolo de validação, semente, região e semântica temporal, warmups, repetições e loops internos também integram o grupo. Cada execução do benchmark resolve sua própria referência. As repetições válidas de um backend já produzem uma média. Se houver mais de uma média candidata no grupo, a referência é ambígua.

Somente medições validadas com tempo finito e positivo recebem razões e ranks. Os rankings global e semântico ordenam tempos crescentes e desempates pelo código do backend. O ranking semântico reinicia em cada classe. Classes com um candidato são identificadas pelo tamanho da classe. A indisponibilidade da referência afeta as razões relativas, enquanto os tempos válidos e seus rankings permanecem disponíveis. Os diagnósticos de falha e de compatibilidade acompanham os resultados.

Os relatórios da campanha de speedup de 24/12/2026 usam GRS e SES. A CLI atual destaca a estratégia validada com menor tempo médio e registra em `speedup_vs_MMM` a razão descritiva contra o MMM distribuído e validado na mesma execução, inclusive entre classes distintas. O campo `speedup_vs_MMM_scope` identifica essa razão com o valor `same-run`. Strong scaling varia o número de GPUs mantendo a configuração e o problema. Weak scaling segue seu próprio protocolo de trabalho por GPU.

## Global Multi-Dimensional Predictive Autotuning

O autotuner ajusta a predição de cada candidato com suas próprias observações de calibração. O ranking global ordena bibliotecas de comunicação, backends computacionais e modelos de memória tecnicamente elegíveis pelo objetivo solicitado. Cada previsão registra a distribuição de entrada, a distribuição de saída e o contrato de memória efetiva. O relatório indica quando o ranking reúne diferentes contratos. A classificação de desempenho semanticamente equivalente usa `configuration.protocol.comparison_key`, incluindo as distribuições inicial e final e a memória efetiva.

A CLI registra as previsões antes de medir o vencedor na alocação. A medição permite calcular o erro absoluto e percentual daquela previsão. A qualidade da seleção requer uma campanha independente que meça os candidatos da comparação com protocolo compatível e identifique o melhor resultado observado. Os tempos medidos no alvo permanecem separados do ajuste inicial e do ranking preditivo.

## Proveniência e validação

MEASURED requer evidência de execução compatível. PREDICTED identifica predição. EXTRAPOLATED identifica predição fora do domínio de calibração. SYNTHETIC requer evidência de origem sintética. UNVERIFIED indica ausência de sustentação suficiente. UNAVAILABLE indica dado indisponível. O status de verificação registra separadamente a qualidade da evidência e lacunas de metadados. Uma correspondência de tempo por si só não prova ambiente, versão ou semântica.

Na CLI, o Memory Preflight é opcional e a política padrão é `off` para medições e predições. Registre a política com a execução. Um candidato com política `off` permanece sem avaliação preventiva. Com a política ativada, a estimativa preditiva de capacidade e a avaliação nativa na alocação fornecem evidências distintas. Uma multiplicação concluída ou uma falha de alocação é evidência da execução correspondente.

As medições são preservadas byte a byte. As extensões de validação não constante são explicitamente identificadas para reprodução. A validação probabilística, quando utilizada, tem seu próprio contrato e nível de confiança. O custo de verificação é registrado separadamente da multiplicação conforme a temporização instrumentada.

## Automatic Hardware Topology Discovery and Communication Calibration

O inventário registra a topologia observada na alocação e identifica lacunas de descoberta. Os microbenchmarks são associados à alocação, aos dispositivos, ao caminho usado, ao tamanho da mensagem e ao protocolo. Coeficientes de uma coletiva dependem do comunicador e do tipo de buffer. Medições ponto a ponto caracterizam o enlace sondado. A evidência de cada operação recebe sua própria identificação de origem.

O comando `benchmark.py --topology-calibrate` pode gerar o perfil antes da calibração de GEMM. A seleção associa as medições de comunicação ao modelo de desempenho somente após verificar a compatibilidade dos perfis. O ajuste usa as observações de GEMM do candidato e a latência e a largura de banda das coletivas correspondentes.

A configuração de build define quais sondas podem produzir evidência. Registre os executáveis disponíveis e o conjunto de transportes efetivamente medidos. Um build parcial pode produzir um inventário válido e medições de caminhos suportados. A ausência de uma sonda permanece uma lacuna de cobertura de medição para as estratégias que dependem dela.

O modelo preditivo combina as medições de comunicação com o ajuste feito sobre observações de GEMM do candidato. A avaliação independente deve congelar as previsões antes de medir o tamanho-alvo em outra alocação compatível. Para comparar extrapolação, Ridge e topologia, use candidatos e protocolos em comum e relate a cobertura da referência, MAPE, regret, acurácia de ranking e custos de calibração e predição. [Procedimento de calibração](../../GUIDE.md#topology)

## Métricas

GPU-seconds = p × T. Energia estimada = p × T × potência assumida, proporcional a GPU-seconds quando a potência é constante. Energia GPU medida requer amostras com identificação de GPU e integração temporal cobrindo os limites de tempo da execução. A energia de nós requer uma medição independente em nível de nó.

A qualidade de modelos é avaliada com dados de validação fora da calibração e de seleção de hiperparâmetros. MAE, RMSE, MAPE, erro percentual mediano e assinado descrevem a acurácia. Top-1/Top-3 e regret descrevem qualidade de seleção. Regret = 100 × (T selecionado − T mínimo observado)/T mínimo observado dentro do conjunto comparável medido. Cobertura incompleta limita a alegação ao melhor observado. Custos de calibração, busca e validação integram a avaliação do esforço experimental.
