# Regressão Linear

> Issue #15: Implementar e avaliar Regressão Linear

## 1. O que foi feito

Foi implementada uma Regressão Linear (scikit-learn) para prever `qtKill` na próxima partida do jogador, usando as 25 features de histórico do dataset final.

- **Código:** `src/models/regressao_linear.py`
- **Testes:** `tests/test_regressao_linear.py`
- **Dados:** dataset final (`data/processed/tb_lobby_stats_player_final.csv`, 172.773 linhas), dividido com `dividir_por_tempo`:
  - treino: 120.941 linhas;
  - validação: 25.916 linhas.
- **Conjunto de teste:** não foi usado no treino nem na escolha do modelo. Depois da comparação na validação, a Regressão Linear foi avaliada uma única vez no teste (seção 3).

O modelo é um `Pipeline` com `StandardScaler` seguido de `LinearRegression`. A padronização deixa todas as features na mesma escala, o que permite comparar os coeficientes entre si. Como fica dentro do pipeline, a média e o desvio usados na padronização vêm só do treino.

Como as features são muito correlacionadas entre si, também foi testado o **Ridge**, a versão regularizada da regressão linear sugerida em `docs/modelos_regressao.md`. Foram testados os valores de `alpha` 0,01, 0,1, 1, 10, 100, 1000 e 10000.

Para reproduzir, com o CSV original em `data/raw/`:

```bash
python -m src.data.dataset_final
python -m src.models.regressao_linear
python -m src.models.regressao_linear --teste
```

O `--teste` não refaz a busca: lê o modelo de menor MAE em `regressao_linear_kills.csv` (a Regressão Linear, que empatou com o melhor Ridge), treina-o só no treino e grava `results/metrics/regressao_linear_teste.csv`, com o modelo e a baseline `baseline_media` nas mesmas partidas de teste, no mesmo formato de `hist_gradient_boosting_teste.csv`.

## 2. Resultados

### Validação (25.916 partidas)

| Modelo | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline: média histórica de kills | 5,411 | 6,974 | 0,147 |
| **Regressão Linear** | **5,362** | **6,925** | **0,159** |

O MAE no treino foi 5,313, muito próximo do da validação. Isso indica que o modelo não está sobreajustado.

### Ridge

| `alpha` | MAE validação |
|---:|---:|
| 0 (Regressão Linear) | 5,3620 |
| 0,01 a 1 | 5,3620 |
| 10 | 5,3622 |
| 100 | 5,3627 |
| 1000 | 5,3633 |
| 10000 | 5,3658 |

O Ridge não melhorou o resultado. Com 120 mil partidas de treino e só 25 features, a regressão linear comum já é estável, e a regularização só piora o erro quando fica muito forte. A tabela completa está em `results/metrics/regressao_linear_busca.csv`.

### Coeficientes (features padronizadas)

Cada coeficiente indica quantas kills a previsão muda quando a feature aumenta um desvio padrão e as outras ficam fixas.

| Feature | Coeficiente | Correlação com kills |
|---|---:|---:|
| `mediaKills_20` | −2,82 | +0,35 |
| `killsPorRound_20` | +2,63 | +0,36 |
| `mediaKills_hist` | +1,31 | +0,36 |
| `mediaDano_20` | +1,00 | +0,35 |
| `mediaRounds_20` | +0,67 | +0,07 |
| `mediaDano_5` | +0,59 | +0,29 |
| `nivelAnterior` | +0,41 | +0,25 |

A lista completa está em `results/metrics/regressao_linear_coeficientes.csv`.

## 3. Avaliação no conjunto de teste

A Regressão Linear sem regularização foi treinada só no treino (120.941 partidas) e avaliada uma única vez nas 25.916 partidas de teste. O Ridge não foi avaliado no teste porque não melhorou a validação. Os outros modelos avaliados no mesmo teste aparecem como referência; a baseline igual em todos os experimentos (MAE 5,412) confirma que as partidas são as mesmas.

| Modelo | MAE validação | MAE teste | RMSE teste | R² teste |
|---|---:|---:|---:|---:|
| Baseline: média histórica de kills | 5,411 | 5,412 | 7,030 | 0,129 |
| Árvore de Decisão (`max_depth=6`, `min_samples_leaf=50`) | 5,393 | 5,399 | 7,009 | 0,134 |
| Árvore de Decisão + AG | 5,388 | 5,393 | 7,006 | 0,135 |
| KNN + PSO (K=413, manhattan) | 5,375 | 5,368 | 6,971 | 0,143 |
| HistGradientBoosting + PSO | 5,356 | 5,363 | 6,986 | 0,140 |
| **Regressão Linear** | 5,362 | **5,362** | **6,969** | **0,144** |

- O MAE no teste (5,3616) ficou praticamente igual ao da validação (5,3620).
- No teste, o modelo erra 0,051 kill a menos que a baseline (0,9%). Foi o menor MAE, o menor RMSE e o maior R² entre os modelos avaliados no teste, mas a diferença para o HistGradientBoosting + PSO é de só 0,001 kill no MAE. Esses números não foram usados para escolher modelos.

Os resultados estão em `results/metrics/regressao_linear_teste.csv`.

## 4. Análise

- **A Regressão Linear supera o baseline, mas por pouco.** Ela erra em média 0,049 kill a menos que a média histórica (cerca de 0,9%), e o R² sobe de 0,147 para 0,159. Na validação, fica atrás só do HistGradientBoosting (5,358) e do HistGradientBoosting + PSO (5,356), por até 0,006 kill, e à frente do KNN (5,377 e 5,375 com PSO) e das Árvores de Decisão (5,393 e 5,388 com AG). No teste, teve o menor MAE entre todos os modelos (seção 3).
- **Não há overfitting.** O erro no treino (5,313) e na validação (5,362) são parecidos. Um modelo linear com 25 coeficientes é simples demais para decorar 120 mil partidas.
- **Os coeficientes não devem ser lidos isoladamente.** `mediaKills_20` tem coeficiente negativo (−2,82), apesar de ter correlação positiva com as kills (+0,35). Isso acontece por **multicolinearidade**: `mediaKills_20` tem correlação de 0,98 com `mediaDano_20`, de 0,94 com `killsPorRound_20` e de 0,92 com `mediaKills_hist`. O modelo divide o efeito entre essas features, e os sinais se compensam. Em conjunto, a mensagem é a mesma do baseline: jogadores que matam mais no histórico tendem a matar mais na próxima partida.
- **Interpretação:** a relação entre o histórico e as kills da próxima partida é em grande parte linear. O ganho sobre o baseline vem de combinar várias médias, como kills, dano, rounds e nível, em vez de usar só a média de kills.