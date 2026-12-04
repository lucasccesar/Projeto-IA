# Árvore de Decisão para regressão

> Issue #18: Implementar e avaliar Árvore de Decisão

## 1. O que foi feito

Foi implementado um `DecisionTreeRegressor` (scikit-learn) para prever `qtKill` na próxima partida do jogador, usando as 25 features de histórico do dataset final.

- **Código:** `src/models/arvore_decisao.py`
- **Testes:** `tests/test_arvore_decisao.py`
- **Dados:** dataset final (`data/processed/tb_lobby_stats_player_final.csv`, 172.773 linhas), dividido com `dividir_por_tempo`:
  - treino: 120.941 linhas;
  - validação: 25.916 linhas.
- **Conjunto de teste:** não foi usado no treino nem na escolha da configuração. Depois da escolha na validação, a configuração foi avaliada uma única vez no teste (seção 4).

Para reproduzir, com o CSV original em `data/raw/`:

```bash
python -m src.data.dataset_final
python -m src.models.arvore_decisao
python -m src.models.arvore_decisao --teste
```

O `--teste` não refaz a busca: lê a configuração de `arvore_decisao_kills.csv`, treina a árvore só no treino e grava `results/metrics/arvore_decisao_teste.csv`, com o modelo e a baseline `baseline_media` nas mesmas partidas de teste, no mesmo formato de `hist_gradient_boosting_teste.csv`.

## 2. Hiperparâmetros testados

Uma árvore sem limites cresce até separar quase todas as partidas do treino, o que causa overfitting. Por isso, foram testados os dois hiperparâmetros que controlam o tamanho da árvore, em todas as combinações (40 no total):

| Hiperparâmetro | O que controla | Valores testados |
|---|---|---|
| `max_depth` | Quantos níveis de perguntas a árvore pode fazer | 2, 4, 6, 8, 10, 15, 20, sem limite (`None`) |
| `min_samples_leaf` | Quantas partidas, no mínimo, cada folha precisa ter | 1, 10, 50, 200, 1000 |

Cada combinação foi treinada no treino e avaliada no treino e na validação. A melhor foi escolhida pelo **menor MAE na validação**.

## 3. Resultados

### Melhor configuração x baseline (validação, 25.916 partidas)

| Modelo | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline: média histórica de kills | 5,411 | 6,974 | 0,147 |
| **Árvore de Decisão** (`max_depth=6`, `min_samples_leaf=50`) | **5,393** | **6,963** | **0,150** |

A configuração `max_depth=6`, `min_samples_leaf=200` empatou no MAE (5,393), com RMSE um pouco menor (6,961).

### Efeito dos hiperparâmetros (overfitting)

![MAE no treino e na validação](../results/figures/arvore_decisao_overfitting.png)

| `max_depth` | `min_samples_leaf` | Folhas | MAE treino | MAE validação |
|---|---:|---:|---:|---:|
| 2 | 1 | 4 | 5,409 | 5,480 |
| 6 | 50 | 63 | 5,314 | **5,393** |
| 10 | 1 | 715 | 5,199 | 5,564 |
| 20 | 1 | 19.981 | 3,716 | 6,646 |
| sem limite | 1 | 96.605 | 0,000 | 8,324 |
| sem limite | 1000 | 93 | 5,310 | 5,396 |

A tabela completa está em `results/metrics/arvore_decisao_busca.csv`.

### Features mais importantes

| Feature | Importância |
|---|---:|
| `killsPorRound_hist` | 0,746 |
| `mediaKills_hist` | 0,129 |
| `killsPorRound_20` | 0,034 |
| `mediaKills_20` | 0,029 |
| Demais 21 features | 0,063 no total |

## 4. Avaliação no conjunto de teste

A configuração escolhida na validação (`max_depth=6`, `min_samples_leaf=50`) foi treinada só no treino (120.941 partidas) e avaliada uma única vez nas 25.916 partidas de teste. Nenhuma decisão foi tomada a partir destes números.

| Modelo | MAE validação | MAE teste | RMSE teste | R² teste |
|---|---:|---:|---:|---:|
| Baseline: média histórica de kills | 5,411 | 5,412 | 7,030 | 0,129 |
| **Árvore de Decisão** (`max_depth=6`, `min_samples_leaf=50`) | **5,393** | **5,399** | **7,009** | **0,134** |

- O MAE no teste (5,399) ficou próximo do da validação (5,393).
- No teste, a árvore erra 0,014 kill a menos que a baseline (0,3%), a mesma ordem de grandeza do ganho na validação (0,018 kill). Entre os modelos avaliados no teste, só a baseline teve MAE maior. A comparação completa está no README.

Os resultados estão em `results/metrics/arvore_decisao_teste.csv`.

## 5. Análise

- **O overfitting é muito forte sem limites.** A árvore sem `max_depth` e com `min_samples_leaf=1` acerta o treino perfeitamente (MAE 0,000), mas erra 8,3 kills em média na validação, 54% a mais que o baseline. Ela decorou as partidas do treino em vez de aprender um padrão. O gráfico mostra isso: com `min_samples_leaf=1`, o erro no treino cai a cada nível, enquanto o da validação atinge o mínimo em `max_depth=4` (5,407) e sobe a partir daí.
- **Limitar o tamanho da árvore resolve o problema.** Com `max_depth` 4 ou 6 (qualquer `min_samples_leaf`), ou `max_depth=8` com folhas de pelo menos 50 partidas, o MAE na validação fica entre 5,39 e 5,42. Um `min_samples_leaf` alto funciona sozinho: com 1000 partidas por folha, o MAE fica entre 5,395 e 5,407 para qualquer `max_depth` a partir de 4, e sem limite de profundidade a árvore para em 11 níveis, com MAE 5,396.
- **O ganho sobre o baseline é muito pequeno.** A melhor árvore erra 0,018 kill a menos que a média histórica (cerca de 0,3%), e o R² sobe só de 0,147 para 0,150. Na prática, a árvore aprende quase a mesma coisa que o baseline. As duas features mais usadas são kills por round e média de kills do histórico completo, que somam 87% da importância.
- **Interpretação:** com as features de histórico atuais, a quantidade de kills da próxima partida é difícil de prever além da média do jogador. Uma árvore isolada não encontrou padrões não lineares relevantes nos dados.