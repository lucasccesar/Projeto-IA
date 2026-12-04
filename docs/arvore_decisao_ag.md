# AG para os hiperparâmetros da Árvore de Decisão

> Issue #46: Otimizar os hiperparâmetros da Árvore de Decisão com AG ou PSO clássico

## 1. O que foi feito

Foi implementado o AG (Algoritmo Genético) clássico para buscar os hiperparâmetros do `DecisionTreeRegressor` e comparar o resultado com o da grid search. Entre o AG e o PSO, a escolha foi o AG: o PSO já é usado no HistGradientBoosting (#42) e no KNN (#44), e com o AG na árvore o projeto compara as duas abordagens. Além disso, mutação e cruzamento lidam bem com hiperparâmetros inteiros e categóricos, que são quase todos os da árvore.

- **Código:** `src/models/arvore_decisao_ag.py` (reaproveita o `criar_modelo` de `src/models/arvore_decisao.py`, que ganhou os parâmetros `criterion`, `min_samples_split` e `max_features`, com os mesmos padrões de antes)
- **Testes:** `tests/test_arvore_decisao_ag.py`
- **Dados:** dataset final, dividido com `dividir_por_tempo`: 120.941 partidas de treino e 25.916 de validação (as mesmas dos outros modelos).
- **Fitness:** MAE na validação, calculado por `calcular_metricas`, sem transformação. O AG minimiza esse valor. Cada avaliação treina a árvore só no treino.
- **Conjunto de teste:** não foi usado na busca. Depois da busca, a configuração encontrada foi avaliada uma única vez no teste (seção 5).

### Como reproduzir

Com o CSV original em `data/raw/`, execute na raiz do projeto:

```bash
python -m src.data.dataset_final
python -m src.models.arvore_decisao_ag
python -m src.models.arvore_decisao --teste     # teste da configuração da grade original
python -m src.models.arvore_decisao_ag --teste
```

O `--teste` não refaz a busca: lê a configuração salva em `arvore_decisao_ag_kills.csv`, treina a árvore só no treino e grava `results/metrics/arvore_decisao_ag_teste.csv`, com o modelo e a baseline `baseline_media` nas mesmas partidas de teste.

O comando executa o AG, a grade ampliada e a grade original, nas mesmas partidas e na mesma máquina, para comparar também o tempo. A grade original é só refeita para medir o tempo: `arvore_decisao_busca.csv` e `arvore_decisao_kills.csv` não são sobrescritos.

- Semente: `random_state=42` na árvore e `SEMENTE=42` no sorteio do AG.
- Tempo: cerca de 6 min 30 s no total (AG 95 s, grade ampliada 195 s, grade original 81 s), com o scikit-learn 1.9.1.
- Saídas em `results/metrics/`:
  - `arvore_decisao_ag_historico.csv`: uma linha por geração, com as avaliações e os treinos acumulados, o MAE médio da população, o melhor MAE da geração, o melhor MAE até ela e a configuração que o obteve;
  - `arvore_decisao_ag_populacoes.csv`: o fitness de **todos** os indivíduos da população inicial e de cada geração, com a configuração de cada um e se ela precisou de um treino novo;
  - `arvore_decisao_ag_kills.csv`: a melhor configuração, no formato de resumo dos outros modelos;
  - `arvore_decisao_grade_ampliada.csv`: as 162 combinações da grade ampliada, no formato de `arvore_decisao_busca.csv`;
  - `arvore_decisao_ag_comparacao.csv`: grade original, grade ampliada e AG, com a melhor configuração, MAE, RMSE, R², avaliações, treinos e tempo.
- Gráfico: `results/figures/arvore_decisao_ag_convergencia.png`.

## 2. O algoritmo

Foi usado o AG clássico com codificação real: cada indivíduo é um vetor de números, um gene por hiperparâmetro. A cada geração:

1. **Elitismo:** o melhor indivíduo passa direto para a geração seguinte. Assim, o melhor MAE nunca piora.
2. **Seleção por torneio:** cada pai é o melhor de 3 indivíduos sorteados. O torneio compara os MAEs diretamente, então o fitness não precisa de transformação (a roleta precisaria, porque o AG minimiza).
3. **Cruzamento uniforme:** com probabilidade 0,9, cada gene do filho vem de um dos dois pais, com 50% de chance para cada; senão, os filhos são cópias dos pais.
4. **Mutação gaussiana:** cada gene muta com probabilidade 0,2 (1 / número de genes), somando um ruído normal com desvio de 10% da largura do intervalo do gene. O resultado volta para dentro dos limites.

| Parâmetro | Valor |
|---|---:|
| Indivíduos | 10 (o mínimo; um valor menor gera erro) |
| Gerações | 10, sem contar a população inicial (o mínimo; um valor menor gera erro) |
| Tamanho do torneio | 3 |
| Taxa de cruzamento | 0,9 |
| Taxa de mutação por gene | 0,2 |
| Desvio da mutação | 10% da largura do intervalo |
| Elite | 1 indivíduo |

- **População inicial (geração 0):** sorteada com distribuição uniforme dentro dos limites, com semente fixa.
- **Arredondamento:** os genes inteiros são arredondados e o `max_features` vai para 6 casas decimais, as mesmas dos CSVs. Assim, a configuração gravada é exatamente a que foi avaliada.
- **Cache:** indivíduos com a mesma configuração depois do arredondamento, como o da elite, não treinam de novo. Por isso o AG fez 110 avaliações (10 × 11), mas só 71 treinos.

## 3. Espaço de busca

Os 5 hiperparâmetros são representados como números. O `criterion` é categórico e é convertido por arredondamento:

| Gene | Hiperparâmetro | Limites | Conversão | Grade original |
|---|---|---|---|---|
| 1 | `criterion` | [0, 1] | < 0,5 → `squared_error`; ≥ 0,5 → `poisson` | só `squared_error` |
| 2 | `max_depth` | [2, 30] | inteiro | 2, 4, 6, 8, 10, 15, 20, sem limite |
| 3 | `min_samples_leaf` | [1, 2000] | inteiro | 1, 10, 50, 200, 1000 |
| 4 | `min_samples_split` | [2, 2000] | inteiro | só 2 |
| 5 | `max_features` | [0,1; 1,0] | fração das 25 features, 6 casas | só 1,0 (todas) |

- O `poisson` é adequado para contagens, como as kills. O `friedman_mse` ficou de fora porque é igual ao `squared_error` e está obsoleto no scikit-learn 1.9; o `absolute_error` ficou de fora porque cada treino com 120 mil partidas fica lento demais.
- O `max_features` sorteia uma fração das features em cada divisão, o que pode ajudar com as features correlacionadas.

### Grade ampliada

A grade ampliada cobre os mesmos 5 hiperparâmetros do AG, com 3 valores por hiperparâmetro numérico (as quantidades de amostras em escala logarítmica) e os 2 critérios: 2 × 3⁴ = **162 combinações**.

| Hiperparâmetro | Valores |
|---|---|
| `criterion` | `squared_error`, `poisson` |
| `max_depth` | 4, 8, 16 |
| `min_samples_leaf` | 10, 100, 1000 |
| `min_samples_split` | 2, 100, 2000 |
| `max_features` | 0,33; 0,67; 1,0 |

## 4. Resultados na validação

### Convergência

![Convergência do AG](../results/figures/arvore_decisao_ag_convergencia.png)

| Geração | Avaliações | Treinos | MAE médio da população | Melhor MAE até a geração |
|---:|---:|---:|---:|---:|
| 0 (população inicial) | 10 | 10 | 5,4065 | 5,3938 |
| 1 | 20 | 19 | 5,4044 | 5,3892 |
| 2 | 30 | 26 | 5,3936 | **5,3876** |
| 4 | 50 | 38 | 5,3890 | **5,3876** |
| 10 | 110 | 71 | 5,3889 | **5,3876** |

- O melhor MAE nunca aumentou e terminou menor que o da população inicial (5,3876 contra 5,3938). Ele melhorou nas gerações 1 e 2 e depois ficou estável.
- O MAE médio da população caiu de 5,407 para 5,389, quase igual ao melhor: a partir da geração 4, a população estava concentrada perto da melhor configuração. Na geração 10, os 10 indivíduos usavam `poisson`, e 9 deles tinham `min_samples_leaf` = 952.
- O número de treinos novos por geração caiu de 10 para 4 a 7, porque mais indivíduos repetiam configurações já avaliadas.

### AG x grades (validação, 25.916 partidas)

| Busca | `criterion` | `max_depth` | `min_samples_leaf` | `min_samples_split` | `max_features` | Avaliações | Treinos | Tempo | MAE | RMSE | R² |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Grade original | `squared_error` | 6 | 50 | 2 | 1,0 | 40 | 40 | 81 s | 5,3931 | 6,963 | 0,150 |
| Grade ampliada | `poisson` | 8 | 1000 | 2 | 0,67 | 162 | 162 | 195 s | 5,3891 | 6,958 | 0,151 |
| **AG** | `poisson` | 20 | 952 | 508 | 0,80 | 110 | 71 | 95 s | **5,3876** | **6,955** | **0,152** |

A árvore do AG tem profundidade real 12 e 96 folhas; a da grade original tem profundidade 6 e 63 folhas. A diferença entre o MAE no treino e na validação foi parecida nas duas (0,076 e 0,079 kill).

Para comparação, os outros modelos na mesma validação: HistGradientBoosting + PSO 5,356, HistGradientBoosting 5,358, Regressão Linear 5,362, KNN 5,377 e baseline (média histórica) 5,411.

## 5. Avaliação no conjunto de teste

A configuração encontrada pelo AG (`poisson`, `max_depth=20`, `min_samples_leaf=952`, `min_samples_split=508`, `max_features=0.800545`) foi treinada só no treino e avaliada uma única vez nas 25.916 partidas de teste, assim como a da grade original. A grade ampliada não foi avaliada no teste. Estes números **não** devem ser usados para escolher entre as buscas: a escolha continua sendo feita na validação.

| Modelo | MAE validação | MAE teste | RMSE teste | R² teste |
|---|---:|---:|---:|---:|
| Baseline: média histórica de kills | 5,411 | 5,412 | 7,030 | 0,129 |
| Árvore de Decisão (grade original) | 5,393 | 5,399 | 7,009 | 0,134 |
| **Árvore de Decisão + AG** | **5,388** | **5,393** | **7,006** | **0,135** |

- O MAE no teste (5,393) ficou próximo do da validação (5,388).
- No teste, a árvore do AG erra 0,006 kill a menos que a da grade original, quase a mesma diferença da validação (0,0055 kill), e 0,020 kill a menos que a baseline (0,4%).

Os resultados estão em `results/metrics/arvore_decisao_ag_teste.csv`.

## 6. Análise

- **O ganho é pequeno.** O AG reduziu o MAE em 0,0055 kill em relação à grade original (0,1%) e em 0,0015 em relação à grade ampliada. É a mesma ordem de grandeza da diferença que a análise do PSO (#42) considerou possível ajuste à validação. A árvore continua atrás do HistGradientBoosting, da Regressão Linear e do KNN.
- **O AG foi mais eficiente que a grade ampliada.** Chegou a um MAE um pouco menor com 71 treinos e metade do tempo da grade ampliada (162 treinos). Já na geração 1, com 19 treinos, tinha superado a grade original.
- **`poisson` foi melhor que `squared_error`.** Nas duas buscas, as melhores árvores usaram `poisson`. Na grade ampliada, o melhor `poisson` teve MAE 5,3891 e o melhor `squared_error`, 5,3953. O AG começou com metade da população em cada critério e terminou com todos os indivíduos em `poisson`.
- **Folhas grandes continuam melhores.** O AG chegou a `min_samples_leaf` = 952, e a grade ampliada a 1000. Com folhas grandes, é o `min_samples_leaf` que limita o tamanho da árvore: o AG usou `max_depth` = 20, mas a árvore só chegou à profundidade 12.
- **Vários genes não mudam a árvore, e isso explica a convergência rápida.**
  - O `min_samples_split` não tem efeito quando é menor que 2 × `min_samples_leaf`, porque uma divisão já precisa de pelo menos esse número de amostras. Na grade ampliada, só 54 das 162 combinações tinham `min_samples_split` maior que isso, e as 162 combinações geraram só 84 resultados diferentes.
  - O `max_features` vira um número inteiro de features: 0,80 e 0,82 sorteiam as mesmas 20 das 25.
  - Qualquer `max_depth` acima da profundidade real dá a mesma árvore.

  Na geração 10, 7 dos 10 indivíduos tinham o mesmo MAE (5,3876) com 6 configurações diferentes. A paisagem de fitness tem grandes regiões planas, e a população se concentrou numa delas a partir da geração 4.
- **O `max_features` ajudou um pouco.** Na grade ampliada, o melhor MAE com 0,67 das features (5,3891) foi menor que com todas (5,3943). O AG chegou a 0,80 (20 features).