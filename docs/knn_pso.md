# PSO para os hiperparâmetros do KNN

> Issue #44: Implementar o PSO para buscar os hiperparâmetros do KNN

## 1. O que foi feito

Foi implementado o PSO (Particle Swarm Optimization) para buscar os hiperparâmetros do KNN: a quantidade de vizinhos (K) e a distância. A grid search de `src/models/knn.py` testa 13 valores fixos de K, de 3 a 300, e o melhor deles ficou na borda (K = 300). O PSO pode escolher qualquer K inteiro de 1 a 600.

- **Código:** `src/models/knn_pso.py` (reaproveita `DISTANCIAS` de `src/models/knn.py`; a grade não foi alterada)
- **Testes:** `tests/test_knn_pso.py`
- **Dados:** dataset final, dividido com `dividir_por_tempo`: 120.941 partidas de treino e 25.916 de validação (as mesmas dos outros modelos).
- **Fitness:** MAE na validação, calculado por `calcular_metricas`. O PSO minimiza esse valor.
- **Conjunto de teste:** não foi usado em nenhuma etapa da busca. Depois da busca, as configurações da grid search e do PSO foram avaliadas uma única vez no teste, no notebook `05_knn.ipynb` (seção 4).

### Como reproduzir

Com o CSV original em `data/raw/`, execute na raiz do projeto:

```bash
python -m src.data.dataset_final
python -m src.models.knn       # grid search
python -m src.models.knn_pso   # PSO
```

Depois, execute o notebook `notebooks/05_knn.ipynb`. Ele refaz a grid search, lê a configuração do PSO em `knn_pso_kills.csv`, avalia as duas no teste e grava `knn_teste.csv`.

- Semente: `SEMENTE=42` no sorteio do PSO. Duas execuções seguidas geram arquivos idênticos.
- Tempo: cerca de 2 min 20 s.
- Saídas:
  - `results/metrics/knn_pso_busca.csv`: todas as configurações avaliadas pelo PSO, da menor para a maior MAE na validação;
  - `results/metrics/knn_pso_convergencia.csv`: uma linha por iteração, com o melhor MAE até aquele momento, a configuração correspondente e o total de configurações avaliadas;
  - `results/metrics/knn_pso_kills.csv`: a melhor configuração, no formato de resumo dos outros modelos;
  - `results/metrics/knn_teste.csv` (pelo notebook): baseline, KNN da grid search (`knn`) e KNN do PSO (`knn_pso`) no teste;
  - `results/figures/knn_pso_convergencia.png`: gráfico de convergência.

## 2. O algoritmo

Foi usado o PSO *global best* com peso de inércia. Cada partícula tem uma posição, uma velocidade e a melhor posição que ela já encontrou (`pbest`). O enxame guarda a melhor posição de todas (`gbest`). A cada iteração:

    v = w·v + c1·r1·(pbest − x) + c2·r2·(gbest − x)
    x = x + v,  com r1, r2 ~ U(0, 1) sorteados por partícula e por coordenada.

| Parâmetro | Valor |
| --- | ---: |
| Partículas | 8 |
| Iterações (além da população inicial) | 20 |
| Inércia `w` | 0,7 |
| Coeficientes `c1` e `c2` | 1,5 |

As velocidades começam em zero e são limitadas ao tamanho do intervalo de cada coordenada. Uma partícula que sai dos limites volta para a borda e tem a velocidade daquela coordenada zerada.

### Codificação das partículas

Cada partícula tem duas coordenadas contínuas:

- **K:** entre 0,5 e 600,5, arredondada para o inteiro mais próximo;
- **Distância:** entre −0,5 e 2,5, arredondada para o índice de `euclidean`, `manhattan` ou `chebyshev`.

A meia unidade a mais em cada borda faz cada valor ocupar uma faixa de largura 1. Assim, os valores das bordas (K = 1, K = 600, `euclidean` e `chebyshev`) têm a mesma chance de ser sorteados que os outros.

### Avaliação rápida

Para cada distância, os 600 vizinhos mais próximos de cada partida da validação são buscados uma única vez, como na grid search de `knn.py`. Como eles vêm ordenados do mais próximo para o mais distante, a previsão com K vizinhos é a média das kills dos K primeiros. O resultado é o mesmo de treinar um `KNeighborsRegressor` para cada K, o que um teste confere. Configurações repetidas ficam em cache e não são avaliadas de novo.

## 3. Resultados na validação

### Convergência

![Convergência do PSO para o KNN](../results/figures/knn_pso_convergencia.png)

| Iteração | Melhor MAE | K | Distância |
| ---: | ---: | ---: | --- |
| 0 | 5,375437 | 465 | manhattan |
| 1 | 5,375152 | 460 | manhattan |
| 2 | 5,375142 | 438 | manhattan |
| 4 | 5,374981 | 413 | manhattan |

O PSO encontrou a configuração final na iteração 4 e não a melhorou nas 16 iterações seguintes. Foram feitas 168 avaliações (8 partículas × 21 iterações), das quais 124 configurações diferentes, de um total de 1.800 (600 valores de K × 3 distâncias).

### PSO x grid search (validação, 25.916 partidas)

| Busca | K | Distância | MAE | RMSE | R² |
| --- | ---: | --- | ---: | ---: | ---: |
| Grid search | 300 | manhattan | 5,377264 | 6,935334 | 0,156376 |
| PSO | 413 | manhattan | **5,374981** | **6,933366** | **0,156855** |

### Verificação com todos os K

Como a avaliação é rápida, todos os K de 1 a 800 foram calculados para as três distâncias, para conferir o resultado do PSO:

```python
buscar_hiperparametros(treino, validacao, valores_k=list(range(1, 801)))
```

| Distância | Melhor K | MAE |
| --- | ---: | ---: |
| manhattan | 413 | 5,374981 |
| euclidean | 317 | 5,380793 |
| chebyshev | 205 | 5,422427 |

O K = 413 com manhattan é o melhor de todo o intervalo do PSO, e também até K = 800. A curva é quase plana: todos os K de 405 a 466 ficam a menos de 0,0005 kill do melhor, e o MAE com K = 600 (5,377015) ainda é menor que o com K = 300.

## 4. Avaliação no conjunto de teste

As duas configurações foram escolhidas só com a validação, treinadas só no treino e avaliadas uma única vez nas 25.916 partidas de teste. Nenhuma decisão foi tomada a partir destes números.

| Modelo | K | MAE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| Baseline (média histórica) | – | 5,412317 | 7,030461 | 0,128914 |
| KNN, grid search | 300 | 5,369530 | 6,973711 | 0,142920 |
| KNN, PSO | 413 | **5,368474** | **6,971498** | **0,143464** |

A baseline e o KNN da grid search têm os mesmos valores de `knn_teste.csv` antes do PSO, o que confirma que as partidas de teste são as mesmas.

## 5. Análise

- **O PSO achou o melhor K do intervalo.** A verificação com todos os K confirma que 413 com manhattan é o mínimo do MAE na validação entre as 1.800 configurações.
- **O ganho é pequeno.** O MAE caiu 0,0023 kill na validação (0,04%) e 0,0011 kill no teste em relação à grid search. É a mesma ordem de grandeza da diferença que a análise do PSO do HGB (#42) considerou possível ajuste à validação. Na prática, K = 300 e K = 413 têm o mesmo desempenho.
- **A grade terminou cedo demais.** O melhor K da grade estava na borda, e o MAE continuou caindo até K ≈ 413. O PSO, com um intervalo maior, mostrou onde a curva para de cair.
- **Manhattan é a melhor distância** para todos os K próximos do ótimo. Chebyshev fica bem atrás.
- **Comparação com os outros modelos.** Na mesma validação: HistGradientBoosting + PSO 5,356, HistGradientBoosting 5,358, Regressão Linear 5,362, KNN + PSO 5,375, KNN 5,377, Árvore de Decisão + AG 5,388 e baseline 5,411.
