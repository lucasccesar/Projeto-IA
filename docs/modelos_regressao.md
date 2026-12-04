# Seleção de modelos de regressão

> Issue #9 — Selecionar modelos de regressão para os experimentos
> Responsável: @LeticiaOMF
>
> Atualizado na Issue #39 para registrar os modelos que o projeto de fato implementou e avaliou.

## 1. Contexto do problema

O objetivo é prever `qtKill` (quantidade de kills) de um jogador na **próxima partida**, usando apenas informações das partidas anteriores (features criadas em `src/preprocessing/feature_historico.py`).

Características dos dados que influenciaram a escolha dos modelos:

| Característica | Por que importa |
|---|---|
| Alvo numérico e inteiro (contagem de kills, média ≈ 19, desvio ≈ 7,5) | Problema de **regressão**; vale testar um modelo próprio para contagens. |
| Dataset final com 172.773 linhas (PR #26), sendo 120.941 de treino | Descarta modelos que escalam mal com o número de linhas (ex.: SVR). |
| Features muito correlacionadas entre si (médias de kills em 5/20/histórico, dano, headshots) | Modelos lineares simples sofrem com multicolinearidade; regularização ajuda. |
| Dataset final sem valores vazios | As features de histórico só ficam vazias nas primeiras partidas de cada jogador, que são removidas pelo filtro de 5 partidas anteriores. Os poucos registros incompletos que sobram são removidos na limpeza (PR #23). Por isso, nenhum modelo precisa de imputação. |
| Relação fraca entre histórico e próxima partida (correlação ≈ 0,37 com a média de kills) | O ganho sobre uma referência simples tende a ser pequeno — por isso é obrigatório ter baselines. |
| O projeto já usa `scikit-learn` | Todos os modelos usados estão disponíveis na biblioteca, sem dependências novas. |

## 2. Seleção inicial e modelos usados

A tabela compara a decisão da Issue #9 com o que o projeto implementou. Árvore de Decisão e KNN, que a seleção inicial deixava de fora, foram implementados nas Issues #18 e #16. Regressão de Poisson e Random Forest, que tinham sido selecionadas, não foram implementadas.

| Modelo | Tipo | Seleção inicial (Issue #9) | Situação final |
|---|---|---|---|
| Baseline: média do histórico do jogador | Referência | Selecionado | **Usado** (#4) |
| Regressão Linear / Ridge | Linear | Selecionado | **Usado** (#15); o Ridge foi testado e não melhorou a validação |
| Árvore de Decisão | Árvore | Coberta pela Random Forest | **Usado** (#18), com hiperparâmetros também buscados por AG (#46) |
| KNN Regressor | Baseado em instâncias | Descartado | **Usado** (#16), com hiperparâmetros também buscados por PSO (#44) |
| Gradient Boosting (`HistGradientBoostingRegressor`) | Ensemble de árvores (boosting) | Selecionado | **Usado** (#34), com hiperparâmetros também buscados por PSO (#42) |
| Regressão de Poisson | Linear generalizado (contagem) | Selecionado | Não implementado |
| Random Forest | Ensemble de árvores (bagging) | Selecionado | Não implementado |
| Lasso / ElasticNet | Linear regularizado | Variação opcional do Ridge | Não implementado |
| SVR (Support Vector Regression) | Kernel | Descartado | Não usado |
| Rede Neural (MLP) | Rede neural | Descartado nesta etapa | Não usado |

## 3. Modelos usados

Todos os modelos usam as 25 features do histórico, são treinados só no treino e têm a configuração escolhida pelo menor MAE na validação. O teste foi usado uma única vez, depois das escolhas. As métricas de cada modelo estão na seção 5.

### 3.1 Baseline — média de kills do jogador

**Como funciona:** não aprende nada; a previsão é simplesmente a média de kills do jogador nas partidas anteriores. Foi implementado em `src/models/baseline.py` (Issue #4, PR #25), que também testa a média das últimas 20 partidas, o mínimo e o máximo.

**Papel no projeto:** serve de régua. A média do histórico completo teve o menor erro entre as regras e é a baseline principal. Todo modelo é comparado com ela nas mesmas partidas.

### 3.2 Regressão Linear (e Ridge)

**Como funciona:** ajusta um hiperplano `kills = b0 + b1·x1 + b2·x2 + ...`, escolhendo os pesos que minimizam o erro quadrático. O Ridge adiciona uma penalidade que impede os pesos de ficarem muito grandes, o que estabiliza o modelo quando as variáveis são correlacionadas.

**Por que foi testada:**
- É o modelo mais simples e interpretável: os coeficientes mostram quanto cada feature pesa na previsão.
- A relação entre média histórica e kills futuras parece aproximadamente linear, então pode ter desempenho competitivo.

**Como foi implementada:** `Pipeline` com `StandardScaler` e `LinearRegression`, com o scaler ajustado só no treino (`src/models/regressao_linear.py`). O Ridge foi testado com `alpha` de 0,01 a 10.000 e não melhorou a validação. Detalhes em `docs/regressao_linear.md`.

### 3.3 Árvore de Decisão

**Como funciona:** divide as partidas por uma sequência de perguntas sobre as features (por exemplo, "kills por round no histórico > x?") e prevê a média das kills das partidas de treino em cada folha.

**Como foi implementada:** `DecisionTreeRegressor` com `random_state=42` (`src/models/arvore_decisao.py`). Sem limites, a árvore decorou o treino (MAE 0,000 no treino e 8,324 na validação). Por isso, a grid search variou `max_depth` e `min_samples_leaf` (40 combinações). O AG (`src/models/arvore_decisao_ag.py`) buscou 5 hiperparâmetros: `criterion`, `max_depth`, `min_samples_leaf`, `min_samples_split` e `max_features`. A melhor configuração do AG usa `criterion="poisson"`, próprio para contagens. Detalhes em `docs/arvore_decisao.md` e `docs/arvore_decisao_ag.md`.

### 3.4 KNN Regressor

**Como funciona:** prevê as kills de uma partida como a média das kills das K partidas do treino com o histórico mais parecido.

**Como foi implementado:** `Pipeline` com `StandardScaler` e `KNeighborsRegressor` com pesos uniformes (`src/models/knn.py`). A padronização trata a sensibilidade à escala apontada na seleção inicial. A grid search testou 13 valores de K (3 a 300) com as distâncias euclidiana, Manhattan e Chebyshev. Para cada distância, os vizinhos da validação são buscados uma única vez com o maior K, o que torna a busca rápida. O PSO (`src/models/knn_pso.py`) buscou qualquer K inteiro de 1 a 600. O custo apareceu na análise SHAP, que exige muitas previsões: a do KNN levou cerca de 410 minutos com duas sementes (`docs/shap.md`). Detalhes em `notebooks/05_knn.ipynb` e `docs/knn_pso.md`.

### 3.5 Gradient Boosting (`HistGradientBoostingRegressor`)

**Como funciona:** usa árvores de forma **sequencial**: cada nova árvore é treinada para corrigir os erros das anteriores. A versão `Hist` agrupa os valores das features em faixas (histogramas), o que a torna rápida em bases grandes.

**Por que foi testado:**
- Costuma ser o modelo de melhor desempenho em dados tabulares como os nossos.
- É rápido o suficiente para o tamanho do dataset e não precisa de padronização.

**Como foi implementado:** `src/models/hist_gradient_boosting.py`, com grid search de 32 configurações para cada loss (`squared_error` e `absolute_error`). A seleção inicial sugeria usar `early_stopping`, mas ele foi **desligado**: o scikit-learn separa uma parte aleatória do treino para decidir quando parar, o que quebraria a ordem temporal. O número de iterações (`max_iter`) entrou na busca. A loss `poisson` não foi testada. O PSO (`src/models/hist_gradient_boosting_pso.py`) buscou os hiperparâmetros num espaço contínuo. Detalhes em `docs/hist_gradient_boosting.md` e `docs/hist_gradient_boosting_pso.md`.

## 4. Modelos não usados

- **Regressão de Poisson:** foi selecionada por ser própria para contagens, mas não foi implementada. Tratar o alvo como contagem só aparece no critério `poisson` da Árvore de Decisão, escolhido pelo AG. A loss `poisson` do HistGradientBoosting não foi testada.
- **Random Forest:** foi selecionada para capturar relações não lineares com menos sobreajuste que uma árvore isolada, mas não foi implementada.
- **Lasso / ElasticNet:** eram uma variação opcional do Ridge e não foram testados. O próprio Ridge não melhorou a Regressão Linear.
- **SVR:** o custo de treinamento cresce muito com o número de amostras (aproximadamente quadrático ou pior), tornando-o inviável para as 120.941 linhas de treino.
- **Rede Neural (MLP):** exige mais ajuste e é menos interpretável; em dados tabulares desse porte, raramente supera o Gradient Boosting.

## 5. Como os modelos foram comparados

Todos os experimentos seguiram o mesmo protocolo:

1. **Divisão temporal dos dados:** a separação do PR #22 (`dividir_por_tempo`, em `src/preprocessing/separacao_dados.py`) ordena o dataset final por `dtCreatedAt` e divide em:

   | Conjunto | Proporção | Linhas | Uso |
   |---|---:|---:|---|
   | Treino | 70% | 120.941 | Treinar os modelos |
   | Validação | 15% | 25.916 | Comparar modelos e ajustar hiperparâmetros |
   | Teste | 15% | 25.916 | Avaliação final, usado uma única vez depois das escolhas |

   O teste não foi usado para escolher modelos nem hiperparâmetros. Divisão aleatória também não foi usada, porque misturaria passado e futuro do mesmo jogador.
2. **Mesmo dataset final** (`carregar_dataset_final`, PR #26), com as mesmas features e o filtro de no mínimo 5 partidas anteriores.
3. **Métricas** (Issue #8), calculadas por `calcular_metricas` em `src/evaluation/metricas.py`:
   - **MAE** (principal): erro médio em kills, fácil de interpretar (“o modelo erra em média X kills”).
   - **RMSE:** penaliza mais os erros grandes.
   - **R²:** proporção da variação das kills explicada pelo modelo.
4. **Busca de hiperparâmetros só na validação**, por grid search, PSO (KNN e HistGradientBoosting) ou AG (Árvore de Decisão).
5. **Comparação sempre contra a baseline**, avaliada nas mesmas partidas.
6. **Resultados salvos em `results/metrics/`**: `*_kills.csv` para a validação e `*_teste.csv` para o teste.

| Modelo | MAE validação | MAE teste |
|---|---:|---:|
| HistGradientBoosting + PSO | 5,356 | 5,363 |
| HistGradientBoosting | 5,358 | 5,368 |
| Regressão Linear | 5,362 | 5,362 |
| KNN + PSO | 5,375 | 5,368 |
| KNN | 5,377 | 5,370 |
| Árvore de Decisão + AG | 5,388 | 5,393 |
| Árvore de Decisão | 5,393 | 5,399 |
| Baseline: média histórica | 5,411 | 5,412 |

Todos os modelos superaram a baseline nos dois conjuntos, mas por no máximo 0,055 kill (cerca de 1%). A tabela completa, com RMSE e R², está no README.

## 6. Issues relacionadas

- [x] Definir e realizar a separação dos dados: Issue #6 (PR #22)
- [x] Implementar a baseline: Issue #4 (PR #25)
- [x] Definir métricas para avaliação dos modelos: Issue #8
- [x] Implementar e avaliar Regressão Linear e Ridge: Issue #15
- [x] Implementar e avaliar KNN: Issue #16; PSO: Issue #44
- [x] Implementar e avaliar Árvore de Decisão: Issue #18; AG: Issue #46
- [x] Implementar e avaliar `HistGradientBoostingRegressor`: Issue #34, com as losses `squared_error` e `absolute_error`; PSO: Issue #42
- [x] Análise SHAP dos modelos: Issues #47 a #50
- [x] Avaliar no teste a configuração escolhida de cada modelo: KNN (`notebooks/05_knn.ipynb`), HistGradientBoosting (#34 e #42), Regressão Linear e Árvores de Decisão (#39)
- Não implementados: Regressão de Poisson, Random Forest e Lasso / ElasticNet

## Referências

- scikit-learn — Linear Models (LinearRegression, Ridge, PoissonRegressor): https://scikit-learn.org/stable/modules/linear_model.html
- scikit-learn — Decision Trees: https://scikit-learn.org/stable/modules/tree.html
- scikit-learn — Nearest Neighbors: https://scikit-learn.org/stable/modules/neighbors.html
- scikit-learn — Ensembles (Random Forest, HistGradientBoosting): https://scikit-learn.org/stable/modules/ensemble.html
- scikit-learn — Métricas de regressão: https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics
- Notebooks do projeto: `01_eda_dataset.ipynb` e `02_features.ipynb`
