# Análise SHAP

> Issue #47: Criar a base da análise SHAP e aplicá-la ao HistGradientBoostingRegressor
>
> Issue #48: Aplicar SHAP à Regressão Linear

## 1. O que foi feito

Foi criado o código compartilhado da análise SHAP e ele foi aplicado ao `HistGradientBoostingRegressor` (HGB), para entender como as features influenciam as previsões de kills. As análises dos outros modelos (#48, #49 e #50) reaproveitam o mesmo código e as mesmas amostras.

- **Código compartilhado:** `src/evaluation/explicabilidade.py` (amostragem, grupos de features, cálculo e verificação dos valores SHAP, importâncias e gráficos)
- **Análise do HGB:** `src/models/hist_gradient_boosting_shap.py`
- **Testes:** `tests/test_explicabilidade.py`
- **Modelo:** HGB com a configuração de menor MAE na validação encontrada pelo PSO (#42), lida de `results/metrics/hist_gradient_boosting_pso_kills.csv`: `absolute_error`, `learning_rate=0.047094`, `max_iter=201`, `max_leaf_nodes=9`, `min_samples_leaf=293`, `l2_regularization=1.579019`. O modelo é treinado com todo o treino (120.941 partidas).
- **Conjunto de teste:** não é usado.

### Como reproduzir

A análise precisa do `shap==0.54.1`, que exige **Python 3.12 ou mais recente**. Com o ambiente configurado e o CSV original em `data/raw/`, execute na raiz do projeto:

```bash
python -m src.data.dataset_final
python -m src.models.hist_gradient_boosting_shap
```

O comando lê a configuração já salva pelo PSO; ele não refaz a busca de hiperparâmetros.

- Semente: 42 no sorteio das amostras, no `PermutationExplainer` e no modelo. Duas execuções seguidas geram CSVs idênticos.
- Tempo: cerca de 1 min 35 s para os valores SHAP e 1 min 50 s no total, com o treino e os gráficos (shap 0.54.1, scikit-learn 1.9.1).
- Saídas em `results/metrics/`:
  - `hist_gradient_boosting_shap_valores.csv`: uma linha por partida explicada, com a posição dela na validação (`posicao_validacao`), o valor SHAP de cada feature, o valor base e a previsão;
  - `hist_gradient_boosting_shap_features.csv`: importância de cada feature, em kills e em percentual do total, com o grupo e a correlação entre o valor da feature e o seu valor SHAP;
  - `hist_gradient_boosting_shap_grupos.csv`: importância de cada grupo, em kills e em percentual do total.
- Saídas em `results/figures/`, com o prefixo `hist_gradient_boosting_shap_`: `beeswarm.png`, `grupos.png`, `dependencia.png` (as 3 features mais importantes), `partida_menor_previsao.png` e `partida_maior_previsao.png`.

## 2. Método

O valor SHAP de uma feature numa partida é quanto ela moveu a previsão em relação a um valor base, a previsão média nas partidas de referência. Para cada partida explicada:

```
previsão = valor base + soma dos valores SHAP das 25 features
```

- **Partidas explicadas:** 500 da validação, sorteadas sem reposição com a semente 42.
- **Referência (background):** 100 partidas do treino, sorteadas com a semente 42. As features "ausentes" numa coalizão recebem os valores dessas partidas.
- **Explicador:** `shap.PermutationExplainer`, que só usa a função de previsão do modelo e por isso serve para todos os modelos do projeto. Cada permutação das features é percorrida nos dois sentidos e custa 2·25 + 1 = 51 avaliações. Com 10 permutações, são 510 avaliações por partida (`max_evals=510`), cada uma sobre as 100 partidas de referência.
- **Referência completa:** o masker (`shap.maskers.Independent`) recebe `max_samples=100`, e o código confere que ele não reduziu a referência.
- **As mesmas amostras para todos os modelos:** o sorteio depende só do tamanho dos conjuntos e da semente, então a #48, a #49 e a #50 explicam exatamente as mesmas partidas.

### Verificação dos valores

Antes de salvar os resultados, `verificar_valores_shap` confere duas propriedades e gera erro se alguma diferença passar de 10⁻⁶ kill:

| Propriedade | Maior diferença |
|---|---:|
| Valor base = média das previsões nas 100 partidas de referência | 0 |
| Valor base + soma dos valores SHAP = previsão, em cada uma das 500 partidas | 6·10⁻¹⁴ |

O valor base foi de **19,323 kills**.

### Importância por feature e por grupo

- **Por feature:** média do |valor SHAP| nas 500 partidas, em kills, e o percentual dessa soma.
- **Por grupo:** os valores SHAP das features do grupo são somados em cada partida e só depois entra o módulo. Assim, efeitos opostos de features do mesmo grupo se cancelam, como acontece na previsão.

Os grupos juntam as features que medem a mesma coisa em janelas diferentes:

| Grupo | Features |
|---|---|
| Experiência | `qtdAnteriores` |
| Nível | `nivelAnterior` |
| Kills | `killsUltimaPartida`, `mediaKills_*`, `desvioKills_20` |
| Dano | `mediaDano_*` |
| Headshots | `mediaHeadshots_*` |
| Rounds | `mediaRounds_*` |
| Vitórias | `taxaVitorias_*` |
| Tiros por kill | `tirosPorKill_*` |
| Kills por round | `killsPorRound_*` |

## 3. Resultados

### Importância por grupo

![Importância por grupo](../results/figures/hist_gradient_boosting_shap_grupos.png)

| Grupo | Features | Importância (kills) | % do total |
|---|---:|---:|---:|
| Kills por round | 3 | 1,628 | 54,5 |
| Dano | 3 | 0,422 | 14,1 |
| Nível | 1 | 0,290 | 9,7 |
| Vitórias | 3 | 0,209 | 7,0 |
| Kills | 5 | 0,162 | 5,4 |
| Rounds | 3 | 0,093 | 3,1 |
| Headshots | 3 | 0,075 | 2,5 |
| Experiência | 1 | 0,061 | 2,1 |
| Tiros por kill | 3 | 0,046 | 1,6 |

### Importância por feature

![Beeswarm](../results/figures/hist_gradient_boosting_shap_beeswarm.png)

As 10 features mais importantes (a tabela completa está em `hist_gradient_boosting_shap_features.csv`):

| Feature | Grupo | Importância (kills) | % do total | Correlação valor × SHAP |
|---|---|---:|---:|---:|
| `killsPorRound_hist` | Kills por round | 1,161 | 34,4 | 0,98 |
| `killsPorRound_20` | Kills por round | 0,369 | 11,0 | 0,95 |
| `nivelAnterior` | Nível | 0,290 | 8,6 | 0,97 |
| `mediaDano_20` | Dano | 0,240 | 7,1 | 0,90 |
| `killsPorRound_5` | Kills por round | 0,164 | 4,9 | 0,88 |
| `taxaVitorias_20` | Vitórias | 0,152 | 4,5 | −0,94 |
| `mediaDano_5` | Dano | 0,124 | 3,7 | 0,95 |
| `mediaDano_hist` | Dano | 0,112 | 3,3 | 0,87 |
| `killsUltimaPartida` | Kills | 0,096 | 2,8 | 0,89 |
| `mediaHeadshots_hist` | Headshots | 0,076 | 2,3 | 0,85 |

A correlação entre o valor da feature e o seu valor SHAP indica a direção do efeito: positiva quando valores altos da feature aumentam a previsão e negativa quando a diminuem.

### Dependência das 3 features mais importantes

![Dependência](../results/figures/hist_gradient_boosting_shap_dependencia.png)

### Explicações individuais

As partidas com a menor e a maior previsão da amostra:

| Partida | Posição na validação | Previsão | Kills reais |
|---|---:|---:|---:|
| Menor previsão | 7.981 | 8,1 | 8 |
| Maior previsão | 10.690 | 26,7 | 34 |

![Partida com a menor previsão](../results/figures/hist_gradient_boosting_shap_partida_menor_previsao.png)

![Partida com a maior previsão](../results/figures/hist_gradient_boosting_shap_partida_maior_previsao.png)

Na partida de menor previsão, o jogador tinha 0,54 kill por round no histórico, dano médio baixo (1.079 nas últimas 20, contra 2.506 na média da validação) e partidas mais curtas (17,6 rounds no histórico, contra 26,4 na média): só o `killsPorRound_hist` tirou 3,7 kills da previsão. Na de maior previsão, os três `killsPorRound_*` passavam de 1,09 e somaram 5,9 kills.

## 4. Análise

- **Kills por round domina as previsões.** O grupo tem 54,5% da importância, e só o `killsPorRound_hist` tem 34%. O modelo se apoia principalmente na eficiência histórica do jogador, medida em kills por round.
- **A importância se divide entre features correlacionadas.** O grupo Kills (`mediaKills_*`, `killsUltimaPartida` e `desvioKills_20`) ficou com só 5,4%, mas isso não quer dizer que as kills anteriores não importam: na validação, `mediaKills_hist` tem correlação de 0,96 com `killsPorRound_hist` e de 0,98 com `mediaDano_hist`. A informação já está nas outras features, e o modelo usou principalmente o `killsPorRound`. Por isso a análise por grupo é mais confiável que a por feature.
- **Nível e dano aumentam a previsão.** Os efeitos de `nivelAnterior` e de `mediaDano_*` são positivos (correlações entre 0,87 e 0,97). Os dois medem habilidade por caminhos diferentes do `killsPorRound`.
- **A taxa de vitórias diminui a previsão.** O efeito de `taxaVitorias_20` é negativo (−0,94): com as outras features iguais, quem venceu mais partidas recebe uma previsão menor. Isolada, a taxa de vitórias tem correlação positiva com as métricas de kills (0,30 com `killsPorRound_20`), então o efeito negativo só aparece depois de descontar a habilidade medida pelas outras features. Uma explicação possível é que quem vence mais joga com companheiros mais fortes e divide as kills, mas o SHAP explica o modelo, não a causa.
- **Há relações não lineares.** O efeito de `killsPorRound_hist` fica quase constante (cerca de −4 kills) abaixo de 0,4, cresce rápido entre 0,6 e 0,9 e satura perto de 1,0, em +2,8 kills. O de `nivelAnterior` cresce em degraus, de cerca de −1,2 kill no nível 1 até +0,6 no nível 20. Um modelo linear não capturaria essas curvas.
- **Experiência e tiros por kill quase não influenciam.** `qtdAnteriores` (2,1%) e o grupo Tiros por kill (1,6%) mudam a previsão em menos de 0,1 kill em média.

## 5. Limitações

- **Tamanho das amostras.** As importâncias vêm de 500 das 25.916 partidas de validação, comparadas com 100 partidas de referência. Com outra semente, os números mudam um pouco, principalmente os das features menos importantes.
- **Estimativa por permutações.** Com 10 permutações, os valores de cada feature são uma estimativa. A soma por partida é sempre exata (seção 2), mas a divisão entre features tem variância.
- **Features correlacionadas.** O `PermutationExplainer` com masker independente troca uma feature de cada vez pelos valores da referência, mesmo que isso crie combinações pouco realistas (por exemplo, `mediaKills_hist` alta com `killsPorRound_hist` baixo). Isso afeta como a importância é dividida dentro de cada grupo; a importância do grupo é mais estável.
- **Explicação do modelo, não da realidade.** Os valores mostram como o HGB usa as features, não o efeito causal delas nas kills.
- **Versões das bibliotecas.** Os números foram gerados com o shap 0.54.1 e o scikit-learn 1.9.1. Com outra versão do scikit-learn, o modelo e os valores podem mudar um pouco.

## 6. Como aplicar a outro modelo

Para outro modelo, use `src/models/hist_gradient_boosting_shap.py` como referência. Depois de treinar o modelo e definir seu prefixo, chame as funções compartilhadas:

```python
analise = analisar_modelo(modelo.predict, treino, validacao)
salvar_graficos(analise, PASTA_FIGURAS, MODELO)
```

As amostras, a verificação e o formato dos CSVs e dos gráficos ficam iguais para todos os modelos. O tempo depende do custo de previsão do modelo: cada análise faz 500 × 510 previsões sobre 100 partidas (25,5 milhões de linhas), o que deve ser bem mais lento no KNN.

## Árvore de Decisão

### Seleção da configuração e reprodução

A análise da #49 lê o menor MAE de validação da grade original (`arvore_decisao_kills.csv`), da grade ampliada (`arvore_decisao_grade_ampliada.csv`) e do algoritmo genético (`arvore_decisao_ag_kills.csv`). Nesta execução, a grade original teve MAE de 5,393073 e a ampliada, 5,389066. O algoritmo genético venceu com **5,387562**, usando `criterion="poisson"`, `max_depth=20`, `min_samples_leaf=952`, `min_samples_split=508` e `max_features=0.800545`.

A árvore escolhida é treinada nas 120.941 partidas do treino. A explicação usa o mesmo sorteio da análise do HGB, com as mesmas 500 partidas da validação e as mesmas 100 partidas de referência do treino. O conjunto de teste fica fora dessa análise.

Com o ambiente e o CSV original descritos na seção 1 e os três CSVs de busca em `results/metrics/`, execute na raiz do projeto:

```bash
python -m src.data.dataset_final
python -m src.models.arvore_decisao_shap
```

Nesta execução, após carregar e dividir o dataset, o treino e a análise levaram **14,3 s** e o tempo com a gravação dos artefatos foi de **17,2 s** (Python 3.14.6, SHAP 0.54.1 e scikit-learn 1.9.1). O valor base foi **19,595127 kills**. O maior erro na comparação com a média das previsões de referência foi de 1,1 × 10⁻¹⁴ kill, e na reconstrução das 500 previsões foi de 5,3 × 10⁻¹⁴ kill, antes do arredondamento dos CSVs.

### Resultados e comparação dos rankings

Os grupos com maior importância SHAP foram Kills por round (58,5%), Kills (14,4%) e Dano (10,4%).

| Feature | SHAP médio absoluto (kills) | Importância da árvore | Posição SHAP | Posição na árvore |
| --- | ---: | ---: | ---: | ---: |
| `killsPorRound_hist` | 1,333 | 69,55% | 1 | 1 |
| `mediaKills_hist` | 0,281 | 15,19% | 2 | 2 |
| `killsPorRound_20` | 0,245 | 5,28% | 3 | 3 |
| `nivelAnterior` | 0,213 | 1,10% | 4 | 7 |
| `mediaKills_20` | 0,129 | 3,46% | 7 | 4 |

A importância da árvore mede a redução ponderada de impureza nos nós durante o treino. Para a configuração vencedora, o critério de divisão é Poisson. O SHAP mede quanto cada feature desloca as previsões da amostra de validação em relação à referência. Por isso, `nivelAnterior` tem efeito médio maior na amostra do que sua posição pela redução de impureza sugere, enquanto `mediaKills_20` tem a ordem inversa. As duas primeiras features têm correlação de +0,960 na validação e carregam informação em comum sobre o desempenho do jogador. A escolha de uma delas para uma divisão afeta a redução de impureza atribuída à outra, e o masker independente pode combinar valores raros dessas features ao calcular SHAP.

A correlação entre o valor da feature e a sua contribuição SHAP foi positiva para `killsPorRound_hist` (+0,959) e negativa para `taxaVitorias_20` (−0,575). Esses valores resumem a direção predominante na amostra. As importâncias da árvore são magnitudes, pois somam reduções de impureza.

Os [valores por partida](../results/metrics/arvore_decisao_shap_valores.csv), a [importância por feature](../results/metrics/arvore_decisao_shap_features.csv) e a [importância por grupo](../results/metrics/arvore_decisao_shap_grupos.csv) seguem o formato da #47. O [CSV de comparação](../results/metrics/arvore_decisao_shap_comparacao.csv) reúne os rankings das 25 features e calcula a importância da mesma árvore treinada para o SHAP. `arvore_decisao_importancias.csv` permanece com os resultados da grade original.

![Beeswarm da Árvore de Decisão](../results/figures/arvore_decisao_shap_beeswarm.png)

![Importância por grupo da Árvore de Decisão](../results/figures/arvore_decisao_shap_grupos.png)

![Dependência das três features mais importantes da Árvore de Decisão](../results/figures/arvore_decisao_shap_dependencia.png)

A menor previsão da amostra foi de 10,59 kills (posição 3.565 na validação), e a maior foi de 26,95 kills (posição 2.436).

![Partida com a menor previsão da Árvore de Decisão](../results/figures/arvore_decisao_shap_partida_menor_previsao.png)

![Partida com a maior previsão da Árvore de Decisão](../results/figures/arvore_decisao_shap_partida_maior_previsao.png)

## Regressão Linear

### Método e reprodução

O pipeline de `StandardScaler` e `LinearRegression` é ajustado nas 120.941 partidas do treino. O scaler ajustado transforma as mesmas 100 partidas de referência e 500 partidas de validação do HGB, sorteadas com semente 42. A análise reutiliza os grupos e o `PermutationExplainer` com o masker independente e o mesmo orçamento de 10 permutações da #47. São usados apenas os conjuntos de treino e validação.

Com o ambiente e o CSV original descritos na seção 1, execute na raiz do projeto:

```bash
python -m src.data.dataset_final
python -m src.models.regressao_linear_shap
```

Nesta execução, o treino e a análise levaram **7,8 s**, e o tempo com a gravação dos artefatos foi de **10,5 s**, após carregar e dividir o dataset (Python 3.14.6, SHAP 0.54.1 e scikit-learn 1.9.1). O valor base foi **19,528894 kills**. O erro máximo em relação à média das previsões na referência foi de 3,6 × 10⁻¹⁵ kill, e o erro máximo na reconstrução das 500 previsões foi de 6,0 × 10⁻¹⁴ kill, antes do arredondamento dos CSVs.

As saídas em `results/metrics/` são [valores SHAP por partida](../results/metrics/regressao_linear_shap_valores.csv), [importância por feature](../results/metrics/regressao_linear_shap_features.csv) e [importância por grupo](../results/metrics/regressao_linear_shap_grupos.csv).

### Resultados e comparação com os coeficientes

Os grupos com maior contribuição média foram Kills por round (2,528 kills, 39,0%), Kills (1,647 kills, 25,4%) e Dano (1,018 kills, 15,7%).

| Feature | Coeficiente (kills por desvio padrão) | Importância SHAP (kills) | Posição pelo módulo do coeficiente | Posição pelo SHAP |
| --- | ---: | ---: | ---: | ---: |
| `mediaKills_20` | −2,819 | 2,390 | 1 | 1 |
| `killsPorRound_20` | +2,626 | 2,138 | 2 | 2 |
| `mediaKills_hist` | +1,314 | 1,066 | 3 | 3 |
| `mediaDano_20` | +1,005 | 0,860 | 4 | 4 |
| `mediaDano_5` | +0,586 | 0,509 | 6 | 5 |
| `mediaRounds_20` | +0,670 | 0,477 | 5 | 6 |

As quatro primeiras features ocupam as mesmas posições nos dois rankings. Já `mediaDano_5` sobe uma posição porque, na amostra, seu desvio absoluto médio em relação à referência é maior que o de `mediaRounds_20` (0,868 contra 0,711 na escala padronizada). Com esse masker e um modelo linear, o SHAP de uma feature é o coeficiente multiplicado pelo desvio da feature em relação à sua média nas 100 partidas de referência. Por isso, a importância SHAP depende tanto do módulo do coeficiente quanto dos valores observados na amostra.

Os sinais da correlação entre cada feature e sua contribuição SHAP coincidiram com os 25 sinais da coluna `coeficiente` de [`regressao_linear_coeficientes.csv`](../results/metrics/regressao_linear_coeficientes.csv). O efeito de `mediaKills_20` é negativo mesmo com correlação simples positiva com o alvo no treino (+0,353). Na validação, essa feature tem correlação de +0,941 com `killsPorRound_20` e +0,980 com `mediaDano_20`, cujos coeficientes são positivos. O coeficiente de `mediaKills_20` descreve o efeito na previsão quando as demais features ficam fixas. Essa variação isolada pode representar combinações raras de partidas, e os sinais descrevem o modelo ajustado.

A agregação soma os valores SHAP por partida antes de calcular a média dos módulos. No grupo Kills, contribuições opostas nas janelas do histórico podem se cancelar. A contribuição conjunta do grupo tem magnitude média de 1,647 kill. Somadas individualmente, as importâncias de suas features chegam a 3,921 kills. As correlações entre features de grupos diferentes continuam presentes.

![Beeswarm da Regressão Linear](../results/figures/regressao_linear_shap_beeswarm.png)

![Importância por grupo da Regressão Linear](../results/figures/regressao_linear_shap_grupos.png)

Os gráficos de dependência mostram o valor padronizado no eixo horizontal. A inclinação segue o coeficiente da feature. A cor mostra o valor de outra feature escolhida pelo SHAP e pode refletir correlação entre as entradas. A regressão é aditiva e a inclinação permanece constante.

![Dependência das três features mais importantes](../results/figures/regressao_linear_shap_dependencia.png)

Na amostra, a menor previsão foi de 8,12 kills (posição 22.597 na validação), e a maior foi de 28,15 kills (posição 8.302).

![Partida com a menor previsão da Regressão Linear](../results/figures/regressao_linear_shap_partida_menor_previsao.png)

![Partida com a maior previsão da Regressão Linear](../results/figures/regressao_linear_shap_partida_maior_previsao.png)

## KNN

A análise seleciona o menor MAE de validação entre `knn_kills.csv` e `knn_pso_kills.csv`. O PSO venceu com **MAE de 5,374981**, usando 413 vizinhos e distância Manhattan. A busca em grade obteve 5,377264 com 300 vizinhos e a mesma distância.

O `StandardScaler` e o KNN com pesos uniformes são ajustados nas 120.941 partidas do treino. A análise usa as mesmas 500 partidas da validação e 100 de referência da #47, sorteadas com semente 42. O conjunto de teste fica fora da análise.

Com o CSV bruto em `data/raw/` e os resultados das buscas em `results/metrics/`, execute na raiz do projeto:

```bash
python -m src.data.dataset_final
python -m src.models.knn_shap
```

A execução calcula o SHAP duas vezes sobre o mesmo modelo e as mesmas partidas. Os CSVs e gráficos usam a semente 42 do explicador. A semente 43 muda apenas as permutações e permite medir quanto variam as contribuições e as importâncias. O valor base e a reconstrução das previsões são verificados nas duas execuções.

O custo do KNN cresce com o número de consultas de vizinhos. Cada partida explicada pode exigir até 510 avaliações sobre 100 linhas de referência. Cada consulta compara a entrada com as partidas do treino para localizar os 413 vizinhos mais próximos.

### Resultados e sensibilidade às permutações

O treino e a análise com a semente 42 levaram **207,1 min**. A análise com a semente 43 levou **202,7 min**. O tempo total foi de **409,9 min**, incluindo a gravação dos artefatos e excluindo a leitura do dataset. A medição foi feita em um AMD Ryzen 7 5700X3D, com Python 3.14.6, SHAP 0.54.1 e scikit-learn 1.9.1.

O valor base dos CSVs foi de **19,609298 kills**. As duas sementes passaram pelas verificações de valor base e reconstrução das previsões, com tolerância de 10⁻⁶ kill antes do arredondamento.

Os grupos mais importantes na execução principal foram Kills (22,0%), Kills por round (21,9%), Dano (19,5%).

| Feature | SHAP médio absoluto (kills) | % do total | Correlação valor × SHAP |
| --- | ---: | ---: | ---: |
| killsPorRound_hist | 0,256 | 8,7% | 0,976 |
| mediaKills_hist | 0,245 | 8,3% | 0,967 |
| mediaDano_hist | 0,241 | 8,2% | 0,965 |
| killsPorRound_20 | 0,226 | 7,6% | 0,980 |
| mediaDano_20 | 0,199 | 6,7% | 0,969 |
| mediaKills_20 | 0,198 | 6,7% | 0,977 |

Na amostra, killsPorRound_20 tem correlação positiva (0,980) com sua contribuição SHAP, enquanto tirosPorKill_hist tem correlação negativa (-0,892). Essas correlações descrevem a direção predominante das contribuições do modelo nas partidas analisadas.

Entre as sementes 42 e 43, a diferença absoluta foi de **0,024054 kill em média** e de **0,786818 kill no máximo**, considerando as 25 features nas 500 partidas. Entre os grupos, a maior diferença nas médias apresentadas foi de 0,004 kill, em Vitórias. Com a semente 43, os três primeiros grupos foram Kills por round, Kills, Dano, e as primeiras features foram killsPorRound_hist, mediaDano_hist, mediaKills_hist. As diferenças entre sementes refletem a ordem das permutações consideradas pelo explicador, pois o modelo e as amostras foram mantidos fixos.

| Grupo | SHAP médio absoluto com semente 42 (kills) | Semente 43 (kills) |
| --- | ---: | ---: |
| Kills | 0,592 | 0,589 |
| Kills por round | 0,590 | 0,593 |
| Dano | 0,526 | 0,529 |
| Headshots | 0,310 | 0,311 |
| Nível | 0,188 | 0,186 |
| Tiros por kill | 0,181 | 0,182 |
| Vitórias | 0,130 | 0,134 |
| Rounds | 0,129 | 0,128 |
| Experiência | 0,048 | 0,047 |

Os CSVs registram [os valores por partida](../results/metrics/knn_shap_valores.csv), [a importância por feature](../results/metrics/knn_shap_features.csv) e [a importância por grupo](../results/metrics/knn_shap_grupos.csv).

![Beeswarm do KNN](../results/figures/knn_shap_beeswarm.png)

![Importância por grupo do KNN](../results/figures/knn_shap_grupos.png)

![Dependência das três features mais importantes do KNN](../results/figures/knn_shap_dependencia.png)

A menor previsão da amostra foi de 10,26 kills (posição 7.981 na validação). A maior foi de 26,43 kills (posição 8.302).

![Partida com a menor previsão do KNN](../results/figures/knn_shap_partida_menor_previsao.png)

![Partida com a maior previsão do KNN](../results/figures/knn_shap_partida_maior_previsao.png)
