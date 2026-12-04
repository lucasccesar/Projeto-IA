# Previsão de kills em partidas na Gamers Club

Projeto da disciplina de Inteligência Artificial que prevê a quantidade de kills (`qtKill`) de um jogador em uma partida de Counter-Strike a partir apenas do seu histórico de partidas anteriores. O problema é tratado como **regressão**. Foram comparados uma baseline, Regressão Linear, Árvore de Decisão, KNN e HistGradientBoosting. Os hiperparâmetros foram buscados com grid search, PSO e Algoritmo Genético, e as previsões foram explicadas com SHAP.

## Equipe

**Nome da equipe:** Equipe Kills

| Integrante | Conta no GitHub | Responsabilidades |
| --- | --- | --- |
| Pedro Vinícius Messias Delgado | [@PedroViniciusMD](https://github.com/PedroViniciusMD) | Compreensão do dataset (#2), análise exploratória (#3), baseline (#4, com Marcus; #31), dataset final (#10), visualização das métricas (#33), HistGradientBoosting (#34) e seu PSO (#42), README final (#39) |
| Lucas Cassiano Cesar | [@lucasccesar](https://github.com/lucasccesar) | Limpeza e pré-processamento (#7), métricas de avaliação (#8), SHAP da Regressão Linear (#48), da Árvore de Decisão (#49) e do KNN (#50) |
| João Miguel de Alburquerque Faria | [@JoaoFaria-dev](https://github.com/JoaoFaria-dev) | Features do histórico (#5), divisão dos dados (#6) e sua atualização para o dataset final (#27), organização e padronização do `src/` (padrões do código e configuração do pytest), correção do PSO do KNN (#44), AG da Árvore de Decisão (#46), base da análise SHAP e SHAP do HistGradientBoosting (#47) |
| Marcus Vinícius Barboza de Morais | [@MarcusV4](https://github.com/MarcusV4) | Definição do problema (#1), baseline (#4, com Pedro), KNN (#16), métricas do KNN na visualização (#32), PSO do KNN (#44) |
| Letícia Oliveira de Melo Ferreira | [@LeticiaOMF](https://github.com/LeticiaOMF) | Seleção dos modelos de regressão (#9), Regressão Linear (#15), Árvore de Decisão (#18) |

## Objetivo e definição do problema

O objetivo é estimar quantas kills um jogador fará em uma partida **antes de ela começar**, usando somente o que se sabe dele até ali: médias de kills, dano, headshots, rounds e vitórias nas partidas anteriores, além de razões como tiros por kill e kills por round.

- **Variável-alvo:** `qtKill`, a quantidade de kills do jogador na partida. É uma contagem inteira e não negativa. No dataset final, a média é de cerca de 19 kills por partida nos três conjuntos (19,20 no treino, 19,11 na validação e 19,10 no teste).
- **Unidade de observação:** cada linha é a participação de **um jogador em uma partida**, identificada pelo par `idPlayer` e `idLobbyGame`. O dataset não tem nenhuma repetição desse par.
- **Métricas:** MAE, RMSE e R², calculados por `src/evaluation/metricas.py` para todos os modelos. O MAE é a métrica principal de escolha: ele é o erro médio em kills.

## Dados

### Origem e obtenção

Os dados vêm do [Brazilian CS:GO Platform Dataset by Gamers Club](https://www.kaggle.com/datasets/gamersclub/brazilian-csgo-plataform-dataset-by-gamers-club), publicado pela própria Gamers Club no Kaggle sob a licença **CC BY-NC-SA 4.0**. O dataset tem quatro arquivos. O projeto usa apenas `tb_lobby_stats_player.csv`, com as estatísticas de cada jogador em cada partida de CS:GO.

O dataset **não é versionado**. Para reproduzir o projeto, baixe o dataset na página do Kaggle e coloque `tb_lobby_stats_player.csv` em `data/raw/`, sem alterações. O `.gitignore` impede o envio dos arquivos de `data/raw/` e `data/processed/`. Dos resultados, apenas as tabelas de métricas (CSV) e as figuras (PNG) são versionadas.

### Dataset original

| Característica | Valor |
| --- | ---: |
| Registros | 184.152 |
| Colunas | 38 |
| Jogadores (`idPlayer`) | 2.469 |
| Partidas (`idLobbyGame`) | 172.911 |
| Linhas com pelo menos um valor ausente | 705 (0,38%) |
| Período | 14/09/2021 a 11/02/2022 |

O dicionário de dados está em [`notebooks/00_compreensao_dataset.ipynb`](notebooks/00_compreensao_dataset.ipynb).

## Análise exploratória

A análise completa está em [`notebooks/01_eda_dataset.ipynb`](notebooks/01_eda_dataset.ipynb). As principais descobertas foram:

- **Histórico desigual entre jogadores:** a quantidade de partidas por jogador vai de 1 a 873, com mediana de 34 e média de 74,6. Cerca de 39% dos jogadores têm até 20 partidas, e 262 têm mais de 200.
- **Estatísticas da própria partida:** as maiores correlações com `qtKill` são as de `vlDamage` (0,956), `qtHitHeadshot` (0,724), `qtShots` (0,573) e `qtRoundsPlayed` (0,573). Nas vitórias, a média foi de 21,04 kills, contra 17,23 nas derrotas. Essas informações só existem depois da partida, então **não podem ser usadas como entradas**: o modelo usa apenas as médias delas nas partidas anteriores.
- **Mapa e nível:** o mapa tem associação global muito pequena com as kills (η = 0,0289), e o nível (`vlLevel`) tem correlação positiva, porém fraca (0,246).
- **Valores ausentes:** os 705 nulos estão em `qtHitHeadshot`, concentrados em poucos jogadores. Eles são tratados como ausência de informação, não como zero.

## Preparação dos dados

### Limpeza

A limpeza (`src/preprocessing/data_cleaning.py`, documentada em [`notebooks/04_limpeza_dados.ipynb`](notebooks/04_limpeza_dados.ipynb)) apenas converte tipos. Ela **não preenche nulos, não remove linhas e não remove valores extremos**. A validação separa dois tipos de problema:

- **Bloqueios**, que interrompem a preparação: valores negativos, números ou datas inválidos, `flWinner` fora de 0/1, linhas duplicadas e repetição de `idPlayer` + `idLobbyGame`. Nenhum foi encontrado.
- **Sinais para revisão**, que são apenas contados por poderem ser partidas legítimas. Exemplos: `qtHs > qtKill` (2 registros) e `qtDeath > qtRoundsPlayed` (414 registros).

### Features do histórico

As 25 features (`src/preprocessing/feature_historico.py`, definidas em [`notebooks/02_features.ipynb`](notebooks/02_features.ipynb)) são calculadas por jogador, em ordem de data e `idLobbyGame`, com `shift(1)`. Assim, **a partida prevista nunca entra no cálculo das suas próprias features**.

| Feature | Janelas | Quantidade |
| --- | --- | ---: |
| `qtdAnteriores`, `killsUltimaPartida`, `nivelAnterior` | — | 3 |
| Médias de kills, dano, headshots, rounds e taxa de vitórias | últimas 5, últimas 20 e todo o histórico | 15 |
| Razões tiros por kill e kills por round (soma ÷ soma) | últimas 5, últimas 20 e todo o histórico | 6 |
| Desvio-padrão das kills (`desvioKills_20`) | últimas 20 | 1 |

A janela de 20 partidas foi escolhida porque o ganho de usar mais partidas praticamente estagna depois dela. Da média das últimas 20 para a das últimas 50, o MAE cai só 0,047 kill. Entre as médias analisadas no notebook, as de kills (0,367) e de dano (0,361) em todo o histórico foram as de maior correlação com as kills da partida seguinte.

### Dataset final

`python -m src.data.dataset_final` aplica a limpeza, cria as features, mantém apenas linhas com **pelo menos 5 partidas anteriores** e remove as linhas com valor ausente nas features ou no alvo. O resultado tem **172.773 linhas, 29 colunas e nenhum valor ausente**: as 25 features, o alvo `qtKill` e três colunas de contexto (`idPlayer`, `idLobbyGame`, `dtCreatedAt`), que não são usadas como entradas. O filtro de 5 partidas deixa 172.863 linhas. As 90 a menos vêm de nulos de `qtHitHeadshot` em 10 jogadores, com efeito desprezível na baseline (MAE de 5,4115 contra 5,4109). Detalhes em [`data/README.md`](data/README.md).

## Divisão dos dados e prevenção de vazamento

A divisão (`src/preprocessing/separacao_dados.py`, [`notebooks/03_separacao_dados.ipynb`](notebooks/03_separacao_dados.ipynb)) é feita **por data**, e não por sorteio. As partidas mais antigas vão para o treino, as seguintes para a validação e as mais recentes para o teste. Linhas com a mesma data ficam sempre no mesmo conjunto.

| Conjunto | Partidas | Proporção | Período | Jogadores | Uso |
| --- | ---: | ---: | --- | ---: | --- |
| Treino | 120.941 | 70% | 14/09/2021 a 09/01/2022 | 1.608 | Ajuste dos modelos |
| Validação | 25.916 | 15% | 09/01/2022 a 26/01/2022 | 1.549 | Escolha de hiperparâmetros e comparação dos modelos |
| Teste | 25.916 | 15% | 26/01/2022 a 11/02/2022 | 1.671 | Avaliação final, depois das escolhas |

## Baseline e modelos avaliados

A **baseline** (`src/models/baseline.py`) prevê as kills com regras simples sobre as partidas anteriores do jogador. Nas mesmas 25.916 partidas de validação, a média de todo o histórico foi a melhor regra e é a baseline principal:

| Regra | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Média histórica | 5,411 | 6,974 | 0,147 |
| Média das últimas 20 partidas | 5,464 | 7,040 | 0,131 |
| Mínimo histórico | 15,514 | 17,333 | -4,269 |
| Máximo histórico | 21,097 | 23,285 | -8,509 |

As previsões seguem a ordem cronológica. Assim, o histórico de uma partida de validação inclui as partidas anteriores do mesmo período, mas nunca as do teste. A seleção inicial dos modelos está em [`docs/modelos_regressao.md`](docs/modelos_regressao.md).

| Modelo | Busca de hiperparâmetros | Configuração escolhida | Código | Documentação |
| --- | --- | --- | --- | --- |
| Regressão Linear | Comparação com Ridge (`alpha` de 0,01 a 10.000), sem ganho | `LinearRegression` com `StandardScaler` | `src/models/regressao_linear.py` | [`docs/regressao_linear.md`](docs/regressao_linear.md) |
| Árvore de Decisão | Grid search de `max_depth` × `min_samples_leaf` (40 combinações) | `max_depth=6`, `min_samples_leaf=50` | `src/models/arvore_decisao.py` | [`docs/arvore_decisao.md`](docs/arvore_decisao.md) |
| Árvore de Decisão + AG | Algoritmo Genético em 5 hiperparâmetros (10 indivíduos, 10 gerações) | `criterion="poisson"`, `max_depth=20`, `min_samples_leaf=952`, `min_samples_split=508`, `max_features=0.8` | `src/models/arvore_decisao_ag.py` | [`docs/arvore_decisao_ag.md`](docs/arvore_decisao_ag.md) |
| KNN | Grid search de K (13 valores, de 3 a 300) × 3 distâncias | `K=300`, Manhattan | `src/models/knn.py` | [`notebooks/05_knn.ipynb`](notebooks/05_knn.ipynb) |
| KNN + PSO | PSO com K de 1 a 600 e 3 distâncias (8 partículas, 20 iterações) | `K=413`, Manhattan | `src/models/knn_pso.py` | [`docs/knn_pso.md`](docs/knn_pso.md) |
| HistGradientBoosting | Grid search com 32 configurações por loss (64 no total) | `loss="absolute_error"`, `max_leaf_nodes=15`, `min_samples_leaf=200` | `src/models/hist_gradient_boosting.py` | [`docs/hist_gradient_boosting.md`](docs/hist_gradient_boosting.md) |
| HistGradientBoosting + PSO | PSO em espaço contínuo (10 partículas, 10 iterações) | `loss="absolute_error"`, `max_leaf_nodes=9`, `min_samples_leaf=293` | `src/models/hist_gradient_boosting_pso.py` | [`docs/hist_gradient_boosting_pso.md`](docs/hist_gradient_boosting_pso.md) |

## Resultados

Validação e teste têm **25.916 partidas cada** e são as mesmas para todos os modelos. Menores MAE e RMSE e maior R² indicam previsões melhores. As configurações foram escolhidas só na validação; o teste foi usado depois, uma única vez, com cada modelo treinado no treino.

| Modelo | MAE validação | RMSE validação | R² validação | MAE teste | RMSE teste | R² teste |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HistGradientBoosting + PSO | **5,356** | 6,933 | 0,157 | 5,363 | 6,986 | 0,140 |
| HistGradientBoosting | 5,358 | 6,937 | 0,156 | 5,368 | 6,992 | 0,139 |
| Regressão Linear | 5,362 | **6,925** | **0,159** | **5,362** | **6,969** | **0,144** |
| KNN + PSO | 5,375 | 6,933 | 0,157 | 5,368 | 6,971 | 0,143 |
| KNN | 5,377 | 6,935 | 0,156 | 5,370 | 6,974 | 0,143 |
| Árvore de Decisão + AG | 5,388 | 6,955 | 0,152 | 5,393 | 7,006 | 0,135 |
| Árvore de Decisão | 5,393 | 6,963 | 0,150 | 5,399 | 7,009 | 0,134 |
| Baseline: média histórica | 5,411 | 6,974 | 0,147 | 5,412 | 7,030 | 0,129 |

Os valores vêm dos CSVs de `results/metrics/`: `*_kills.csv` para a validação e `*_teste.csv` para o teste. Os gráficos estão em [`notebooks/06_visualizacao_metricas.ipynb`](notebooks/06_visualizacao_metricas.ipynb).

## Explicabilidade (SHAP)

A análise SHAP mostra quanto cada feature moveu cada previsão. Todos os modelos são explicados nas mesmas 500 partidas da validação, em relação às mesmas 100 partidas de referência do treino (semente 42), com o código compartilhado de `src/evaluation/explicabilidade.py`. Como várias features são correlacionadas, a importância também é calculada por grupo de features.

| Modelo | Grupos mais importantes | Código | Documentação |
| --- | --- | --- | --- |
| Árvore de Decisão + AG | Kills por round (58,5%), Kills (14,4%), Dano (10,4%) | `src/models/arvore_decisao_shap.py` | [Análise da Árvore de Decisão](docs/shap.md#árvore-de-decisão) |
| HistGradientBoosting + PSO | Kills por round (54,5%), Dano (14,1%), Nível (9,7%) | `src/models/hist_gradient_boosting_shap.py` | [`docs/shap.md`](docs/shap.md) |
| Regressão Linear | Kills por round (39,0%), Kills (25,4%), Dano (15,7%) | `src/models/regressao_linear_shap.py` | [Resultados e comparação com os coeficientes](docs/shap.md#regressão-linear) |
| KNN + PSO | Kills (22,0%), Kills por round (21,9%), Dano (19,5%) | `src/models/knn_shap.py` | [Análise do KNN](docs/shap.md#knn) |

Em todos os modelos, os grupos de desempenho anterior (kills por round, kills e dano) concentram a maior parte da importância.

## Configuração do ambiente

É necessário Python 3.12 ou mais recente, porque o `shap==0.54.1`, usado na análise de explicabilidade, não instala em versões anteriores.

```bash
git clone https://github.com/lucasccesar/Projeto-IA.git
cd Projeto-IA
python -m venv .venv
source .venv/bin/activate          # Linux ou macOS
# .venv\Scripts\Activate.ps1       # Windows (PowerShell)
pip install -r requirements.txt
```

## Como reproduzir

Com o ambiente ativado e `tb_lobby_stats_player.csv` em `data/raw/`, execute na raiz do projeto. O primeiro comando é obrigatório. Os outros só dependem dele, exceto onde indicado.

```bash
python -m src.data.dataset_final                         # gera data/processed/tb_lobby_stats_player_final.csv
python -m src.models.baseline                            # results/metrics/baseline_kills.csv
python -m src.models.regressao_linear                    # results/metrics/regressao_linear_busca.csv, _kills.csv e _coeficientes.csv
python -m src.models.regressao_linear --teste            # results/metrics/regressao_linear_teste.csv
python -m src.models.arvore_decisao                      # results/metrics/arvore_decisao_busca.csv, _kills.csv, _importancias.csv e a figura de overfitting
python -m src.models.arvore_decisao --teste              # results/metrics/arvore_decisao_teste.csv
python -m src.models.arvore_decisao_ag                   # results/metrics/arvore_decisao_ag_*.csv, a grade ampliada e a figura de convergência
python -m src.models.arvore_decisao_ag --teste           # results/metrics/arvore_decisao_ag_teste.csv
python -m src.models.knn                                 # results/metrics/knn_busca.csv e knn_kills.csv
python -m src.models.knn_pso                             # results/metrics/knn_pso_*.csv e a figura de convergência
python -m src.models.hist_gradient_boosting              # results/metrics/hist_gradient_boosting_busca.csv e _kills.csv
python -m src.models.hist_gradient_boosting --teste      # results/metrics/hist_gradient_boosting_teste.csv
python -m src.models.hist_gradient_boosting_pso          # results/metrics/hist_gradient_boosting_pso_historico.csv, _kills.csv e a figura de convergência
python -m src.models.hist_gradient_boosting_pso --teste  # results/metrics/hist_gradient_boosting_pso_teste.csv
pytest                                                   # testes automatizados
```

- **Teste do KNN:** é feito em [`notebooks/05_knn.ipynb`](notebooks/05_knn.ipynb), que grava `results/metrics/knn_teste.csv`. Rode-o depois de `knn_pso`.
- **Comandos `--teste`:** não refazem a busca. Eles leem a configuração já escolhida na validação e, por isso, devem ser executados depois do comando sem `--teste` correspondente.
- **Análises SHAP:** dependem das buscas acima, porque leem a configuração escolhida nos CSVs de `results/metrics/`:

  ```bash
  python -m src.models.arvore_decisao_shap                 # results/metrics/arvore_decisao_shap_*.csv e as figuras do SHAP
  python -m src.models.hist_gradient_boosting_shap         # results/metrics/hist_gradient_boosting_shap_*.csv e as figuras do SHAP
  python -m src.models.regressao_linear_shap               # results/metrics/regressao_linear_shap_*.csv e as figuras do SHAP
  python -m src.models.knn_shap                            # results/metrics/knn_shap_*.csv e as figuras do SHAP
  ```

  A análise do KNN é bem mais lenta que as outras: calcula o SHAP com duas sementes e levou cerca de 410 minutos no ambiente descrito em [`docs/shap.md`](docs/shap.md#knn).
- **Gráficos de comparação:** execute [`notebooks/06_visualizacao_metricas.ipynb`](notebooks/06_visualizacao_metricas.ipynb) depois de atualizar os CSVs.

Os comandos sobrescrevem apenas os próprios arquivos de resultados. Eles não alteram o CSV original. O fluxo dos dados é sempre o mesmo: CSV original → limpeza (`data_cleaning`) → features do histórico (`feature_historico`) → dataset final (`dataset_final`) → divisão por data (`separacao_dados`) → modelos → métricas (`evaluation`).

## Estrutura do repositório

```text
.
├── .github/                      # modelos de Issue e de Pull Request
├── data/
│   ├── raw/                      # CSV original (não versionado)
│   ├── processed/                # dataset final gerado (não versionado)
│   └── README.md                 # preparação do dataset final
├── docs/
│   ├── modelos_regressao.md      # seleção inicial dos modelos
│   ├── regressao_linear.md
│   ├── arvore_decisao.md
│   ├── arvore_decisao_ag.md
│   ├── hist_gradient_boosting.md
│   ├── hist_gradient_boosting_pso.md
│   ├── knn_pso.md
│   └── shap.md                   # análise SHAP de todos os modelos
├── notebooks/
│   ├── 00_compreensao_dataset.ipynb  # visão geral e dicionário de dados
│   ├── 01_eda_dataset.ipynb          # análise exploratória
│   ├── 02_features.ipynb             # definição das features do histórico
│   ├── 03_separacao_dados.ipynb      # divisão por data
│   ├── 04_limpeza_dados.ipynb        # limpeza e validação
│   ├── 05_knn.ipynb                  # KNN e sua avaliação no teste
│   └── 06_visualizacao_metricas.ipynb  # comparação dos resultados
├── src/
│   ├── data/
│   │   ├── colunas.py            # colunas que identificam a linha, a data e o alvo
│   │   └── dataset_final.py      # prepara, salva e carrega o dataset final
│   ├── preprocessing/
│   │   ├── data_cleaning.py      # limpeza e validação do dataset bruto
│   │   ├── feature_historico.py  # features das partidas anteriores do jogador
│   │   └── separacao_dados.py    # divisão por data em treino, validação e teste
│   ├── models/
│   │   ├── baseline.py
│   │   ├── regressao_linear.py
│   │   ├── regressao_linear_shap.py
│   │   ├── arvore_decisao.py
│   │   ├── arvore_decisao_ag.py
│   │   ├── arvore_decisao_shap.py
│   │   ├── knn.py
│   │   ├── knn_pso.py
│   │   ├── knn_shap.py
│   │   ├── hist_gradient_boosting.py
│   │   ├── hist_gradient_boosting_pso.py
│   │   └── hist_gradient_boosting_shap.py
│   ├── evaluation/
│   │   ├── avaliacao_teste.py    # avaliação no teste da Regressão Linear e das Árvores
│   │   ├── explicabilidade.py    # análise SHAP compartilhada por todos os modelos
│   │   ├── metricas.py           # MAE, RMSE e R², iguais para todos os modelos
│   │   └── resultados.py         # gravação e exibição das tabelas de resultados
│   └── utils/
│       └── caminhos.py           # caminhos padrão de dados e resultados
├── tests/                        # um arquivo de teste por módulo de src/
├── results/
│   ├── figures/                  # figuras geradas pelos experimentos (PNG versionados)
│   └── metrics/                  # métricas geradas pelos experimentos (CSV versionados)
├── .gitignore
├── pyproject.toml                # configuração do pytest
├── README.md
└── requirements.txt
```

Os notebooks registram a exploração e a comunicação dos experimentos. O código reutilizável fica em `src/`, e cada módulo de `src/models/` pode ser executado com `python -m src.models.<nome>`.

### Padrões do código

- **Modelos (`src/models/`):** cada módulo começa com as constantes (`MODELO`, nomes dos arquivos de saída em `ARQUIVO_*` e hiperparâmetros testados), define `criar_modelo`, faz a busca de hiperparâmetros só na validação e termina com `main()`.
- **Resultados:** o resumo de validação de cada modelo tem as colunas `conjunto`, `modelo`, os hiperparâmetros escolhidos, `partidas`, `MAE`, `RMSE` e `R2`. As métricas são sempre calculadas por `calcular_metricas` e as tabelas gravadas por `salvar_tabela`, com seis casas decimais.
- **Colunas e caminhos:** nomes de colunas compartilhados ficam em `src/data/colunas.py` e caminhos de pastas e arquivos em `src/utils/caminhos.py`.
- **Estilo:** aspas duplas, linhas de até 100 caracteres, type hints nas funções públicas e docstrings em português.
- **Testes:** os testes de um módulo ficam em `tests/test_<modulo>.py`.

## Limitações Finais do Projeto

- **Ganho pequeno sobre a baseline:** o melhor modelo reduz o MAE em cerca de 1% em relação à média histórica, e o R² fica abaixo de 0,16. As features do histórico explicam pouco da variação das kills em uma partida.
- **Informação limitada ao próprio jogador:** as features não incluem dados dos companheiros de equipe, dos adversários nem do mapa da partida.
- **Período curto:** os dados cobrem cerca de cinco meses (setembro de 2021 a fevereiro de 2022) e uma única plataforma.
- **Explicabilidade:** os valores SHAP descrevem como cada modelo usa as features, não o efeito causal delas nas kills. Como várias features são muito correlacionadas, a importância se divide entre elas.
