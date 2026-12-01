"""Análise SHAP do HistGradientBoostingRegressor.

O modelo usa a configuração de menor MAE na validação encontrada pelo PSO (#42),
lida de `hist_gradient_boosting_pso_kills.csv`, e é treinado com todo o treino.
As amostras, o cálculo e a verificação dos valores SHAP ficam em
`src/evaluation/explicabilidade.py`, compartilhado com os outros modelos.
O conjunto de teste não é usado.
"""

import time

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.data.dataset_final import carregar_dataset_final, separar_entradas_alvo
from src.evaluation.explicabilidade import analisar_modelo, salvar_graficos
from src.evaluation.resultados import formatar_tabela, salvar_tabela
from src.models.hist_gradient_boosting import configuracao_selecionada, criar_modelo
from src.models.hist_gradient_boosting_pso import ARQUIVO_RESUMO as ARQUIVO_RESUMO_PSO
from src.preprocessing.separacao_dados import dividir_por_tempo
from src.utils.caminhos import PASTA_FIGURAS, PASTA_METRICAS

MODELO = "hist_gradient_boosting_shap"

ARQUIVO_VALORES = f"{MODELO}_valores.csv"
ARQUIVO_FEATURES = f"{MODELO}_features.csv"
ARQUIVO_GRUPOS = f"{MODELO}_grupos.csv"


def treinar_modelo(treino: pd.DataFrame) -> HistGradientBoostingRegressor:
    """HGB com a configuração do PSO, treinado com todo o conjunto de treino."""
    configuracao = configuracao_selecionada(pd.read_csv(PASTA_METRICAS / ARQUIVO_RESUMO_PSO))
    X_treino, y_treino = separar_entradas_alvo(treino)
    return criar_modelo(**configuracao).fit(X_treino, y_treino)


def main() -> None:
    # Lê o dataset final, gerado por `python -m src.data.dataset_final`.
    treino, validacao, _ = dividir_por_tempo(carregar_dataset_final())
    modelo = treinar_modelo(treino)

    inicio = time.perf_counter()
    analise = analisar_modelo(modelo.predict, treino, validacao)
    duracao = time.perf_counter() - inicio

    salvar_tabela(analise.valores, ARQUIVO_VALORES)
    salvar_tabela(analise.features, ARQUIVO_FEATURES)
    salvar_tabela(analise.grupos, ARQUIVO_GRUPOS)
    salvar_graficos(analise, PASTA_FIGURAS, MODELO)

    print(formatar_tabela(analise.grupos))
    print()
    print(formatar_tabela(analise.features))
    print(f"\nValores SHAP calculados e verificados em {duracao:.0f} s")
    print(f"Maiores diferenças na verificação: {analise.verificacao}")
    print(f"Resultados salvos em {PASTA_METRICAS} e {PASTA_FIGURAS}")


if __name__ == "__main__":
    main()
