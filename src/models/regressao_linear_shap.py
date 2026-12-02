"""Análise SHAP da Regressão Linear com as amostras padronizadas pelo treino."""

import time

import numpy as np
import pandas as pd

from src.data.dataset_final import carregar_dataset_final, separar_entradas_alvo
from src.evaluation.explicabilidade import (
    AmostrasSHAP,
    AnaliseSHAP,
    analisar_amostras,
    salvar_graficos,
    sortear_amostras,
)
from src.evaluation.resultados import formatar_tabela, salvar_tabela
from src.models.regressao_linear import criar_modelo
from src.preprocessing.separacao_dados import dividir_por_tempo
from src.utils.caminhos import PASTA_FIGURAS, PASTA_METRICAS

MODELO = "regressao_linear_shap"


def analisar_regressao_linear(treino: pd.DataFrame, validacao: pd.DataFrame) -> AnaliseSHAP:
    """Ajusta o pipeline no treino e explica as mesmas partidas da análise do HGB."""
    X_treino, y_treino = separar_entradas_alvo(treino)
    modelo = criar_modelo().fit(X_treino, y_treino)
    scaler, regressor = modelo[0], modelo[-1]
    scaler.set_output(transform="pandas")

    amostras = sortear_amostras(treino, validacao)
    padronizadas = AmostrasSHAP(
        explicadas=scaler.transform(amostras.explicadas),
        referencia=scaler.transform(amostras.referencia),
        posicoes=amostras.posicoes,
    )

    def prever(entradas: pd.DataFrame) -> np.ndarray:
        # O pipeline ajusta o regressor sobre a saída NumPy do scaler.
        return regressor.predict(np.asarray(entradas))

    return analisar_amostras(prever, padronizadas)


def main() -> None:
    treino, validacao, _ = dividir_por_tempo(carregar_dataset_final())

    inicio = time.perf_counter()
    analise = analisar_regressao_linear(treino, validacao)
    duracao_analise = time.perf_counter() - inicio

    salvar_tabela(analise.valores, f"{MODELO}_valores.csv")
    salvar_tabela(analise.features, f"{MODELO}_features.csv")
    salvar_tabela(analise.grupos, f"{MODELO}_grupos.csv")
    salvar_graficos(analise, PASTA_FIGURAS, MODELO)
    duracao_total = time.perf_counter() - inicio

    print(formatar_tabela(analise.grupos))
    print()
    print(formatar_tabela(analise.features))
    print(f"\nTreino e análise SHAP em {duracao_analise:.1f} s")
    print(f"Tempo com a gravação das tabelas e dos gráficos: {duracao_total:.1f} s")
    print(f"Maiores diferenças na verificação: {analise.verificacao}")
    print(f"Resultados salvos em {PASTA_METRICAS} e {PASTA_FIGURAS}")


if __name__ == "__main__":
    main()
