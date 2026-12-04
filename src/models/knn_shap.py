"""Análise SHAP do KNN com menor MAE na validação."""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dataset_final import carregar_dataset_final, separar_entradas_alvo
from src.evaluation.explicabilidade import (
    SEMENTE,
    analisar_amostras,
    salvar_graficos,
    sortear_amostras,
)
from src.evaluation.resultados import formatar_tabela, salvar_tabela
from src.models.knn import ARQUIVO_RESUMO as ARQUIVO_GRADE, criar_modelo
from src.models.knn_pso import ARQUIVO_RESUMO as ARQUIVO_PSO
from src.preprocessing.separacao_dados import dividir_por_tempo
from src.utils.caminhos import PASTA_FIGURAS, PASTA_METRICAS

MODELO = "knn_shap"
SEMENTE_ALTERNATIVA = 43

ARQUIVO_VALORES = f"{MODELO}_valores.csv"
ARQUIVO_FEATURES = f"{MODELO}_features.csv"
ARQUIVO_GRUPOS = f"{MODELO}_grupos.csv"


def selecionar_configuracao(pasta: Path = PASTA_METRICAS) -> tuple[str, float, int, str]:
    """Retorna a origem, o MAE de validação, o k e a distância da melhor busca."""
    candidatas = []
    for origem, arquivo in (("busca em grade", ARQUIVO_GRADE), ("PSO", ARQUIVO_PSO)):
        tabela = pd.read_csv(pasta / arquivo)
        validacao = tabela.loc[tabela["conjunto"] == "validacao"]
        melhor = validacao.nsmallest(1, "MAE").iloc[0]
        candidatas.append((origem, float(melhor["MAE"]), int(melhor["k"]), melhor["distancia"]))
    return min(candidatas, key=lambda candidata: candidata[1])


def main() -> None:
    treino, validacao, _ = dividir_por_tempo(carregar_dataset_final())
    origem, mae, k, distancia = selecionar_configuracao()
    print(f"Busca escolhida: {origem} (MAE na validação: {mae:.6f})", flush=True)
    print(f"Hiperparâmetros: k={k}, distância={distancia}", flush=True)

    inicio = time.perf_counter()
    X_treino, y_treino = separar_entradas_alvo(treino)
    modelo = criar_modelo(k, distancia).fit(X_treino, y_treino)
    amostras = sortear_amostras(treino, validacao)

    print(f"Calculando SHAP com a semente {SEMENTE}", flush=True)
    analise = analisar_amostras(modelo.predict, amostras, mostrar_progresso=True)
    duracao = time.perf_counter() - inicio
    print(f"Tempo até finalizar a primeira análise: {duracao:.1f} s", flush=True)
    print(f"Verificação da semente {SEMENTE}: {analise.verificacao}", flush=True)
    salvar_tabela(analise.valores, ARQUIVO_VALORES)
    salvar_tabela(analise.features, ARQUIVO_FEATURES)
    salvar_tabela(analise.grupos, ARQUIVO_GRUPOS)
    salvar_graficos(analise, PASTA_FIGURAS, MODELO)

    print(f"Calculando SHAP com a semente {SEMENTE_ALTERNATIVA}", flush=True)
    inicio_alternativa = time.perf_counter()
    alternativa = analisar_amostras(
        modelo.predict, amostras, semente=SEMENTE_ALTERNATIVA, mostrar_progresso=True
    )
    print(f"Tempo da segunda análise: {time.perf_counter() - inicio_alternativa:.1f} s")
    print(f"Verificação da semente {SEMENTE_ALTERNATIVA}: {alternativa.verificacao}")

    diferencas = np.abs(analise.explicacao.values - alternativa.explicacao.values)
    print(f"Diferença absoluta dos valores SHAP (média/máxima): "
          f"{diferencas.mean():.6f}/{diferencas.max():.6f} kill")
    for chave, principal, secundaria in (
        ("feature", analise.features, alternativa.features),
        ("grupo", analise.grupos, alternativa.grupos),
    ):
        importancias = principal.set_index(chave)["importancia"].rename(f"semente_{SEMENTE}")
        outras = secundaria.set_index(chave)["importancia"].rename(f"semente_{SEMENTE_ALTERNATIVA}")
        print(formatar_tabela(pd.concat([importancias, outras], axis=1).reset_index()))
    print(f"Tempo total com as duas sementes e os artefatos: {time.perf_counter() - inicio:.1f} s")


if __name__ == "__main__":
    main()
